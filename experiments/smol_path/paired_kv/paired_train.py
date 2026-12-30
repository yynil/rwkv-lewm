"""Paired PushT runs, one logical 512-example update per arm, no PPO."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import os
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
NAMES = ("SmolVLA", "Hybrid")
TOTAL = 1250
EPOCHS = 25


def stop_check():
    for p in (FRESH.parent / "HOLD", FRESH / "STOP", HERE / "STOP"):
        if os.path.lexists(p):
            raise RuntimeError("paused")


def digest(weights):
    h = hashlib.sha256()
    for k, t in sorted(weights.items()):
        h.update(str((k, t.shape, t.dtype)).encode())
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def saved_state(m):
    return {name: t.detach() for name, t in m.parameters_for_sft().items()}


def validate(ck, spec):
    assert ck["spec"] == spec and 1 <= len(ck["rows"]) <= EPOCHS
    step = len(ck["rows"]) * 50
    assert ck["rows"][-1]["step"] == step == ck["step"]
    assert len(ck["rng"]) == 4 and all(
        len(s) == 2 and all(t.dtype == torch.uint8 for t in s) for s in ck["rng"]
    )
    for key in NAMES:
        model = ck["nets"][key]
        assert len(model) == 155 and sum(x.numel() for x in model.values()) == 99880992
        assert digest(model) == ck["digests"][key]
        states = ck["opts"][key]["state"]
        assert len(states) == 155 and {int(s["step"]) for s in states.values()} == {step}
        assert all(torch.isfinite(x).all() for x in model.values())
        assert all(
            torch.isfinite(t).all()
            for s in states.values()
            for t in s.values()
            if torch.is_tensor(t)
        )


def reload(ck, nets, opts, rank):
    for key, m in nets.items():
        model = ck["nets"][key]
        with torch.no_grad():
            for name, param in m.parameters_for_sft().items():
                assert model[name].dtype == param.dtype
                param.copy_(model[name])
        if opts is not None:
            opts[key].load_state_dict(ck["opts"][key])
        assert digest(saved_state(m)) == ck["digests"][key]
    cpu, gpu = ck["rng"][rank]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    return ck["rows"]


def commit(cpu, rank, spec, rows, nets, opts):
    weights = {k: saved_state(m) for k, m in nets.items()}
    sha = {k: digest(x) for k, x in weights.items()}
    info = [None] * 4
    D.all_gather_object(info, (sha, (torch.get_rng_state(), torch.cuda.get_rng_state())), group=cpu)
    assert all(item[0] == sha for item in info)
    if not rank:
        path = OUT / "last.pt"
        q.tower.atomic(
            path,
            dict(
                step=rows[-1]["step"],
                spec=spec,
                rows=rows,
                nets=weights,
                digests=sha,
                opts={k: opt.state_dict() for k, opt in opts.items()},
                rng=[item[1] for item in info],
            ),
            True,
        )
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        validate(ck, spec)
        assert ck["rows"] == rows
        if len(rows) == EPOCHS:
            for k in NAMES:
                out = OUT / (k + ".pt")
                q.tower.atomic(out, ck["nets"][k], True)
                assert (
                    digest(torch.load(out, map_location="cpu", weights_only=True, mmap=True))
                    == sha[k]
                )
        print("Checkpoint confirmed", rows[-1]["step"], flush=True)
    D.barrier(group=cpu)
    return sha


def record(rank, cpu, data):
    blocks = [None] * 4
    D.all_gather_object(blocks, data, group=cpu)
    return blocks


def train(nets, stream, rank, cpu, spec):
    from torch.nn.parallel import DistributedDataParallel as DDP
    from sft_alignment import learning_rate

    ddps = {
        k: DDP(
            net.train(), device_ids=[rank], broadcast_buffers=False, gradient_as_bucket_view=True
        )
        for k, net in nets.items()
    }
    c = nets[NAMES[0]].config
    params = {k: list(m.parameters_for_sft().values()) for k, m in nets.items()}
    opts = {
        k: torch.optim.AdamW(
            ps,
            lr=c.optimizer_lr,
            betas=tuple(c.optimizer_betas),
            eps=c.optimizer_eps,
            weight_decay=c.optimizer_weight_decay,
            fused=True,
        )
        for k, ps in params.items()
    }
    rows = []
    path = OUT / "last.pt"
    torch.random.default_generator.manual_seed(1000 + rank)
    torch.cuda.manual_seed(1000 + rank)
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        validate(ck, spec)
        rows = reload(ck, nets, opts, rank)
        del ck
        print("Restored paired update", len(rows) * 50, rank, flush=True)
    for epoch in range(len(rows), EPOCHS):
        stop_check()
        D.barrier(group=cpu)
        torch.cuda.synchronize()
        start = time.monotonic()
        scores = {k: [] for k in NAMES}
        timings = {k: [] for k in NAMES}
        peaks = {k: 0 for k in NAMES}
        indices = stream.indices(epoch)
        assert indices.shape == (50, 128)
        for i, ix in enumerate(indices):
            step = epoch * 50 + i
            if i % 10 == 0:
                stop_check()
            v, w, p, a, valid = stream.load(ix)
            sampler = nets["SmolVLA"].flow
            noise = sampler.sample_noise((len(v), 50, 32), v.device)
            times = sampler.sample_time(len(v), v.device)
            denom = (2 * valid.sum()).clamp_min(1)
            lr = learning_rate(c, step, TOTAL)
            # A single order, mask, target and pair of draws feed both models.
            for key in NAMES:
                ddp = ddps[key]
                opt = opts[key]
                opt.zero_grad(set_to_none=True)
                opt.param_groups[0]["lr"] = lr
                torch.cuda.reset_peak_memory_stats()
                t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0.record()
                loss = ddp(v, w if key == "Hybrid" else None, p, a, valid, noise, times) / denom
                loss.backward()
                if i == 0:
                    model = nets[key]
                    assert all(t.grad is not None for t in params[key])
                    assert (
                        model.flow.state_proj.weight.grad.norm() > 0
                        and model.flow.state_proj.bias.grad.norm() > 0
                    )
                    assert model.flow.action_out_proj.weight.grad.norm() > 0
                    assert all(
                        next(b.parameters()).grad.norm() > 0
                        for b in model.flow.vlm_with_expert.lm_expert.layers
                    )
                    assert all(p.grad is None for p in model.flow.vlm_with_expert.vlm.parameters())
                g = torch.nn.utils.clip_grad_norm_(
                    params[key], c.optimizer_grad_clip_norm, error_if_nonfinite=True
                )
                opt.step()
                t1.record()
                timings[key].append((t0, t1))
                peaks[key] = max(peaks[key], torch.cuda.max_memory_allocated() / 2**20)
                scores[key].append(
                    torch.stack([loss.detach(), g, (g > c.optimizer_grad_clip_norm).float()])
                )
            if i == 0 or (i + 1) % 10 == 0:
                avg = torch.stack([torch.stack(scores[k]).mean(0) for k in NAMES])
                D.all_reduce(avg)
                avg.div_(4)
                assert torch.isfinite(avg).all()
                if not rank:
                    progress = dict(
                        epoch=epoch + 1,
                        step=step + 1,
                        epoch_steps=i + 1,
                        step_limit=TOTAL,
                        time=time.time(),
                        previous_checkpoint=epoch * 50,
                        elapsed=time.monotonic() - start,
                        means={
                            k: dict(zip(("loss", "grad", "clip_rate"), avg[j].tolist()))
                            for j, k in enumerate(NAMES)
                        },
                    )
                    q.tower.atomic(OUT / "progress.json", progress)
                    print("Paired", progress, flush=True)
        torch.cuda.synchronize()
        duration = time.monotonic() - start
        detail = {
            k: dict(
                ms=sum(x.elapsed_time(y) for x, y in timings[k]) / 50,
                peak=peaks[k],
                grad_max=float(torch.stack(scores[k])[:, 1].max()),
            )
            for k in NAMES
        }
        parts = record(
            rank,
            cpu,
            dict(
                seconds=duration, detail=detail, order=hashlib.sha256(indices.tobytes()).hexdigest()
            ),
        )
        row = dict(
            epoch=epoch + 1,
            step=step + 1,
            lr=lr,
            seconds=max(r["seconds"] for r in parts),
            orders=[r["order"] for r in parts],
        )
        for j, k in enumerate(NAMES):
            info = [r["detail"][k] for r in parts]
            row[k] = dict(
                loss=float(avg[j, 0]),
                grad=float(avg[j, 1]),
                clip_rate=float(avg[j, 2]),
                max_grad=max(r["grad_max"] for r in info),
                ms=max(r["ms"] for r in info),
                peak_mib=max(r["peak"] for r in info),
            )
        rows.append(row)
        sha = commit(cpu, rank, spec, rows, nets, opts)
        if not rank:
            meta = (
                q.read(OUT / "learning.json")["commits"] if (OUT / "learning.json").exists() else []
            )
            meta = [e for e in meta if e["epoch"] < epoch + 1]
            meta.append(
                dict(
                    epoch=epoch + 1,
                    seconds_with_io=time.monotonic() - start,
                    time=time.time(),
                    sha=sha,
                )
            )
            q.tower.atomic(OUT / "learning.json", dict(spec=spec, rows=rows, commits=meta))
            print("EPOCH", row, meta[-1], flush=True)
        D.barrier(group=cpu)
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    last = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    validate(last, spec)
    assert len(last["rows"]) == 25
    for key, m in nets.items():
        target = OUT / (key + ".pt")
        if not rank and not target.exists():
            q.tower.atomic(target, last["nets"][key], True)
        D.barrier(group=cpu)
        assert (
            digest(torch.load(target, map_location="cpu", weights_only=True, mmap=True))
            == last["digests"][key]
            == digest(saved_state(m))
        )
    return last["digests"]


@contextmanager
def pool_for_eval():
    p = q.Pool(3)
    try:
        yield p
    finally:
        p.close()


def evaluate(nets, world, sha, rank, cpu, spec):
    from models import SimulatorActor
    from evaluate_periods import run_part, combine
    from action_periods import contrast
    from front import Front

    evalspec = dict(**spec, trained=sha)
    groups = {}
    initial = None
    first = {}
    scores = {}
    actor = SimulatorActor(world, Front(), q.stat())
    for net in nets.values():
        net.requires_grad_(False).eval()
    with torch.no_grad(), pool_for_eval() as pool:
        for period in [50, 10]:
            for stage in NAMES:
                stop_check()
                k = f"{stage}-{period}"
                name = OUT / f"{k}-{rank}.json"
                actor.net = nets[stage]
                if not name.exists():
                    if not rank:
                        print("Evaluating", k, flush=True)
                    part = run_part(q, pool, actor, rank, period)
                    q.tower.atomic(
                        name, dict(spec=evalspec, stage=stage, period=period, rank=rank, **part)
                    )
                D.barrier(group=cpu)
                if not rank:
                    data = combine(q, OUT, evalspec, stage, period)
                    if initial is None:
                        initial = data["starts"]
                    assert initial == data["starts"]
                    if period == 50:
                        first[stage] = data["first_plans"]
                    assert first[stage] == data["first_plans"]
                    scores[k] = data["summary"]
                    groups[k] = data["rows"]
                    q.tower.atomic(OUT / f"{k}.json", data)
                    q.tower.atomic(OUT / "evaluation.json", dict(spec=evalspec, scores=scores))
                    print("Evaluated", k, scores[k], flush=True)
                D.barrier(group=cpu)
    if not rank:
        contrasts = {}
        for a, b in [
            ("Hybrid-50", "SmolVLA-50"),
            ("Hybrid-10", "SmolVLA-10"),
            ("SmolVLA-10", "SmolVLA-50"),
            ("Hybrid-10", "Hybrid-50"),
        ]:
            contrasts[a + "_minus_" + b] = contrast(groups[a], groups[b])
        q.tower.atomic(
            OUT / "complete.json", dict(spec=evalspec, scores=scores, contrasts=contrasts)
        )
        print("Verified all 400 closed-loop episodes", flush=True)
    D.barrier(group=cpu)


def main():
    global torch, D, q, OUT, FRESH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fresh", type=Path, required=True, help="Existing experiment runtime with phase_policy.py"
    )
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    FRESH = args.fresh.resolve()
    OUT = args.output.resolve()
    if (OUT / "complete.json").exists() or (
        OUT.exists() and any(OUT.iterdir()) and not (OUT / "spec.json").exists()
    ):
        raise ValueError("Use a dedicated, unfinished experiment directory")
    import torch
    import torch.distributed as D
    from models import create

    sys.path.append(str(FRESH))
    import phase_policy as q

    if Path(q.__file__).resolve().parent != FRESH:
        raise ValueError("Unexpected experiment runtime")
    from observations import histories, Batches
    from verify_pair import verify
    import transformers
    import gc

    assert transformers.__version__ == "5.22.2"
    stop_check()
    rank, cpu = q.checkpoint4.init()
    torch.manual_seed(1000)
    torch.set_float32_matmul_precision("high")
    q.check()
    world = q.World()
    spec = dict(
        **world.spec,
        runtime={p.name: q.tower.sha(p) for p in sorted(HERE.glob("*.py"))},
        batch=512,
        local=128,
        epochs=25,
        steps=1250,
        seed=1000,
        readouts="mix_and_ffn_frozen_tied_spatial_16",
        transformers=transformers.__version__,
        precision="native_bf16_fp32_tf32",
        warmup=41,
        loss="in_episode_mean_per_rank",
        periods=[50, 10],
        plan=50,
        horizon=300,
        observe=5,
        starts=[1000, 1099],
        trainable=99880992,
    )
    assert spec["cal"] == q.read(FRESH / "adapt/complete.json")["cal"]
    if not rank:
        OUT.mkdir(exist_ok=True)
        if (OUT / "spec.json").exists():
            assert q.read(OUT / "spec.json") == spec
        q.tower.atomic(OUT / "spec.json", spec)
        print("Input receipts checked", spec, flush=True)
    D.barrier(group=cpu)
    grid = q.getdemo()
    assert grid.dtype == torch.bfloat16
    if not rank:
        taps, stats = histories(world, grid, q)
        q.tower.atomic(OUT / "taps.pt", dict(spec=spec, taps=taps), True)
        q.tower.atomic(OUT / "history.json", dict(**stats, digest=q.tower.sha(OUT / "taps.pt")))
        print("Causal cache checked", stats, flush=True)
        del taps
    D.barrier(group=cpu)
    assert q.tower.sha(OUT / "taps.pt") == q.read(OUT / "history.json")["digest"]
    obs = torch.load(OUT / "taps.pt", weights_only=True, mmap=True, map_location="cpu")
    assert obs["spec"] == spec
    dataset = Batches(grid, obs["taps"], rank, q)
    del obs, grid
    nets = create(world.m.encoder, args.assets)
    same = [digest(saved_state(m)) for m in nets.values()]
    assert same[0] == same[1] and len(set(record(rank, cpu, same[0]))) == 1
    v, w, p, a, valid = dataset.load(dataset.indices(0)[0][:8])
    checks = verify(nets, world, v, p, a, valid)
    results = record(rank, cpu, checks)
    if not rank:
        q.tower.atomic(OUT / "verified.json", dict(initial=same[0], ranks=results))
        print("All four joint and cached attention checks passed", results, flush=True)
    del v, w, p, a, valid
    gc.collect()
    torch.cuda.empty_cache()
    sha = train(nets, dataset, rank, cpu, spec)
    del dataset
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(nets, world, sha, rank, cpu, spec)
    D.destroy_process_group()


if __name__ == "__main__":
    main()
