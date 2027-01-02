"""Paired PushT imitation with per-epoch recovery and immutable evaluation milestones."""

import math, os, sys, time, hashlib
from pathlib import Path
import torch
from torch import nn
from study20 import epoch_steps, boundaries, cursors, sync_link
from protocol import read, sha, FIXED, RESERVED
from action_periods import validate_rows
import phase_policy as q
from j_joint import Joint, COUNT, ARMS, HORIZONS, digest

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "j1"
STAGES = epoch_steps(COUNT) | set(FIXED)
BATCH = 32
atomic = q.tower.atomic


def stop():
    for p in (ROOT, HERE, FRESH):
        if p.is_symlink() or os.path.lexists(p / "STOP"):
            raise RuntimeError("Paused")
    if os.path.lexists(FRESH.parent / "HOLD"):
        raise RuntimeError("paused")


def rate(j):
    assert 1 <= j <= COUNT
    if j <= 1000:
        return j / 1000
    if j <= 20000:
        return 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * (j - 1000) / 19000))
    if j <= 20500:
        return 0.025 + 0.175 * (j - 20000) / 500
    return 0.025 + 0.175 * 0.5 * (1 + math.cos(math.pi * (j - 20500) / 19500))


def construct(arm, seed, code, reference):
    a = Joint(arm, seed)
    s = dict(a.world.source.spec)
    s["pretrain"] = s.pop("arm")
    assert s["cal"] == "b286004ab9fd5e4ac6659a18fd2686499006867feb6eb322a1e6114ef0d41790"
    order = hashlib.sha256(a.order.numpy().tobytes()).hexdigest()
    assert reference["seed"] == seed and reference["order"] == order
    assert all(reference[k] == x for k, x in s.items())
    assert a.initial_tower == "d9ad1e83602bb52cfea76cc5fae35b9762f35fd2f32f2d8e1584ca88d8d1b515"
    counts = {k: sum(x.numel() for x in g) for k, g in a.net.groups.items()}
    spec = dict(
        s,
        arm=arm,
        seed=seed,
        steps=COUNT,
        order=order,
        code=code,
        initial_tower=a.initial_tower,
        head=a.net.kind,
        initial_head=a.initial,
        rank=8 if a.net.low_rank else 0,
        params=counts,
        samples=25650,
        episodes=206,
        batch=32,
        history="causal_full_prefix",
        plan=50,
        interval=8,
        clip=10.0,
        head_lr=0.0003,
        backbone_lr=0.00002,
        weights_loss=[1.0, 1.0, 0.25, 0.05, 0.015, 0.01],
        sig_seed=49317 + seed,
        horizons=list(HORIZONS),
        starts=[1000, 1099],
        new_starts=[73000, 73099],
        precision="native_bf16_fp32_master",
        eval_steps=list(FIXED),
        new_steps=list(RESERVED),
        torch=str(torch.__version__),
    )
    opt = torch.optim.AdamW(
        [
            dict(params=g, lr=spec["head_lr"] if k == "head" else spec["backbone_lr"])
            for k, g in a.net.groups.items()
        ],
        weight_decay=1e-10,
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=False,
    )
    return a, spec, opt


def update(a, opt, spec, j, test=False):
    net = a.net
    net.train()
    lr = rate(j)
    for group, k in zip(opt.param_groups, net.groups, strict=True):
        group["lr"] = lr * spec["head_lr" if k == "head" else "backbone_lr"]
    opt.zero_grad(set_to_none=True)
    ids = a.order[j - 1]
    loss, stats, mask = a.loss(ids.numpy(), test)
    loss.backward()
    if test:
        assert all(w.grad is not None for w in net.learn.values())
    for name, g in net.groups.items():
        stats[name + "_grad"] = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in g]))
    stats["grad"] = nn.utils.clip_grad_norm_(
        list(net.learn.values()), 10.0, error_if_nonfinite=True
    )
    stats["clip"] = (stats["grad"] > 10.0).float()
    if test:
        assert all(stats[k + "_grad"] > 0 for k in net.groups)
    assert torch.isfinite(torch.stack(list(stats.values()))).all()
    opt.step()
    stats["lr"] = stats["loss"].new_tensor(lr * spec["head_lr"])
    return stats, mask


def fingerprints(a, opt):
    return (
        digest(a.net.learn),
        moment(opt.state_dict()),
        digest(dict(zip(("cpu", "cuda", "sig"), (*cursors(), a.sig.get_state())))),
    )


def moment(d):
    return digest({f"{i}-{k}": v for i, row in d["state"].items() for k, v in row.items()})


def validate(ck, spec):
    assert ck["spec"] == spec and 0 < ck["step"] <= COUNT
    assert ck["sha"] == digest(ck["model"])
    assert len(ck["opt"]["state"]) == len(ck["model"])
    assert {int(d["step"]) for d in ck["opt"]["state"].values()} == {ck["step"]}
    assert ck["moments"] == moment(ck["opt"])
    assert ck["rng_hash"] == digest(dict(zip(("cpu", "cuda", "sig"), ck["rng"], strict=True)))
    assert all(t.isfinite().all() for t in ck["model"].values())
    assert all(t.isfinite().all() for d in ck["opt"]["state"].values() for t in d.values())
    if ck["step"] != 1:
        assert [r["step"] for r in ck["rows"]] == sorted(
            i for i in boundaries(COUNT) if i <= ck["step"]
        )
        assert ck["stream"] == ck["rows"][-1]["stream"]
    return ck


def commit(path, a, opt, spec, j, rows, stream):
    h, m, r = fingerprints(a, opt)
    ck = dict(
        step=j,
        model={k: w.detach() for k, w in a.net.learn.items()},
        sha=h,
        opt=opt.state_dict(),
        moments=m,
        rng=(*cursors(), a.sig.get_state()),
        rng_hash=r,
        spec=spec,
        rows=rows,
        stream=stream,
    )
    tmp = path.with_suffix(".pending")
    atomic(tmp, ck, True)
    check = validate(torch.load(tmp, map_location="cpu", mmap=True, weights_only=True), spec)
    assert check["sha"] == h and check["moments"] == m and check["rows"] == rows
    del check
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return h


def restore(path, a, opt, spec):
    ck = validate(torch.load(path, map_location="cpu", weights_only=True), spec)
    assert list(a.net.learn) == list(ck["model"])
    with torch.no_grad():
        for k, w in a.net.learn.items():
            w.copy_(ck["model"][k])
    opt.load_state_dict(ck["opt"])
    cpu, cuda, sig = ck["rng"]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)
    a.sig.set_state(sig)
    assert fingerprints(a, opt) == (ck["sha"], ck["moments"], ck["rng_hash"])
    return ck["step"], ck["rows"], ck["stream"], ck["sha"]


def proof(path, a, opt, spec):
    # Isolate all probe updates. A fresh process always starts the actual fit.
    s, mask = update(a, opt, spec, 1, True)
    first = {k: float(x) for k, x in s.items()}
    assert abs(first["sadl"] - 0.01 * first["sadl_raw"]) < 1e-5
    initial = dict(**a.proof, metrics=first, mask=digest({"mask": mask}), spec=spec)
    commit(path, a, opt, spec, 1, [], "")
    s, _ = update(a, opt, spec, 2)
    after = fingerprints(a, opt)
    restore(path, a, opt, spec)
    repeat, _ = update(a, opt, spec, 2)
    assert fingerprints(a, opt) == after and all(torch.equal(s[k], repeat[k]) for k in s)
    path.unlink()
    return dict(
        **initial, replayed=True, peak=torch.cuda.max_memory_allocated() / 2**30, step_two=after[0]
    )


def rollout(a, folder, spec, j, weight, status, held=False):
    import cadence, forecast

    if held:
        assert j in RESERVED
    if j in FIXED:
        stop()
        tag = "new" if held else "eval"
        a.net.eval()
        cadence.evaluate(
            q, a, a.net, folder, spec, j, weight, stop, status, validate_rows, held=held
        )
        result = read(folder / f"{tag}-{j:05}.json")
        ref = read(FRESH / "readouts1" / f"A-{spec['seed']}" / f"{tag}-40000.json")
        cadence.check_match(result, ref, same_policy=False)
        forecast.probe(q, a, folder, spec, j, weight, stop, held)
        a.net.train()


def run(arm, seed, code, mode, end):
    stop()
    name = f"{arm}-{seed}"
    ref = read(FRESH / "readouts1" / f"A-{seed}" / "spec.json")
    a, spec, opt = construct(arm, seed, code, ref)
    print("loaded", name, spec["params"], flush=True)
    test = ROOT / "checks" / f"{name}.json"
    if mode == "check":
        assert not test.exists()
        trial = proof(test.with_suffix(".pt"), a, opt, spec)
        print("Verified", name, trial, flush=True)
        atomic(test, trial)
        return
    assert mode == "fit" and end in STAGES
    acceptance = read(ROOT / "accepted.json")
    assert acceptance["code"] == code and acceptance["checks"][name] == sha(test)
    trial = read(test)
    assert trial["spec"] == spec
    folder = ROOT / "vision" / name
    folder.mkdir(exist_ok=True)
    assert not folder.is_symlink()
    path = folder / "last.pt"
    if (folder / "spec.json").exists():
        assert spec == read(folder / "spec.json")
    else:
        atomic(folder / "spec.json", spec)
    committed = 0
    rows = []
    stream = "00" * 32

    def status(phase, j, n=0):
        atomic(
            folder / "status.json",
            dict(
                phase=phase,
                step=j,
                checkpoint=committed,
                evaluated=n,
                utc=time.time(),
                last=rows[-1] if rows else None,
            ),
        )

    if path.exists():
        committed, rows, stream, weight = restore(path, a, opt, spec)
        assert committed <= end
        if committed in FIXED:
            sync_link(path, folder / f"step-{committed:05}.pt")
            if not (folder / f"verified-{committed:05}.json").exists():
                rollout(a, folder, spec, committed, weight, status)
                atomic(folder / f"verified-{committed:05}.json", dict(step=committed, sha=weight))
    atomic(folder / "curve.json", rows)
    status("train", committed)
    stops = boundaries(COUNT)
    stats = []
    evidence = hashlib.sha256(bytes.fromhex(stream))
    torch.cuda.reset_peak_memory_stats()
    tic = time.monotonic()
    for j in range(committed + 1, end + 1):
        stop()
        s, mask = update(a, opt, spec, j)
        if j == 1:
            assert all(float(x) == trial["metrics"][k] for k, x in s.items())
        if j == 2:
            assert fingerprints(a, opt)[0] == trial["step_two"]
        stats.append(torch.stack(list(s.values())))
        evidence.update(a.order[j - 1].numpy().tobytes())
        evidence.update(mask.cpu().numpy().tobytes())
        if j not in stops:
            continue
        evidence.update(a.sig.get_state().numpy().tobytes())
        stream = evidence.hexdigest()
        evidence = hashlib.sha256(bytes.fromhex(stream))
        avg = torch.stack(stats).double().mean(0).tolist()
        row = dict(
            **dict(zip(s, avg)),
            step=j,
            count=len(stats),
            seconds=time.monotonic() - tic,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            stream=stream,
        )
        assert abs(row["sadl"] - 0.01 * row["sadl_raw"]) < 1e-5
        for other in ARMS:
            p = ROOT / "vision" / f"{other}-{seed}" / "curve.json"
            if other != arm and p.exists():
                rr = read(p)
                if len(rr) > len(rows):
                    assert rr[len(rows)]["stream"] == stream
        rows.append(row)
        stats.clear()
        atomic(folder / "curve.json", rows)
        status("train", j)
        print(name, j, round(row["loss"], 5), round(row["seconds"] / row["count"], 3), flush=True)
        if j in STAGES:
            status("checkpoint", j)
            weight = commit(path, a, opt, spec, j, rows, stream)
            committed = j
            if j in FIXED:
                sync_link(path, folder / f"step-{j:05}.pt")
                rollout(a, folder, spec, j, weight, status)
                atomic(folder / f"verified-{j:05}.json", dict(step=j, sha=weight))
        tic = time.monotonic()
    assert committed == end
    if end == COUNT:
        for held_step in RESERVED:
            _, _, _, stored = restore(folder / f"step-{held_step:05}.pt", a, opt, spec)
            assert stored == read(folder / f"verified-{held_step:05}.json")["sha"]
            rollout(a, folder, spec, held_step, stored, status, True)
    status("complete" if end == COUNT else "saved", end)
    atomic(folder / "progress.json", dict(step=end, sha=weight, stream=stream, code=code))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]))
