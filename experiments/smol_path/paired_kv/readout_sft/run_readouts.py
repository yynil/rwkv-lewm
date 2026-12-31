"""One independent SFT fit per GPU. Reuse the pinned loaders and clean PushT rollouts."""

import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "readouts1"
sys.path[:0] = [
    str(HERE),
    str(FRESH / "kv_v1/gpu_deps"),
    str(FRESH / "kv_v1"),
    str(FRESH / "study_v2"),
    str(FRESH / "rl_v4"),
    str(FRESH / "rl_v3/dense"),
    str(FRESH / "periods_v1"),
]

from protocol import (
    ARMS,
    INITIAL,
    RESERVED,
    RMS,
    STAGES,
    TAPS,
    Z_SHA,
    check_predecessor,
    make_spec,
    read,
    sha,
)


def build(fresh, cache, arm, seed, device, code, training=True):
    import torch
    import transformers
    import paired_train as tr
    import study20
    from models import SimulatorActor, create, front, q
    from observations import Batches
    from readouts import Batches as RoutedBatches, install

    tr.torch = torch
    torch.set_num_threads(1)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    q.check()
    study20.seed_current(seed)
    world = q.World()
    base = read(fresh / "study2" / f"Hybrid-{seed}/spec.json")
    assert all(base[k] == v for k, v in world.spec.items())
    assert (
        base["torch"] == str(torch.__version__) and base["transformers"] == transformers.__version__
    )
    net = create(world)["Hybrid"].eval()
    assert tr.digest(tr.saved_state(net)) == INITIAL
    actor = SimulatorActor(world, front.Front())
    assert not any(t.requires_grad for t in actor.front.parameters())
    assert not any(t.requires_grad for t in world.m.parameters())
    c = net.config
    assert (tuple(c.optimizer_betas), c.optimizer_eps, c.optimizer_weight_decay) == (
        (0.9, 0.95),
        1e-8,
        1e-10,
    )
    assert (c.num_steps, c.chunk_size, c.num_vlm_layers) == (10, 50, 16)
    router = install(net, actor, arm, RMS)
    init = tr.digest(tr.saved_state(net))
    spec = make_spec(base, code, init, arm, seed)
    assert spec["trainable"] == sum(p.numel() for p in net.parameters_for_sft().values())
    data = None
    if training:
        assert sha(cache) == TAPS == read(fresh / "kv1/history.json")["digest"]
        src = torch.load(cache, weights_only=True, map_location="cpu", mmap=True)
        assert src["spec"] == read(fresh / "kv1/spec.json")
        assert all(src["spec"][k] == v for k, v in world.spec.items())
        zfile = fresh / "expert-inputs.pt"
        assert sha(zfile) == Z_SHA
        zs = torch.load(zfile, weights_only=True, map_location="cpu", mmap=True)
        assert zs["spec"] == world.spec and zs["features"].shape == (25650, 3, 192)
        z = zs["features"][:, 1]
        assert torch.isfinite(z).all() and torch.isfinite(src["taps"]).all()
        demo = q.getdemo()
        assert demo.shape == (25650, 64, 960) and demo.dtype == torch.bfloat16
        rms = (demo[:256].float() * 960**0.5).square().mean(-1).sqrt().mean()
        assert abs(float(rms) - RMS) < 1e-4
        data = Batches(demo, src["taps"], device)
        data.grid = data.grid.cuda()
        data = RoutedBatches(data, arm, world.m.dynamics.norm, z)
    return q, tr, actor, data, spec, router


def reserved(q, tr, actor, d, spec, stop, validate, ref):
    import torch
    from fit_readouts import check_state, evaluate

    assert read(d / "complete.json")["spec"] == spec
    outcomes = {}
    for j in RESERVED:
        stop()
        ck = torch.load(d / f"step-{j:05}.pt", weights_only=True, mmap=True, map_location="cpu")
        check_state(ck, spec, tr.digest)
        assert ck["step"] == j and ck["sha"] == read(d / f"eval-{j:05}.json")["sha"]
        with torch.no_grad():
            for k, p in actor.net.parameters_for_sft().items():
                assert p.dtype == ck["model"][k].dtype
                p.copy_(ck["model"][k])
        weight = ck["sha"]
        assert tr.digest(tr.saved_state(actor.net)) == weight
        del ck

        def status(tag, step, count):
            q.tower.atomic(
                d / "test-status.json",
                dict(phase=tag, step=step, checkpoint=40000, evaluated=count, utc=time.time()),
            )

        r = evaluate(
            q,
            actor,
            actor.net,
            d,
            spec,
            j,
            weight,
            stop,
            status,
            validate,
            held=True,
            reference=ref,
        )
        outcomes[str(j)] = r["metrics"]
        status("verified", j, 100)
    q.tower.atomic(d / "reserved.json", dict(spec=spec, results=outcomes))


def run(stage):
    from stops import stop

    stop()
    assert __debug__ and stage in STAGES
    rank = int(os.environ["LOCAL_RANK"])
    assert (
        int(os.environ["WORLD_SIZE"]) == 4 and int(os.environ["RANK"]) == rank and rank in range(4)
    )
    arm, seed = ARMS[rank], int(stage[-4:])
    d = ROOT / f"{arm}-{seed}"
    code = sha(HERE / "pinned.json")
    assert read(ROOT / "predecessor.json") == dict(
        code=code, parent=check_predecessor(FRESH), audit=True
    )
    import torch

    assert "4090" in torch.cuda.get_device_name(rank)
    training = stage.startswith("fit")
    ref = FRESH / "rl4/g95" / f"SFT-{seed}"
    q, tr, actor, data, spec, router = build(
        FRESH, FRESH / "kv1/taps.pt", arm, seed, rank, code, training
    )
    from action_periods import validate_rows
    from fit_readouts import fit

    assert spec["initial"] == read(HERE / "acceptance.json")["initial"]
    if training:
        stop()
        fit(d, actor.net, data, actor, spec, q, tr, stop, validate_rows, FRESH, ref)
    else:
        for s in (1000, 2000):
            assert read(ROOT / f"fit{s}.json")["strict_pairs"]
        reserved(q, tr, actor, d, spec, stop, validate_rows, ref)


if __name__ == "__main__":
    run(sys.argv[1])
