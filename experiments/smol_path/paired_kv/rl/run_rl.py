"""Four independent PushT RL jobs on top of a verified Hybrid 40k study."""

import argparse
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent), str(HERE.parent.parent)])
JOBS = (("PPO", 1000), ("FPO", 1000), ("PPO", 2000), ("FPO", 2000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fresh", "assets", "study", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--group-d-reference",
        type=Path,
        help="Completed four-job PPO/FPO directory. Selects the success-only D experiment.",
    )
    args = parser.parse_args()
    source = args.study.resolve()
    root = args.output.resolve()
    fresh = args.fresh.resolve()
    if (
        not __debug__
        or root == source
        or root.is_relative_to(source)
        or source.is_relative_to(root)
        or (root / "complete.json").exists()
    ):
        raise ValueError("Enable assertions and keep output separate from the SFT study")

    reference = args.group_d_reference
    if reference is not None:
        reference = reference.resolve()
        if (
            root == reference
            or root in reference.parents
            or reference in root.parents
            or not (reference / "complete.json").is_file()
        ):
            raise ValueError("D needs completed controls and a separate output directory")

    def stop():
        if any(
            os.path.lexists(p)
            for p in (fresh.parent / "HOLD", fresh / "STOP", source / "STOP", root / "STOP")
        ):
            raise RuntimeError("paused")

    stop()
    import torch
    import transformers

    i = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and i == int(os.environ["RANK"])
    torch.cuda.set_device(i)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    import paired_train as tr

    tr.torch = torch
    from models import create, SimulatorActor
    import study20
    import rl_train
    from action_periods import digest, validate_rows

    sys.path.append(str(fresh))
    import phase_policy as q
    import front

    assert Path(q.__file__).resolve().parent == fresh
    q.check()
    if reference is not None:
        from verify_rl import verify

        assert verify(source, reference)[-1]
    name, seed = (JOBS if reference is None else rl_train.rl.D_JOBS)[i]
    prior = source / f"Hybrid-{seed}"
    meta = q.read(source / "complete.json")
    assert meta["strict_pairs"] and meta["steps"] == 40000
    origin = q.read(prior / "spec.json")
    assert origin["model"] == "Hybrid" and origin["seed"] == seed and origin["steps"] == 40000
    assert (
        str(torch.__version__) == origin["torch"]
        and transformers.__version__ == origin["transformers"]
    )
    study20.seed_current(seed)
    world = q.World()
    assert all(origin[k] == v for k, v in world.spec.items())
    net = create(world.m.encoder, args.assets)["Hybrid"].eval()
    assert tr.digest(tr.saved_state(net)) == origin["initial"]
    path = prior / "step-40000.pt"
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    study20.check_state(ck, origin, tr.digest)
    parent = ck["sha"]
    assert ck["step"] == 40000 and parent == q.read(prior / "complete.json")["sha"]
    assert all(q.read(prior / f"{tag}-40000.json")["sha"] == parent for tag in ("eval", "new"))
    with torch.no_grad():
        for key, p in net.parameters_for_sft().items():
            assert p.dtype == ck["model"][key].dtype
            p.copy_(ck["model"][key])
    del ck
    assert tr.digest(tr.saved_state(net)) == parent
    actor = SimulatorActor(world, front.Front(), q.stat())
    actor.net = net
    assert all(
        not p.requires_grad
        for m in (actor.front, world.m, net.flow.vlm_with_expert.vlm)
        for p in m.parameters()
    )
    code = hashlib.sha256()
    for path in sorted(
        [*HERE.glob("*.py"), *HERE.parent.glob("*.py"), *HERE.parent.parent.glob("*.py")]
    ):
        code.update(path.name.encode())
        code.update(path.read_bytes())
    spec = rl_train.config(seed, name, parent, code.hexdigest())
    root.mkdir(parents=True, exist_ok=True)
    rl_train.run(
        q,
        tr,
        actor,
        prior,
        root / f"{name}-{seed}",
        spec,
        stop,
        study20,
        digest,
        validate_rows,
        reference=reference,
    )


if __name__ == "__main__":
    main()
