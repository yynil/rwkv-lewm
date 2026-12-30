"""One independent task on each visible card. No distributed gradient reduction."""

import sys
import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("fresh", "paired", "assets", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--continue-from", type=Path, help="Completed 20k study to extend to 40k")
    args = parser.parse_args()
    fresh = args.fresh.resolve()
    prior = args.paired.resolve()
    output = args.output.resolve()
    source = args.continue_from.resolve() if args.continue_from else None
    if source and (
        source == output or output.is_relative_to(source) or source.is_relative_to(output)
    ):
        raise ValueError("Keep the original study separate")
    if not __debug__ or output == prior or (output / "complete.json").exists():
        raise ValueError("Enable assertions and choose a separate experiment directory")

    def stop():
        for p in (fresh.parent / "HOLD", fresh / "STOP", HERE / "STOP", output / "STOP"):
            if os.path.lexists(p):
                raise RuntimeError("paused")

    stop()
    import torch
    import transformers
    import paired_train as tr

    tr.torch = torch
    i = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and int(os.environ["RANK"]) == i
    torch.set_num_threads(1)
    torch.cuda.set_device(i)
    torch.set_float32_matmul_precision("high")
    import models as m
    from models import create

    sys.path.append(str(fresh))
    import phase_policy as q
    import front

    if Path(q.__file__).resolve().parent != fresh:
        raise ValueError("Wrong runtime")
    from observations import Batches
    from sft_alignment import learning_rate
    from action_periods import validate_rows
    import study20 as task

    name, seed = task.JOBS[i]
    work = output / f"{name}-{seed}"
    q.check()
    assert transformers.__version__ == "5.22.2"
    task.seed_current(seed)
    world = q.World()
    spec0 = q.read(prior / "spec.json")
    assert all(spec0[k] == v for k, v in world.spec.items())
    assert q.read(prior / "complete.json")["spec"]["steps"] == 1250
    hist = q.read(prior / "history.json")
    assert hist["frames"] == 25650 and hist["replay_max_relative"] < 0.025
    assert hist["digest"] == q.tower.sha(prior / "taps.pt")
    obs = torch.load(prior / "taps.pt", weights_only=True, mmap=True, map_location="cpu")
    assert obs["spec"] == spec0
    assert torch.isfinite(obs["taps"]).all()
    grid = q.getdemo()
    assert grid.shape == (25650, 64, 960) and grid.dtype == torch.bfloat16
    data = Batches(grid, obs["taps"], i, q)
    del obs, grid
    # Resident frozen tokens avoid per-batch host-to-device copies.
    data.grid = data.grid.cuda()
    models = create(world.m.encoder, args.assets)
    init = q.read(prior / "verified.json")["initial"]
    assert init == "398a1c6f083ae6eb18709a1b889efc928f1b473775e37f9b1204c9fd58020ff6"
    assert all(tr.digest(tr.saved_state(net)) == init for net in models.values())
    net = models[name]
    del models
    actor = m.SimulatorActor(world, front.Front(), q.stat())
    assert not any(x.requires_grad for x in actor.front.parameters())
    assert not any(x.requires_grad for x in world.m.parameters())
    config = net.config
    assert (tuple(config.optimizer_betas), config.optimizer_eps, config.optimizer_weight_decay) == (
        (0.9, 0.95),
        1e-8,
        1e-10,
    )
    spec = dict(
        **world.spec,
        model=name,
        seed=seed,
        initial=init,
        frozen_vision=True,
        frozen_world=True,
        data_frames=25650,
        demos=206,
        tokens=hist["digest"],
        base_runtime=spec0["runtime"],
        code={src.name: q.tower.sha(src) for src in HERE.glob("*.py")},
        precision=spec0["precision"],
        transformers=transformers.__version__,
        torch=str(torch.__version__),
        optimizer="AdamW_default",
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=1e-10,
        lr=1e-4,
        floor=2.5e-6,
        clip=10.0,
        warmup=1000,
        decay=20000,
        steps=20000,
        batch=32,
        training_mode="independent",
        trainable=99880992,
        starts=[1000, 1099],
        eval_seed=1000,
        eval_batch=10,
        interval=8,
        plan=50,
        flow=10,
        horizon=300,
        eval_steps=list(task.EVAL),
    )
    stop()
    task.fit(
        work,
        net,
        data,
        actor,
        spec,
        q,
        tr,
        learning_rate,
        stop,
        validate_rows,
        parent=source / work.name if source else None,
    )


if __name__ == "__main__":
    main()
