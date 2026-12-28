"""256 px PushT runs using the unmodified Full and D trainers in isolated processes."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch.nn import functional as F

import full
import training as w

ROOT = Path(__file__).resolve().parent
LAYOUT = {"full": "FFFFFFFF", "hybrid": "RRRLRRRL"}


def grid(visual, rgb):
    assert rgb.dtype == torch.uint8 and rgb.shape[1] == rgb.shape[2] and rgb.shape[-1] == 3
    x = rgb.to(visual.device).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, (256, 256), mode="bilinear", align_corners=False) * 2 - 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = visual(x.bfloat16()).last_hidden_state
    assert y.shape == (len(x), 256, 768)
    return y.view(len(x), 4, 4, 4, 4, 768).float().mean((2, 4)).reshape(len(x), 16, 768).bfloat16()


@contextmanager
def experiment(arm, root=ROOT):
    import policy_d as policy
    with ExitStack() as stack:
        if arm == "full":
            stack.enter_context(full.full_only())
        parent = w.config

        def config(seed):
            cfg = parent(seed)
            assert cfg["layout"] == LAYOUT[arm] and cfg["trainable_vision"] == 86433024
            return dict(cfg, image_size=256, experiment_sha=w.sha(__file__),
                        policy_sha=w.sha(policy.__file__), control_sha=w.sha(policy.flow.__file__))

        # policy_d imports these symbols by value. Its own PPO and simulator hooks
        # subsequently bind flow.encode and the demonstration grid to this function.
        for module in (w, policy):
            for name, value in (("ROOT", root / arm), ("visual_grid", grid), ("config", config)):
                stack.enter_context(patch.object(module, name, value))
        assert policy.model is w.model and w.base.model is (
            full.backbone if arm == "full" else ORIGINAL_HYBRID)
        yield policy


ORIGINAL_HYBRID = w.base.model


def check_pair(seed):
    snapshots = []
    for arm in LAYOUT:
        with experiment(arm):
            m, opt, _, stream = w.make(seed)
            assert m.dynamics.layout == LAYOUT[arm]
            assert m.intent_actor.core.dynamics is m.dynamics
            shared = {n: t.cpu() for n, t in m.state_dict().items()
                      if "dynamics.layers." not in n or n.split("dynamics.layers.")[1].split(".")[0] in ("3", "7")}
            snapshots.append((shared, stream.get_state(), torch.cuda.get_rng_state(),
                              [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups]))
            del m, opt
    (a, s, r, o), (b, t, q, p) = snapshots
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert torch.equal(s, t) and torch.equal(r, q) and o == p
    print("matched tensors, SIGReg, CUDA RNG and optimizer", len(a), seed)


def train(rank):
    """Measure real steps through atomic commit."""
    save = w.commit
    gpu = torch.cuda.get_device_name()

    def timed(out, state, cfg, rows):
        start = time.monotonic()
        save(out, state, cfg, rows)
        elapsed = time.monotonic() - start
        r = rows[-1]
        record = {k: r[k] for k in ("step", "epoch", "batch", "length", "seconds",
                                    "wall_s", "peak_MiB", "reserved_MiB")}
        record.update(device_uuid=str(torch.cuda.get_device_properties(0).uuid), seed=cfg["seed"], layout=cfg["layout"], image_size=256, device=gpu,
                      commit_s=elapsed, total_s=elapsed + r["seconds"],
                      frames=cfg["batch"] * (r["length"] + 1))
        w.atomic(out / f"timing-{len(rows):03}.json", record)
        print("timing", record, flush=True)

    with patch.object(w, "commit", timed):
        w.train(rank)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=LAYOUT)
    parser.add_argument("phase", choices=("verify", "test-policy", "world", "policy"))
    parser.add_argument("rank", type=int, choices=range(4))
    args = parser.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    seed = w.SEEDS[args.rank]
    if args.phase == "verify" and args.arm == "full":
        check_pair(seed)
    with experiment(args.arm) as policy:
        if args.phase == "verify":
            import test_sequence
            import verify_d
            print("state and gradients", test_sequence.verify(w.base.model(seed)))
            verify_d.verify()
        elif args.phase == "test-policy":
            import test_policy_d
            test_policy_d.check()
        elif args.phase == "world":
            train(args.rank)
        else:
            policy.main(args.rank)


if __name__ == "__main__":
    main()
