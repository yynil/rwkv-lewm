"""Use fixed historical and interventional panels. Physical state stays in the simulator/scorer."""

import argparse
from pathlib import Path
import torch
from bank import sha, atomic_json
from studio import load
from jeplan import load_net
from video_check import held, interventions, do


def main(base, clips, world, out):
    from fit import ContactWorld

    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    m = load_net(base)
    old = ContactWorld()
    old.load_state_dict(
        torch.load(world / "last.pt", map_location="cpu", mmap=True, weights_only=True)[
            "model"
        ]
    )
    old.cuda().eval()
    panel = interventions()
    ds = load(clips, True)
    results = dict(sha=sha(base), forecast={}, probe={})
    for domain in (None, "mix", "novel"):
        key = domain or "moving"
        torch.backends.cuda.matmul.allow_tf32 = False
        pr = do(m, old, panel, "moving", domain)
        results["probe"][key] = pr
        if not domain:
            results["probe"]["unseen"] = do(m, old, panel, "unseen")
        torch.backends.cuda.matmul.allow_tf32 = True
        results["forecast"][key] = held(m, ds, domain)
        print(
            key,
            pr["video"]["turn_sign_accuracy"],
            pr["video"]["prediction_push_vs_hold_xy_error"],
            pr["video"]["prediction_push_vs_hold_turn_error"],
            results["forecast"][key]["actual"]["xy"],
            flush=True,
        )
    atomic_json(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "clips", "world", "out"):
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
