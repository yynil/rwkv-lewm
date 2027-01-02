"""Independent post-training probes on RGB with actions, no planner."""

from pathlib import Path
import argparse
import torch
from bank import atomic_json, sha
from jeplan import load_net
from physical_pair import forecasts, branches
from studio import load
from video_check import interventions


@torch.inference_mode()
def run(root, clips, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    net = load_net(root)
    held = load(clips, True)
    scenes = interventions()
    data = {"model": sha(root)}
    for kind in ("moving", "mix", "steep"):
        d = dict(probe=branches(net, scenes, kind), forecast=forecasts(net, held, kind))
        data[kind] = d
        print(
            kind,
            d["probe"]["two"]["turn_sign_accuracy"],
            *[
                d["forecast"]["two"][key]["xy"][-1]
                for key in ("actual", "shuffled", "hold")
            ],
            flush=True,
        )
    atomic_json(out, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["root", "clips", "out"]:
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
