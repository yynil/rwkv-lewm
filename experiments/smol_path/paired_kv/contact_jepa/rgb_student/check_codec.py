"""Offline sensitivity to JPEG on exactly the same held-out camera frames."""

from pathlib import Path
import argparse
import torch
from looks import parameters, compressed
from studio import cameras, draw, load, render
from student import Encoder, pose_xy
from video_check import truth, quality
from bank import atomic_json, sha


@torch.inference_mode()
def check(clips, net):
    torch.set_num_threads(1)
    torch.manual_seed(18409)
    x = load(clips, True)[0][:, 2]
    m = Encoder(wide=True, lens=True)
    m.load_state_dict(torch.load(net, map_location="cpu", weights_only=True))
    m.cuda().eval().to(memory_format=torch.channels_last)
    frame = torch.zeros(len(x), device="cuda")
    pp = cameras(draw(len(x)), frame, "moving")[:, 0]
    look = parameters(draw(len(x)), frame, "novel")[:, 0]
    imgs = (
        torch.cat(
            [
                render(s, p, style=look_batch)
                for s, p, look_batch in zip(
                    x.split(256), pp.split(256), look.split(256), strict=True
                )
            ]
        )
        .cpu()
        .numpy()
    )
    out = dict(n=len(x), encoder=sha(net))
    for q, ss in [(0, 0), (95, 0), (95, 2), (68, 0), (68, 2)]:
        pred = []
        for j in range(0, len(x), 256):
            batch = imgs[j : j + 256]
            if q:
                batch = compressed(batch, quality=q, subsampling=ss)
            pred.append(pose_xy(m(torch.from_numpy(batch).cuda())[0]))
        errors = quality(torch.cat(pred), truth(x))
        key = f"quality{q}_" + ("420" if ss else "444") if q else "clean"
        out[key] = errors
        print(key, errors, flush=True)
    atomic_json(net.with_name("codec.json"), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("clips", type=Path)
    p.add_argument("net", type=Path)
    check(**vars(p.parse_args()))
