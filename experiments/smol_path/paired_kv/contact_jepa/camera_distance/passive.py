"""Replay identical held-out object motion at three camera distances and with both networks."""

import argparse
from pathlib import Path
import torch
from distance import settings, move
from studio import render, load
from jeplan import load_net
from bank import sha, atomic_json
from video_check import truth, quality, real


@torch.inference_mode()
def measure(root, clips, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = load_net(root / "last.pt")
    states, cmd, _ = load(clips, True)
    target = truth(states[:, [3, 4, 6]])
    current = truth(states[:, 2:3])
    pts = settings(0, 1, "flat100")[0, 0, 0]
    ratios = [1.0, 0.9, 1.25]
    stats = {"model": sha(root / "last.pt"), "n": len(states), "horizons": [1, 2, 4]}
    predictions = []
    for r in ratios:
        past = []
        nexts = []
        alt = []
        for ids in torch.arange(len(states), device="cuda").split(192):
            s = states[ids, :3]
            rgb = render(s, move(pts, r).expand(*s.shape[:2], 13))
            obs, z, *_ = m.encoder(rgb.flatten(0, 1))
            past.append(real(obs.view(len(s), 3, -1)[:, 2:]))
            z = z.view(len(s), 3, -1)
            a = cmd[ids]
            wrong = a.clone()
            wrong[:, 2:] = cmd[(ids + 673) % len(states), 2:]
            nexts.append(real(m.decoder(m.predict(z, a))))
            alt.append(real(m.decoder(m.predict(z, wrong))))
        p, q, wrong = map(torch.cat, [past, nexts, alt])
        assert all(v.isfinite().all() for v in (p, q, wrong))
        predictions.append((p, q))
        a0, b0 = predictions[0]
        stats[str(r)] = dict(
            current=quality(p, current),
            predicted=quality(q, target),
            hold=quality(p.expand_as(target), target),
            shuffled=quality(wrong, target),
            drift=quality(p, a0),
            forecast_drift=quality(q, b0),
        )
        print(
            root,
            r,
            stats[str(r)]["drift"]["xy"],
            stats[str(r)]["predicted"]["xy"],
            flush=True,
        )
    atomic_json(out, stats)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ["root", "clips", "out"]:
        a.add_argument(k, type=Path)
    measure(**vars(a.parse_args()))
