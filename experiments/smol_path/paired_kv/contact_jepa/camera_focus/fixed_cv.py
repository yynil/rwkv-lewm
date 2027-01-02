"""OpenCV comparator. One static calibration of a tabletop plane at Z=6."""

import math
import inspect
import argparse
from pathlib import Path
import numpy as np
import torch
import cv2
import expert
import paired
from bank import atomic_json
from camera_focus import D, SCALE, ANGLE, settings, MODES
from focus_bench import Eye


class Fixed:
    def __init__(self):
        assert len(inspect.getsource(expert).splitlines()) == 260
        y, x = np.mgrid[:96, :96].astype(np.float32)
        y = (y - 47.5) / 48
        x = (x - 47.5) / 48
        a = math.radians(ANGLE)
        c, s = math.cos(a), math.sin(a)
        h = 6 / 256
        scale = 48 * SCALE * D / (D + s * y - c * h)
        self.grid = (47.5 + x * scale, 47.5 + (c * y + s * h) * scale)

    def send(self, msg):
        ids, rgb = msg
        if ids is None:
            self.agents = [expert.Rules() for _ in range(rgb)]
            return
        y = [
            cv2.remap(
                x,
                *self.grid,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(209, 209, 209),
            )
            for x in rgb
        ]
        self.cmd = np.stack(
            [self.agents[k].act(x) for k, x in zip(ids, y, strict=True)]
        )

    def recv(self):
        # This comparator exposes actions only. Do not report any pose error.
        return self.cmd, np.full((len(self.cmd), 6), np.nan)


def run(out, modes, first, n):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True, parents=True)
    for kind in modes:
        eye = Eye()
        paired.observe = eye.frame
        paired.eyes = settings
        policy = Fixed()
        data = []
        for start in range(first, first + n, 100):
            data.extend(
                paired.run(policy, start, min(100, first + n - start), kind + "_one")[0]
            )
        h, steps, pk, r, b = np.asarray(data).T
        rec = dict(
            n=n,
            first=first,
            success=int(h.sum()),
            peak=float(pk.mean()),
            mean_steps=float(steps.mean()),
            reach90=int(r.sum()),
            regress=int(b.sum()),
            failures=[
                dict(seed=first + int(i), peak=float(pk[i]))
                for i in np.where(h == 0)[0]
            ],
        )
        rec["visibility"] = eye.audit(kind, rec)
        print(kind, n, rec["success"], rec["mean_steps"], flush=True)
        atomic_json(out / (kind + "_one.json"), rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--first", type=int, default=56000000)
    p.add_argument("--n", type=int, default=500)
    run(**vars(p.parse_args()))
