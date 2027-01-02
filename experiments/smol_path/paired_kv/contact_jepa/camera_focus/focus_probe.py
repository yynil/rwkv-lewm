"""Same recorded motion under each optical condition. Truth stays in the scorer."""

import argparse
from pathlib import Path
import torch
from camera_focus import MODES, settings, capture
from bank import sha, atomic_json
from jeplan import load_net
from studio import load
from video_check import truth, quality, real, delta, yaw


@torch.inference_mode()
def run(model, clips, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = load_net(model / "last.pt")
    s, a, _ = load(clips, True)
    n = len(s)
    current = truth(s[:, 2:3])
    gt = truth(s[:, [3, 4, 6]])
    turns = delta(yaw(gt), yaw(current))
    mask = turns.abs() > 1
    ans = dict(
        model=sha(model / "last.pt"),
        n=n,
        horizons=[1, 2, 4],
        turns=mask.sum(0).tolist(),
        modes={},
    )
    for mode in MODES:
        cam = settings(77300000, n, mode, torch.arange(-2, 1, device="cuda"))
        data = []
        for ids in torch.arange(n, device="cuda").split(160):
            x = capture(s[ids, :3], cam[ids])
            p, z, *_ = m.encoder(x.flatten(0, 1))
            z = z.view(len(ids), 3, -1)
            past = real(p.view(len(ids), 3, -1)[:, 2:])
            wrong = a[ids].clone()
            wrong[:, 2:] = a[(ids + 673) % n, 2:]
            true_z = m.predict(z, a[ids])
            pred = real(m.decoder(true_z))
            shuffled = real(m.decoder(m.predict(z, wrong)))
            data.append((past, z[:, 2], pred, shuffled, true_z))
        now, z, pred, shuf, pz = map(torch.cat, zip(*data))
        if mode == "clear":
            reference, reference_z, future = now, z, pred
        assert all(x.isfinite().all() for x in (now, z, pred, shuf, pz))
        vector = delta(yaw(pred), yaw(now))
        stat = dict(
            current=quality(now, current),
            state_drift=quality(now, reference),
            forecast_drift=quality(pred, future),
            actual=quality(pred, gt),
            hold=quality(now.expand_as(gt), gt),
            shuffled=quality(shuf, gt),
            latent_drift=float((reference_z - z).square().mean().sqrt()),
            sign=(mask & (vector * turns > 0)).sum(0).tolist(),
        )
        ans["modes"][mode] = stat
        print(
            mode,
            *[
                round(stat[k]["xy"][-1], 3)
                for k in [
                    "current",
                    "state_drift",
                    "forecast_drift",
                    "actual",
                    "hold",
                    "shuffled",
                ]
            ],
            flush=True,
        )
        atomic_json(out, ans)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "clips", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
