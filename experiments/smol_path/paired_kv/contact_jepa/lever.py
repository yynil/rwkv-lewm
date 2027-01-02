"""Frozen-network feature interventions at the 228 standard contacts. No retraining."""

import argparse
from pathlib import Path
import numpy as np
import torch
from fit import ContactWorld
from bank import LENGTH, atomic_json
from probes import questions, simulate, body, CONTACT


@torch.no_grad()
def audit(root):
    torch.set_num_threads(1)
    ck = torch.load(root / "last.pt", map_location="cpu", weights_only=True, mmap=True)
    m = ContactWorld()
    m.load_state_dict(ck["model"], strict=True)
    m.cuda().eval()
    x, a = [torch.tensor(t, device="cuda") for t in questions()]
    actual = simulate()
    turned = np.abs(actual[..., 2]) > np.pi / 180 * LENGTH
    reports = {}
    for name, factor in [("original", 1), ("zero_lever", 0), ("negated_lever", -1)]:
        altered = x.clone()
        altered[:, :, 4] *= factor
        y = m(altered, a)[0]
        pred = body(y.cpu().numpy().reshape(len(CONTACT), 3, 4, 3).astype(float))
        if factor == 1:
            np.testing.assert_allclose(
                pred, np.load(root / "responses.npy"), atol=1e-5, rtol=1e-5
            )
        d = pred - actual
        acc = ((pred[..., 2] * actual[..., 2] > 0) & turned).sum((0, 1)) / turned.sum(
            (0, 1)
        )
        reports[name] = dict(
            turn_sign=acc.tolist(),
            deg=(np.abs(d[..., 2]).mean((0, 1)) * 180 / (np.pi * LENGTH)).tolist(),
            xy=np.linalg.norm(d[..., :2], axis=-1).mean((0, 1)).tolist(),
        )
    atomic_json(root / "lever.json", reports)
    print(reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
