"""All assigned episodes count. Rendering, frustum checks and scoring stay outside policy."""

import argparse
from pathlib import Path
import numpy as np
import torch
from camera_focus import MODES, settings, capture, relative
from optics import geometry
from bank import atomic_json, sha
import paired


class Eye:
    def __init__(self):
        self.log = {}

    def frame(self, states, settings, i, active, kind, dual, drop):
        assert not dual and not drop
        cam = settings[active, i]
        s = torch.tensor(states, dtype=torch.float32, device="cuda")
        x = capture(s, cam).cpu().numpy()
        k = self.log.setdefault(kind, dict(n=0, trace=[]))
        if i == 0:
            k["offset"] = k["n"]
            k["n"] += len(active)
        k["trace"].append(
            (np.asarray(active) + k["offset"], s, cam, int(x.min()), int(x.max()))
        )
        return x

    def audit(self, kind, rec):
        d = self.log.pop(kind)
        n = d["n"]
        assert n == rec["n"]
        rows = d["trace"]
        ids = np.concatenate([x[0] for x in rows])
        assert len(ids) == round(n * rec["mean_steps"])
        a, b = min(q[3] for q in rows), max(q[4] for q in rows)
        assert 0 < a < b < 255
        s, p = [torch.cat([x[i] for x in rows]) for i in (1, 2)]
        # This measures truncation of reference silhouettes, not image quality.
        vis = []
        for w, c in zip(s.split(4096), p.split(4096), strict=True):
            uv, _, valid = geometry(relative(w, c), c[:, :13])
            assert valid.all()
            bad = uv.abs().amax(-1) >= 1
            vis.append(
                torch.stack(
                    [
                        bad[:, [*range(8), *range(30, 38)]].any(1),
                        bad[:, [*range(13, 29), *range(43, 59)]].any(1),
                    ],
                    1,
                )
            )
        out = torch.cat(vis).cpu().numpy()
        lost = set(x["seed"] - rec["first"] for x in rec["failures"])
        clear = set(range(n)) - set(ids[out.any(1)])
        return dict(
            n=n,
            frames=len(ids),
            full=len(clear),
            full_success=len(clear - lost),
            clipped_steps=out.sum(0).tolist(),
            rgb_range=[a, b],
        )


def run(root, out, first, n, modes):
    assert len(set(modes)) == len(modes) and all(k in MODES for k in modes)
    torch.set_num_threads(1)
    eye = Eye()
    paired.eyes = settings
    paired.observe = eye.frame

    def audit_panel(path, rec):
        k = rec["mode"].split("_")[0]
        assert (
            rec["first"] == first
            and rec["n"] == n
            and rec["model"] == sha(root / "last.pt")
        )
        rec["visibility"] = eye.audit(k, rec)
        atomic_json(path, rec)
        print(
            "scored",
            k,
            rec["success"],
            rec["visibility"],
            round(rec["elapsed"], 2),
            flush=True,
        )

    paired.atomic_json = audit_panel
    paired.main(root, out, n, first, [k + "_one" for k in modes], "late")
    assert not eye.log


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--first", type=int, default=55000000)
    p.add_argument("--modes", nargs="+", default=MODES)
    run(**vars(p.parse_args()))
