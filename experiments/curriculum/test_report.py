"""Report shape regression using synthetic measurements in a temporary directory."""

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import json
from long_report import ARMS, CAPS, POINTS, main
from plot_training import draw


def test_report():
    with TemporaryDirectory() as d:
        base = Path(d)
        for cap in CAPS:
            for arm in ARMS:
                tag = f"{cap}-{arm}"
                (base / (tag + ".json")).write_text(
                    json.dumps(dict(probe_train="dev", spec=dict(paths="test", arm=arm, cap=cap)))
                )
                vals = {}
                for mode in ["observed", "tracking", "free", "same_end", "blind", "blind_reset"]:
                    for key in ["angle_deg", "agent_px", "block_px"]:
                        n = (
                            len(POINTS)
                            if mode == "same_end"
                            else 16
                            if mode.startswith("blind")
                            else 512
                        )
                        vals[mode + "__" + key] = np.ones((111, n))
                np.savez(base / (tag + ".npz"), family=np.repeat(np.arange(37), 3), **vals)
        main(base)
        s = (base / "paired.csv").read_text()
        assert "mean257-512" in s and "last256,block_px,512" in s
        arms = {k: dict(loss=0.4, pred=0.11, ar16=0.21, ar64=0.32, grad=1.0) for k in ARMS}
        (base / "train.jsonl").write_text(json.dumps(dict(step=1, arms=arms)))
        (base / "progress.json").write_text(json.dumps(dict(step=1)))
        draw(base)
        assert (base / "curves.png").stat().st_size > 1000


if __name__ == "__main__":
    test_report()
