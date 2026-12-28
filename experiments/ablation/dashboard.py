"""Render only committed progress. Isolated .plotenv, no torch."""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = Path(__file__).resolve().parent / "runs/pusht-intent-s3072"


def draw(root):
    def read(name):
        return json.loads((root / name).read_text())

    cfg = read("config.json")
    steps = read("progress.json")["step"]
    with (root / "train.jsonl").open() as f:
        data = [json.loads(next(f)) for _ in range(steps)]
    if not data:
        return
    fig, axes = plt.subplots(4, 3, figsize=(16, 14), layout="constrained")
    colors = ["#268c80", "#cf4837", "#773995", "#4345b8"]
    for a, c in zip(cfg["arms"], colors):
        mode = "carry"
        x = [d["step"] for d in data]
        rows = [d["arms"][a] for d in data]
        for ax, k in zip(
            axes[:2].flat, ["world_loss", "pred", "action_loss", "grad", "sadl", "clip"]
        ):
            if a == "A" and k == "action_loss":
                continue
            v = np.array([r["grad"] > 1 if k == "clip" else r[k] for r in rows])
            sm = np.cumsum(np.r_[0.0, v])
            i = np.arange(1, len(v) + 1)
            j = np.maximum(0, i - 10)
            ax.plot(x, (sm[i] - sm[j]) / (i - j), label=a, color=c, lw=1.4)
        epochs = [
            e for e in range(1, cfg["epochs"] + 1) if (root / f"val-{e:02}-{a}-cal.json").exists()
        ]
        for bn, style in [("raw", ":"), ("cal", "-")]:
            vals = [read(f"val-{e:02}-{a}-{bn}.json") for e in epochs]
            for ax, key in zip(axes[2], ["mse", "relative", "shuffled"]):
                ax.plot(epochs, [v[mode][key] for v in vals], style, color=c, marker=".", lw=1.4)
        for ax, k in zip(axes[3], ["H", "Z"]):
            ax.plot(epochs, [v[k]["erank_cov"] for v in vals], ".-", color=c)
        if a == "A":
            continue
        epochs = [e for e in epochs if (root / f"direct-{e:02}-{a}.json").exists()]
        axes[3, 2].plot(
            epochs,
            [read(f"direct-{e:02}-{a}.json")["means"]["success"] for e in epochs],
            ".-",
            color=c,
        )
    for i, (ax, title) in enumerate(
        zip(
            axes.flat,
            [
                "World objective",
                "Prediction MSE",
                "Weighted actor NLL",
                "World norm before clipping",
                "Weighted SADL",
                "World fraction clipped",
                "Validation MSE",
                "MSE / persistence",
                "Shuffled action MSE",
                "H covariance effective rank",
                "Z covariance effective rank",
                "Direct success rate",
            ],
        )
    ):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Paired optimizer step" if i < 6 else "Epoch")
        if i >= 6:
            ax.set_xticks(range(1, 11))
        ax.grid(alpha=0.18)
        if i == 3:
            ax.axhline(1, ls=":", color="grey")
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle(
        f"PushT   /   Hybrid 3:1   /   A world / B joint / C stop-grad   /   step {steps}   /   epoch {data[-1]['epoch']}     •     trailing 10 steps     •     validation dotted raw, solid calibrated     •     ranks and Direct calibrated"
    )
    fig.savefig(root / f"curves.{os.getpid()}.tmp.png", dpi=125)
    os.replace(root / f"curves.{os.getpid()}.tmp.png", root / "curves.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(RUN)
