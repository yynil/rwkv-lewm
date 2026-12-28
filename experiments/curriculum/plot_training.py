"""Committed updates only. Keep the stage boundaries explicit."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from long_report import ARMS, COLORS


def draw(root):
    def read(p):
        return json.loads(p.read_text())

    n = read(root / "progress.json")["step"]
    if not n:
        return
    with (root / "train.jsonl").open() as stream:
        rows = [json.loads(next(stream)) for _ in range(n)]
    assert all(row["step"] == i for i, row in enumerate(rows, 1))
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for a, c in zip(ARMS, COLORS):
        for ax, (title, k) in zip(
            axes.flat,
            [
                ("Total objective", "loss"),
                ("One-step MSE", "pred"),
                ("Open-loop MSE at 16", "ar16"),
                ("Open-loop MSE at 64", "ar64"),
                ("Gradient before clipping", "grad"),
            ],
        ):
            ax.plot([r["step"] for r in rows], [r["arms"][a][k] for r in rows], label=a, color=c)
            ax.set_title(title)
            if a == ARMS[0]:
                for j in [144, 216]:
                    ax.axvline(j, ls="--", color="grey")
                ax.set_xlim(0, 264)
                ax.set_xlabel("Paired optimizer update")
        data = []
        for e in range(1, 11):
            files = [root / f"direct-{e:02}-{k}.json" for k in ARMS]
            if not all(f.exists() for f in files):
                break
            data.append(read(root / f"direct-{e:02}-{a}.json")["means"]["success"] * 100)
        axes[2, 1].plot(range(1, len(data) + 1), data, "o-", color=c)
    axes[2, 1].set_title("Direct success · 111 held-out cases (%)")
    axes[2, 1].set_xlabel("Epoch")
    axes[2, 1].set_xlim(0.5, 10.5)
    axes[0, 0].legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.suptitle("PushT   /   64 → 128 → 256 steps    ·    full BPTT", weight="bold")
    tmp = root / "curves.tmp"
    fig.savefig(tmp, format="png", dpi=145)
    tmp.replace(root / "curves.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent / "runs/paired")
