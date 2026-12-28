"""Physical coverage check for the frozen trajectory bank, with no model scores."""

import json
from pathlib import Path
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


def main():
    root = Path(__file__).resolve().parent
    folder = root / "runs/paths"
    rows = json.loads((folder / "manifest.json").read_text())
    assert len(rows) == 111
    travel, contacts, paths = [], [], []
    for row in rows:
        with np.load(folder / row["file"]) as f:
            q = f["phys"][:, 2:4]
            paths.append(q)
            dist = np.linalg.norm(np.diff(q, axis=0), axis=1)
            assert np.isclose(dist.sum(), row["travel"])
            travel.append(dist.cumsum())
            contacts.append(f["contacts"] > 0)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), width_ratios=[1, 1.25, 1.25])
    fig.suptitle(
        "PushT   /   111 continuous simulator trajectories",
        x=0.06,
        weight="bold",
        fontsize=18,
        ha="left",
    )
    fig.text(
        0.06,
        0.85,
        "37 held-out families   ·   3 trials each   ·   5 simulator actions per model step   ·   no model scores",
        color="#526278",
    )
    ax = axes[0]
    idx = np.argsort([r["travel"] for r in rows])[55]
    xy = paths[idx]
    line = LineCollection(np.stack([xy[:-1], xy[1:]], 1), cmap="viridis", linewidth=2)
    line.set_array(np.arange(1, 257))
    ax.add_collection(line)
    ax.scatter(*xy[0], marker="o", s=48, color="#44105b", zorder=3, label="Start")
    ax.scatter(*xy[-1], marker="X", s=76, color="#e8a427", zorder=3, label="End")
    ax.set(
        xlim=(0, 512),
        ylim=(512, 0),
        aspect="equal",
        xlabel="Simulator x (px)",
        ylabel="Simulator y (px)",
    )
    ax.legend(frameon=False, loc="lower left", ncol=2, fontsize=9)
    t = np.arange(1, 257)
    lo, mid, hi = np.percentile(travel, [10, 50, 90], axis=0)
    axes[1].fill_between(t, lo, hi, color="#c7e1fb", label="10th to 90th percentile")
    axes[1].plot(t, mid, color="#1d5f9e", label="Median")
    axes[1].legend(frameon=False, fontsize=9)
    bins = np.mean(contacts, axis=0).reshape(16, 16).mean(1)
    axes[2].bar(t[15::16] - 7.5, bins * 100, width=14, color="#188473")
    axes[2].set_ylim(0, max(60, 110 * max(bins)))
    for ax in axes[1:]:
        ax.set(xticks=[1, 64, 128, 192, 256], xlim=(0, 257), xlabel="Model step")
    for ax, title in zip(
        axes,
        [
            "Block path · median travel trial",
            "Cumulative block travel (px)",
            "Steps with contact (%) · 16-step bins",
        ],
    ):
        ax.set_title(title, fontsize=11, loc="left", pad=10)
        ax.grid(alpha=0.16)
        ax.spines[["right", "top"]].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.72, bottom=0.15, wspace=0.3)
    out = root / "results/paths.png"
    fig.savefig(out.with_suffix(".tmp"), format="png", dpi=135)
    os.replace(out.with_suffix(".tmp"), out)


if __name__ == "__main__":
    main()
