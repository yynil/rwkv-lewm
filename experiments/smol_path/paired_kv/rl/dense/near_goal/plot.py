"""Plot paired action experiments. Publication contains no images or commands from the simulator."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from effects import data

matplotlib.use("Agg")
from matplotlib import pyplot as plt

INK = "#192e42"
MUTED = "#465e70"
COLORS = ["#2b536c", "#007c78", "#c27325"]


def panel(ax, title, counts, labels, total, colors):
    y = np.arange(len(counts))
    ax.set_title(title, fontsize=13, loc="left", weight="bold", pad=13, color=INK)
    ax.barh(y, [100] * len(y), color="#eef3f5", height=0.54)
    for j, (n, k) in enumerate(zip(counts, labels, strict=True)):
        pct = 100 * n / total
        ax.barh(j, pct, height=0.54, color=colors[j])
        ax.text(-4, j, k, ha="right", va="center", fontsize=11, color=INK)
        ax.text(104, j, f"{n:>3}  ({pct:.1f}%)", ha="left", va="center", fontsize=11, color=INK)
    ax.set_xlim(-24, 150)
    ax.set_ylim(len(y) - 0.43, -0.55)
    ax.set_axis_off()


def chart(w, out):
    d = data(w)
    a = d[(d["mode"] == "first") & (d.origin == "sft") & (d.version == "sft")].copy()
    touch = pd.read_csv(w / "first_contact.csv")
    a = a.merge(
        touch[["episode", "cycle", "contact_step", "stationary"]],
        on=["episode", "cycle"],
        validate="1:1",
    )
    assert len(a) == 179 * 4 and a.scene.nunique() == 129 and (a.stationary == a.flat).all()
    a["touch"] = (a.contact_step > 0).astype(int)
    m = d[(d["mode"] == "mid") & (d.start >= 0.9)]
    assert len(m) == 87 * 2
    f = plt.figure(figsize=(13.5, 8.0), dpi=155, facecolor="white")
    f.text(
        0.045,
        0.94,
        "PushT   /   Frequent replanning reduces both slips and contact",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    f.text(
        0.046,
        0.895,
        "40k SFT  ·  179 matched decision states from 129 scenes  ·  up to 32 more actions  ·  no exploration jitter",
        fontsize=12,
        color=MUTED,
    )
    main = f.add_gridspec(
        2, 2, left=0.047, right=0.965, bottom=0.415, top=0.80, hspace=0.55, wspace=0.13
    )
    for ax, (key, label) in zip(
        main,
        [
            ("hit", "Reached success (>95%)"),
            ("lost", "Fell below 90% at least once"),
            ("touch", "Touched the T at least once"),
            ("stationary", "T never moved"),
        ],
        strict=True,
    ):
        panel(
            f.add_subplot(ax),
            label,
            [a[a.cycle == k][key].sum() for k in ("8", "4", "2")],
            ["8 steps", "4 steps", "2 steps"],
            179,
            COLORS,
        )
    f.add_artist(plt.Line2D([0.05, 0.95], [0.368, 0.368], color="#cad8dd", linewidth=0.9))
    f.text(
        0.045,
        0.30,
        "Mid-plan check   /   Keep the original plan or replan at action four?",
        fontsize=15,
        color=INK,
        weight="bold",
    )
    f.text(
        0.046,
        0.255,
        "87 paired states still at or above 90% after the first four actions. Each comparison starts with the same action history.",
        color=MUTED,
        fontsize=11,
    )
    low = f.add_gridspec(1, 2, left=0.047, right=0.965, bottom=0.060, top=0.164, wspace=0.13)
    for ax, (key, label) in zip(
        low,
        [("fall4", "Slipped in the next 4 actions"), ("hit", "Succeeded in the next 12 actions")],
        strict=True,
    ):
        panel(
            f.add_subplot(ax),
            label,
            [m[m.cycle == k][key].sum() for k in ("8", "4")],
            ["Keep", "Replan"],
            87,
            COLORS[:2],
        )
    f.text(
        0.046,
        0.013,
        "Counts refer to starts. These are local tests from near-goal states, so they do not estimate full-task success.",
        fontsize=10,
        color=MUTED,
    )
    out.mkdir(exist_ok=True, parents=True)
    f.savefig(out / "near_goal.png")
    plt.close(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    chart(args.work, args.out)
