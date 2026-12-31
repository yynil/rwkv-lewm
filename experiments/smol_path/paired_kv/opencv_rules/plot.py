"""Render aggregate policy metrics using only the committed summary."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

TEAL, NAVY, GRAY, ORANGE, GRID = "#0A7869", "#132D3E", "#526D80", "#B94B16", "#D6E5E7"


def plot():
    data = json.loads(Path("summary.json").read_bytes())
    m = data["independent"]
    fig = plt.figure(figsize=(13.6, 7.5), facecolor="#F6F9FA")

    def title(x, y, msg, size, bold=False, color=NAVY):
        fig.text(
            x,
            y,
            msg,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            color=color,
            va="center",
            ha="left",
        )

    title(0.05, 0.925, "PushT   /   A geometric controller from RGB", 23, True)
    title(
        0.05,
        0.861,
        "Unmodified 300-action limit. Success requires strictly more than 95% coverage.",
        12,
        False,
        GRAY,
    )
    for x, metric, label in [
        (0.05, f"{m['wins']:,} / {m['n']:,}", "new starts solved"),
        (0.342, f"{m['mean_steps']:.2f}", "mean actions"),
        (0.552, f"{m['peak']:.2%}", "mean peak coverage"),
        (0.77, f"{m['policy_us'] / 1000:.3f} ms", "CPU time per decision"),
    ]:
        title(x, 0.755, metric, 21, True, TEAL)
        title(x, 0.705, label, 11, False, GRAY)
    title(0.05, 0.595, "Same starts, different control loops", 14, True)
    title(0.541, 0.595, "Does moving the image matter?", 14, True)
    title(0.05, 0.555, "100 starts per panel, two SFT seeds", 10, False, GRAY)
    title(0.541, 0.555, "100 other starts, paired across image shifts", 10, False, GRAY)

    def bars(pos, names, series):
        ax = fig.add_axes(pos, facecolor="#F6F9FA")
        n = len(names)
        for j, (legend, color, values) in enumerate(series):
            ys = [i + (j - 0.5) * 0.30 for i in range(n)]
            ax.barh(ys, values, height=0.235, color=color, label=legend, zorder=3)
            for y, v in zip(ys, values):
                ax.text(v + 2, y, f"{v:g}%", va="center", fontsize=10, color=color, weight="bold")
        ax.set_yticks(range(n), names)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(0, 120)
        ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=1)
        ax.tick_params(length=0, pad=7, labelcolor=GRAY, labelsize=10)
        ax.spines[:].set_visible(False)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.03, -0.16),
            ncol=2,
            frameon=False,
            labelcolor=NAVY,
            fontsize=10,
            handlelength=1.2,
            columnspacing=1.5,
        )

    groups = list(data["paired"].values())
    bars(
        [0.115, 0.222, 0.335, 0.275],
        ["Fixed", "Reserved"],
        [
            ("Hybrid SFT 40k", GRAY, [100 * d["sft"]["wins"] / d["sft"]["n"] for d in groups]),
            ("RGB rules", TEAL, [d["expert"]["wins"] for d in groups]),
        ],
    )
    stress = list(data["registered"]["cases"].values())
    bars(
        [0.641, 0.222, 0.32, 0.275],
        ["Unchanged", "Right 1 px", "Right 2 px", "XY ±3 px"],
        [
            ("Raw", ORANGE, [d["raw"]["wins"] for d in stress]),
            ("Rail alignment", TEAL, [d["corrected"]["wins"] for d in stress]),
        ],
    )
    title(
        0.05,
        0.062,
        "The controller uses the known goal and replans every action. SFT executes eight actions per plan. Camera tests use integer translations only.",
        10,
        False,
        GRAY,
    )
    fig.savefig("overview.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot()
