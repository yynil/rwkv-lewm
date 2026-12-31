"""Rebuild the two completion curves from public aggregate counts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

INK = "#112E40"
GREY = "#536D7E"


def main():
    data = json.loads(Path("lerobot_summary.json").read_bytes())
    bins = data["independent_histograms_by_action_count"]
    summary = data["panels"]["independent"]["summary"]
    n = summary["n_episodes"]
    assert sum(bins["steps"]) == sum(bins["after90_steps"]) == n == summary["n_success"]
    assert np.dot(np.arange(len(bins["steps"])), bins["steps"]) == summary["actions"]
    fig = plt.figure(figsize=(13, 6.6), facecolor="#F5F9FA")

    def label(x, y, text, size, weight="normal", color=INK):
        fig.text(x, y, text, fontsize=size, weight=weight, color=color, ha="left", va="center")

    label(0.05, 0.916, "LeRobot PushT   /   RGB rule controller", 22, "bold")
    label(
        0.05,
        0.845,
        f"{n:,} of {n:,} solved   ·   96 × 96 RGB   ·   10 Hz   ·   Absolute XY commands   ·   First coverage above 95% ends the episode",
        11,
        color=GREY,
    )
    for col, (key, title, cap, color, ticks) in enumerate(
        [
            ("steps", "Actions from reset", 50, "#067768", [0, 10, 20, 30, 40, 50, 60, 70, 82]),
            (
                "after90_steps",
                "Actions after reaching 90% coverage",
                10,
                "#3564A1",
                [0, 4, 8, 10, 14, 18, 22, 28],
            ),
        ]
    ):
        x = 0.05 + col * 0.481
        label(x, 0.728, title, 15, "bold")
        values = np.cumsum(bins[key]) / n * 100
        median = int(np.searchsorted(values, 50))
        p99 = int(np.searchsorted(values, 99))
        label(
            x,
            0.669,
            f"Median {median}     /     99th percentile {p99}     /     Max {len(values) - 1}",
            11,
            color=GREY,
        )
        ax = fig.add_axes([x + 0.049, 0.24, 0.368, 0.377], facecolor="#F5F9FA")
        xx = np.arange(len(values))
        ax.grid(axis="y", color="#CFDEE4", linewidth=0.8)
        ax.fill_between(xx, 0, values, step="post", color=color, alpha=0.10)
        ax.step(xx, values, where="post", color=color, lw=2.6)
        ax.vlines(cap, 0, values[cap], linestyle="dashed", color=color, lw=1.2)
        ax.scatter([cap], [values[cap]], s=53, color=color, zorder=5)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xticks(ticks)
        ax.set_ylim(0, 104)
        ax.set_xlim(0, len(values) - 1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=GREY, labelsize=10)
        result = f"{values[cap]:.2f}% finished within {cap} " + (
            "actions" if not col else "more actions"
        )
        label(x, 0.13, result, 13, "bold", color)
    label(
        0.05,
        0.047,
        "Both curves show cumulative success over the same 10,000 starts. A zero on the right means the first crossing of 90% already solved the task.",
        10,
        color=GREY,
    )
    fig.savefig("lerobot_curves.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
