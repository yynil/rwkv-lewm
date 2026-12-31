"""Aggregate figure only. No frame, seed-level trajectory or model data is exported."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(data, dest):
    times = pd.read_csv(data / "time.csv")
    summary = pd.read_csv(data / "schedule.csv")
    m = summary[summary.model == "original"].set_index("lam").loc[["95", "80", "50", "local"]]
    updates = pd.read_csv(data / "updates.csv")
    entries = updates.groupby("lam").mean(numeric_only=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "text.color": "#152B40",
            "axes.labelcolor": "#344D63",
            "xtick.color": "#304A5D",
            "ytick.color": "#304A5D",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#CBD5E0",
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
        }
    )
    blue, teal, ember, ink = "#245BA6", "#048576", "#BE5129", "#152B40"
    fig, axs = plt.subplots(2, 2, figsize=(14.8, 9.5))
    fig.subplots_adjust(left=0.068, right=0.965, bottom=0.132, top=0.834, wspace=0.215, hspace=0.54)
    fig.text(
        0.042,
        0.941,
        "PushT   /   What GAE credits near the goal",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.043,
        0.899,
        "Hybrid  ·  Dense FPO  ·  Four runs  ·  Fit on rounds 1–24, replay on rounds 25–56  ·  Diagnostic only",
        fontsize=13,
        color="#476175",
    )
    for ax in axs.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4EAF0", linewidth=1)
        ax.tick_params(axis="both", length=0, pad=6)
    a, b, c, d = axs.ravel()
    a.set_title("A   Success prediction above 90% coverage", loc="left", pad=13)
    # Merge the last two bins so the far end does not rest on just 25 observations.
    q = times[["observed", "original", "calibrated"]].to_numpy()
    y = np.vstack((q[:5], np.average(q[5:], axis=0, weights=times.n[5:])))
    for k, (label, color, mk) in enumerate(
        [("Observed", ink, "o"), ("Critic", ember, "s"), ("Calibrated", teal, "D")]
    ):
        a.plot(
            np.arange(6),
            100 * y[:, k],
            label=label,
            color=color,
            marker=mk,
            linewidth=2.5,
            markersize=6,
        )
    a.set_xticks(np.arange(6), ["1–8", "9–24", "25–48", "49–96", "97–160", ">160"])
    a.set_ylim(0, 80)
    a.set_yticks(np.arange(0, 81, 20))
    a.yaxis.set_major_formatter(PercentFormatter(100))
    a.legend(ncol=3, loc="upper left", frameon=False, columnspacing=1.3, handlelength=1.7)
    a.set_xlabel("Physical steps remaining at the decision")
    b.set_title("B   Positive advantages on eventual wins", loc="left", pad=13)
    x = np.arange(4)
    for dx, k, n, color, label in [
        (-0.184, "worse_win", 310, ember, "Worse pose  (310)"),
        (0.184, "stall_win", 573, blue, "Still for 24 steps  (573)"),
    ]:
        bars = b.bar(x + dx, m[k] * 100 / n, width=0.345, label=label, color=color)
        b.bar_label(bars, fmt="%.0f%%", padding=3, fontsize=10)
    b.set_xticks(x, ["0.95", "0.80", "0.50", "Local"])
    b.set_ylim(0, 134)
    b.set_yticks(np.arange(0, 101, 25))
    b.yaxis.set_major_formatter(PercentFormatter(100))
    b.set_xlabel("GAE λ with the original critic")
    b.legend(loc="upper center", frameon=False, ncol=2, columnspacing=1.5, handlelength=1.3)
    c.set_title("C   Share of squared advantage by position", loc="left", pad=13)
    low = np.zeros(4)
    for y, color, label in [
        (m.terminal, ember, "Last"),
        (m.last3 - m.terminal, "#EAB468", "Previous two"),
        (1 - m.last3, "#CADCF1", "Earlier"),
    ]:
        bars = c.bar(x, 100 * y, width=0.65, bottom=low, color=color, label=label)
        if label == "Last":
            c.bar_label(
                bars,
                labels=[f"{v:.1%}" for v in y],
                label_type="center",
                fontsize=10,
                color="white",
                weight="bold",
            )
        low += 100 * y
    c.set_ylim(0, 121)
    c.set_yticks(np.arange(0, 101, 25))
    c.yaxis.set_major_formatter(PercentFormatter(100))
    c.set_xticks(x, ["0.95", "0.80", "0.50", "Local"])
    c.set_xlabel("GAE λ across all 135,787 held-out decisions")
    c.legend(ncol=3, loc="upper center", frameon=False, columnspacing=1.5, handlelength=1.4)
    d.set_title("D   Round 49 update versus λ = 0.95", loc="left", pad=13)
    x = np.arange(4)
    fields = ["adv_cos", "gradient_cos", "step_cos", "action_cos"]
    for delta, l, color in [(-0.184, 80, teal), (0.184, 50, blue)]:
        bars = d.bar(
            x + delta, entries.loc[l, fields], width=0.35, color=color, label=f"λ = {l / 100:.2f}"
        )
        d.bar_label(bars, fmt="%.2f", fontsize=10, padding=3)
    d.set_ylim(0, 1.25)
    d.set_yticks(np.arange(0, 1.01, 0.25))
    d.legend(ncol=2, loc="upper center", frameon=False)
    d.set_xticks(x, ["Advantage", "Gradient", "AdamW step", "Action shift"])
    d.set_xlabel("Mean cosine similarity across four checkpoint replays")
    fig.text(
        0.043,
        0.059,
        "Local uses λ = 0.50 from 90% coverage and 0.95 below it. Panels B and C count decisions. Squared advantage measures the weights before the policy gradient.",
        fontsize=10.5,
        color="#40596F",
    )
    fig.text(
        0.043,
        0.030,
        "Panel D restores the same optimizer moments and uses the same actions. A single replay does not establish closed-loop improvement.",
        fontsize=10.5,
        color="#40596F",
    )
    fig.savefig(dest, dpi=135, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), Path(sys.argv[2]))
