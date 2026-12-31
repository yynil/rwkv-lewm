"""Create the aggregate figure using only the public table, with no simulator dependency."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

here = Path(__file__).resolve().parent
data = json.loads((here / "counts.json").read_text())
fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.1))
fig.subplots_adjust(left=0.10, right=0.96, top=0.74, bottom=0.22, wspace=0.39)
fg = "#182f38"
fig.text(
    0.035,
    0.90,
    "PushT   /   Which part of a winning push gets credit?",
    fontsize=20,
    weight="bold",
    color=fg,
)
fig.text(
    0.036,
    0.828,
    "33,792 exploratory episodes     •     Frozen rule acts on 96 × 96 RGB     •     Simulator supplies the 90% switch",
    fontsize=11,
    color="#405d68",
)
for ax in axs:
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelcolor=fg)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e9eb", lw=0.8)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.invert_yaxis()
ar = data["pooled"]["arrivals"]
for y, label, color, keys in [
    (-0.17, "Logged", "#34578d", ("within8", "within24", "wins")),
    (0.17, "Rule takeover", "#067f65", ("rule_within8", "rule_within24", "rule_wins")),
]:
    xs = [ar[k] / ar["n"] * 100 for k in keys]
    bars = axs[0].barh([j + y for j in range(3)], xs, height=0.27, color=color, label=label)
    axs[0].bar_label(bars, labels=[f"{v:.1f}%" for v in xs], padding=4, fontsize=9, color=fg)
axs[0].set_yticks([0, 1, 2], ["+8 actions", "+24 actions", "Deadline"])
axs[0].set_title(
    "Success after reaching 90% (20,952 visits)",
    loc="left",
    fontsize=11.5,
    pad=11,
    weight="bold",
    color=fg,
)
axs[0].legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(-0.04, -0.105), fontsize=10)
axs[1].set_title(
    "Positive chunks with a negative ending",
    loc="left",
    fontsize=11.5,
    pad=11,
    weight="bold",
    color=fg,
)
for j, arm in enumerate(["FPO_1_96", "B_1_96", "C_1_72"]):
    s = data[arm]["tail_signs"]
    n = s["all_n"]
    v = s["all_negative"]
    m = s["all_positive_weight"]
    axs[1].barh(j, v / n * 100, height=0.39, color="#f1bb72")
    axs[1].barh(j, m / n * 100, height=0.39, color="#bb502d")
    axs[1].text(v / n * 100 + 3, j, f"{v:,} / {n:,}", va="center", fontsize=10, color=fg)
    axs[1].text(
        m / n * 50, j, f"{m:,}", va="center", ha="center", fontsize=9, color="white", weight="bold"
    )
axs[1].set_yticks([0, 1, 2], ["FPO", "B", "C"])
axs[1].text(
    0,
    -0.19,
    "Dark portion also had positive training weight.",
    transform=axs[1].transAxes,
    fontsize=10,
    color="#963919",
)
fig.text(
    0.036,
    0.028,
    "Left: matched remaining budgets.   Right: first 90% crossing inside a nonterminal positive chunk.   C covers rounds 1–72, FPO and B 1–96.",
    fontsize=9.4,
    color="#405d68",
)
fig.savefig(here / "rule_audit.png", dpi=160)
