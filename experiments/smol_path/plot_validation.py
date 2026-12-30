"""Plot completed SO-100 epochs from the atomic checkpoint receipt and validation summaries."""

import argparse
import json
import math
import os
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


def load_epochs(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    saved = read("saved.json")
    history = read("world.json")
    cfg = history["spec"]
    rows = history["rows"]
    assert cfg["initialization"] == "random_no_parent" and cfg["parent"] is None
    assert saved["step"] == history["step"] == len(rows) == saved["epoch"] * cfg["steps_per_epoch"]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    summaries = []
    for epoch in range(1, saved["epoch"] + 1):
        d = read(f"validation-{epoch:02}.json")
        assert sum(r["epoch"] == epoch for r in rows) == cfg["steps_per_epoch"]
        for length, n in [(64, 646), (128, 963)]:
            x = d[str(length)]
            assert x["windows"] == n and x["bn"] == "raw" and x["epoch"] == epoch
            grads = [r["grad"] for r in rows if r["length"] == length and r["epoch"] == epoch]
            assert grads and all(math.isfinite(g) for g in grads)
            x["clipped"] = sum(g > 1 for g in grads) / len(grads)
        summaries.append(d)
    return summaries


def plot(folder, dest, length):
    summaries = load_epochs(folder)
    epochs = list(range(1, len(summaries) + 1))
    records = [s[str(length)] for s in summaries]
    count = records[-1]["windows"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.7), dpi=125, facecolor="#f5f8fb")
    fig.subplots_adjust(left=0.068, right=0.98, top=0.825, bottom=0.12, hspace=0.48, wspace=0.26)
    fig.text(
        0.068,
        0.93,
        "SO-100    /    Held-out prediction and representation",
        weight="bold",
        color="#183752",
        fontsize=19,
    )
    fig.text(
        0.068,
        0.878,
        f"{length}-step windows   ·   {count} validation windows   ·   Training BN statistics   ·   Through epoch {epochs[-1]}",
        fontsize=12,
        color="#26516b",
    )
    teal, blue, rust, purple = "#007871", "#00578d", "#bd572a", "#784391"

    def trace(ax, name, values, color, ls="-"):
        values = list(values)
        assert all(math.isfinite(x) for x in values)
        ax.plot(
            epochs, values, ls, color=color, linewidth=1.9, marker="o", markersize=4, label=name
        )

    def errors(k):
        return [v["errors"][k]["mean"] for v in records]

    a, b, c, d, e, f = axes.flat
    trace(a, "One-step", errors("one"), blue)
    trace(a, "Persistence", errors("persistence"), rust, "--")
    trace(b, "Direct", errors("direct"), blue)
    trace(b, "Recursive", errors("free"), purple)
    trace(b, "Fixed initial", errors("static"), rust, "--")
    for k, name, col in [("direct", "Direct", blue), ("free", "Recursive", purple)]:
        trace(
            c,
            name,
            [(x - y) * 1000 for x, y in zip(errors(k + "_shuffled"), errors(k), strict=True)],
            col,
        )
    c.axhline(0, ls="--", lw=1, color="#778593")
    for k, col in [("H", teal), ("Z", purple)]:
        trace(d, k, [r[k]["erank_cov"] for r in records], col)
        trace(e, k, [r[k]["energy"] for r in records], col)
    for k, col in [("64", teal), ("128", purple)]:
        trace(
            f, k + " steps", [r[k]["clipped"] for r in summaries], col, "--" if k == "64" else "-"
        )
    f.yaxis.set_major_formatter(PercentFormatter(1))
    f.set_ylim(-0.05, 1.35)
    f.set_yticks([0, 0.25, 0.5, 0.75, 1])
    titles = [
        "One-step MSE",
        "Open-loop MSE",
        "Shuffled minus aligned MSE × 1,000",
        "Effective rank of covariance",
        "Centered energy",
        "Training updates clipped",
    ]
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.set_xticks(epochs)
        ax.grid(axis="y", color="#dee6ec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors="#3e5d72")
        if ax is not f:
            lo, hi = ax.get_ylim()
            ax.set_ylim(min(0, lo), hi + 0.26 * (hi - lo))
        ax.legend(loc="upper center", fontsize=8.7, frameon=False, ncol=3, columnspacing=1)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    fig.text(
        0.068,
        0.024,
        "Positive action differences favor aligned controls. H is the encoder output and Z is its projection. Training clipping uses a global norm threshold of 1.",
        fontsize=9.5,
        color="#375d76",
    )
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp.png")
    fig.savefig(tmp)
    plt.close(fig)
    os.replace(tmp, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--length", type=int, choices=[64, 128], default=128)
    args = parser.parse_args()
    plot(args.folder, args.dest, args.length)
