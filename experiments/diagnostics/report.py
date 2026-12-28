"""Standalone CPU reporting with paired resampling at the independent split unit."""

import csv
import json
import os
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bootstrap(n):
    # Counts for 5000 resamples; every curve and contrast uses identical draws.
    return np.random.default_rng(73021).multinomial(n, np.full(n, 1 / n), 5000) / n


def run(root):
    def read(name):
        return json.loads((root / name).read_text())

    spec = read("spec.json")
    arms = spec["config"]["arms"]
    table = {}
    reference = None
    for arm in arms:
        data = read(f"scores-{arm}.json")
        aux = read(f"transfer-{arm}.json")
        fingerprint = (data["families"], data["counts"], aux["source"], aux["train"], aux["val"])
        if reference is None:
            reference = fingerprint
        assert fingerprint == reference
        for section in ("history", "future"):
            for mode, metrics in data[section].items():
                table[section, arm, mode] = {name: np.array(v) for name, v in metrics.items()}
        for k, v in aux["by_episode"].items():
            table["TwoRoom", arm, k] = {"agent_px": np.array(v)}
    n = len(reference[0])
    boot = bootstrap(n)
    # Reuse a single bootstrap matrix for all contrasts on TwoRoom episodes.
    other = bootstrap(reference[-1]["n"])
    stats = {}
    lines = []

    def add(key, metrics):
        section = key[0]
        weights = other if section == "TwoRoom" else boot
        for name, values in metrics.items():
            assert values.shape == (weights.shape[1], 10) and np.isfinite(values).all()
            mean = values.mean(0)
            lo, hi = np.quantile(weights @ values, [0.025, 0.975], axis=0)
            stats[(*key, name)] = (mean, lo, hi)
            lines.extend([*key, name, i + 1, mean[i], lo[i], hi[i]] for i in range(10))

    def diff(section, a, m, b, k):
        x, y = table[section, a, m], table[section, b, k]
        add((section, a, m, b, k), {f: x[f] - y[f] for f in x.keys() & y.keys()})

    for (s, a, m), metrics in table.items():
        add((s, a, m, "", ""), metrics)
        if m != "carry":
            diff(s, a, "carry", a, m)
        if m == "masked":
            diff(s, a, "masked", a, "masked_reset")
    for s in ("history", "future", "TwoRoom"):
        for a, b in [("RWKV", "Full"), ("Hybrid", "Full"), ("Hybrid", "RWKV")]:
            for m in (
                ["carry", "reset"] if s == "TwoRoom" else ["carry", "episode", "reset", "recent2"]
            ):
                diff(s, a, m, b, m)
    tmp = root / "paired.csv.tmp"
    with tmp.open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "section",
                "arm",
                "mode",
                "minus_arm",
                "minus_mode",
                "metric",
                "step",
                "estimate",
                "lower95",
                "upper95",
            ]
        )
        w.writerows(sorted(lines))
    os.replace(tmp, root / "paired.csv")
    colors = dict(Full="#2d65b0", RWKV="#b44d0b", Hybrid="#007d63")
    x = np.arange(1, 11)

    def draw(ax, s, a, m, name, style="-", band=True):
        mean, lo, hi = stats[s, a, m, "", "", name]
        ax.plot(x, mean, style, color=colors[a], lw=2 if style == "-" else 1.4, label=a)
        if band:
            ax.fill_between(x, lo, hi, color=colors[a], alpha=0.09)

    def layout(axes):
        for ax in axes.flat:
            ax.grid(alpha=0.18)
            ax.set_xticks([1, 3, 5, 7, 10])
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=9)

    def save(fig, name, title, footer):
        label = "SMOKE TEST   |   " if spec["small"] else ""
        fig.suptitle(label + title, fontsize=17, x=0.06, y=0.97, ha="left", weight="bold")
        fig.text(0.06, 0.025, footer, fontsize=10, color="#33465b")
        fig.subplots_adjust(top=0.88, bottom=0.10, left=0.065, right=0.98, hspace=0.45, wspace=0.30)
        tmp = root / (name + ".tmp")
        fig.savefig(tmp, format="png", dpi=160)
        plt.close(fig)
        os.replace(tmp, root / name)

    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    panels = [
        ("history", "block_gain", "Past block position  /  ΔR²"),
        ("history", "velocity_gain", "Past agent velocity  /  ΔR²"),
        ("history", "action_gain", "Past actions  /  ΔR²"),
        ("future", "block_px", "Future block  /  px"),
        ("future", "angle_deg", "Future rotation  /  degrees"),
        ("future", "agent_px", "Future agent  /  px"),
        ("future", "agent_velocity", "Future agent velocity  /  L2"),
        ("future", "latent_mse", "Future Z  /  MSE"),
        ("TwoRoom", "agent_px", "TwoRoom transfer  /  px"),
    ]
    for ax, (s, k, title) in zip(axes.flat, panels, strict=True):
        ax.set_title(title, loc="left", fontsize=11)
        for a in arms:
            draw(ax, s, a, "carry", k)
            if s != "history":
                draw(ax, s, a, "reset", k, "--", False)
        if s == "history":
            ax.axhline(0, color="#64758c", lw=1)
        elif k != "latent_mse":
            ax.plot(x, stats[s, "Full", "persist_physics", "", "", k][0], ":", color="#555")
        else:
            for a in arms:
                draw(ax, s, a, "persist_z", k, ":", False)
        ax.set_xlabel(
            "Lag (5 frames / step)" if s == "history" else "Horizon (5 frames / step)", fontsize=9
        )
    layout(axes)
    axes[0, 0].legend(loc="best", frameon=False, fontsize=8)
    save(
        fig,
        "curves.png",
        f"Frozen dynamics    /    PushT · {n} families    +    TwoRoom · {reference[-1]['n']} episodes",
        "History vs reset   |   Forecasts with carry (solid), reset (dashed), persistence (dotted)   |   Shading shows pointwise 95% bootstrap intervals",
    )
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for col, a in enumerate(arms):
        for row, (s, k, title) in enumerate(
            [
                ("history", "action_gain", "Past action ΔR²"),
                ("future", "block_px", "Block error, px"),
                ("future", "angle_deg", "Angle error, degrees"),
            ]
        ):
            ax = axes[row, col]
            ax.set_title(f"{a}   /   {title}", loc="left", fontsize=11)
            for (section, arm, mode), metrics in table.items():
                if (
                    section == s
                    and arm == a
                    and mode not in ("observed_z", "persist_z", "persist_physics")
                ):
                    ax.plot(
                        x,
                        metrics[k].mean(0),
                        label=mode,
                        lw=2.4 if mode == "carry" else 1.3,
                        linestyle="--"
                        if mode in ("masked", "masked_reset", "wrong_action")
                        else "-",
                    )
            if row == 2:
                ax.legend(
                    bbox_to_anchor=(0.48, -0.14),
                    loc="upper center",
                    frameon=False,
                    fontsize=8,
                    ncol=3,
                )
    layout(axes)
    save(
        fig,
        "controls.png",
        "Memory interventions    /    same anchors and frozen weights",
        "Top row shows lag. Lower rows show forecast horizon. Each step covers five environment actions.",
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
