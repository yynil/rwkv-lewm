"""Record all trajectory metrics and family-paired contrasts. No CUDA dependency."""

import csv
import json
import os
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from long_grid import POINTS

CAPS = ("64", "128", "256")
ARMS = ("Full", "RWKV", "Hybrid")
COLORS = ("#1b5bb5", "#bc4f11", "#008465")


def grouped(v, g):
    return np.stack([v[g == k].mean(0) for k in np.unique(g)])


def panel(root):
    series = {}
    signature = None
    for cap in CAPS:
        for arm in ARMS:
            tag = f"{cap}-{arm}"
            row = json.loads((root / (tag + ".json")).read_text())
            with np.load(root / (tag + ".npz")) as data:
                fam = data["family"]
                assert len(fam) == 111 and np.all(np.unique(fam, return_counts=True)[1] == 3)
                key = (row["probe_train"], row["spec"]["paths"], fam.tolist())
                if signature is None:
                    signature = key
                assert key == signature and row["spec"]["arm"] == arm and row["spec"]["cap"] == cap
                for name in data.files:
                    if name == "family":
                        continue
                    mode, metric = name.split("__")
                    x = data[name]
                    assert np.isfinite(x).all() and x.shape == (
                        111,
                        len(POINTS)
                        if mode == "same_end"
                        else 16
                        if mode.startswith("blind")
                        else 512,
                    )
                    series[cap, arm, mode, metric] = grouped(x, fam)
    return series


def summary(series, root):
    rng = np.random.default_rng(73021)
    weights = rng.multinomial(37, np.full(37, 1 / 37), 5000) / 37
    contrasts = []
    for (c, a, m, k), v in series.items():

        def emit(c2="", a2="", m2=""):
            ref = (c2, a2, m2, k)
            if c2 and ref not in series:
                return
            dif = v - series[ref] if c2 else v
            if m == "same_end":
                points = POINTS
                scores = dif
            else:
                points = [h for h in POINTS if h <= v.shape[1]]
                scores = dif[:, np.array(points) - 1]
            for i, t in enumerate(points):
                contrasts.append(([c, a, m, c2, a2, m2, k, str(t)], scores[:, i]))
            if v.shape[1] == 512:
                contrasts.append(([c, a, m, c2, a2, m2, k, "mean257-512"], dif[:, 256:].mean(1)))

        emit()
        for x, y in [("RWKV", "Full"), ("Hybrid", "Full"), ("Hybrid", "RWKV")]:
            if x == a:
                emit(c, y, m)
        for prior in CAPS[: CAPS.index(c)]:
            emit(prior, a, m)
        for mode in dict(
            observed=["persist_obs", "static_obs", "wrong_obs"],
            free=["observed", "persist_free", "static_free", "wrong_free"],
            tracking=["tracking_reset", "tracking_image"],
            blind=["blind_reset"],
        ).get(m, []):
            emit(c, a, mode)
        if m == "same_end":
            for h in (8, 16, 64, 128, 256):
                contrasts.append(
                    ([c, a, m, c, a, f"last{h}", k, "512"], v[:, -1] - v[:, POINTS.index(h)])
                )
    tmp = root / "paired.csv.tmp"
    with tmp.open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "cap",
                "arm",
                "mode",
                "minus_cap",
                "minus_arm",
                "minus_mode",
                "metric",
                "step",
                "mean",
                "lower95",
                "upper95",
            ]
        )
        for j in range(0, len(contrasts), 128):
            names, scores = zip(*contrasts[j : j + 128])
            values = np.stack(scores, 1)
            lo, hi = np.quantile(weights @ values, [0.025, 0.975], axis=0)
            for key, avg, low, high in zip(names, values.mean(0), lo, hi, strict=True):
                w.writerow([*key, avg, low, high])
    os.replace(tmp, root / "paired.csv")


def draw(series, root, metric, title, filename):
    fig, axes = plt.subplots(4, 3, figsize=(14, 13), sharex="col", sharey="row")
    for j, c in enumerate(CAPS):
        for i, (m, label) in enumerate(
            [
                ("tracking", "Tracked current state"),
                ("observed", "Observed · next step"),
                ("free", "From initial latent"),
                ("same_end", "Same endpoint"),
            ]
        ):
            ax = axes[i, j]
            for a, col in zip(ARMS, COLORS, strict=True):
                v = series[c, a, m, metric].mean(0)
                if m == "same_end":
                    ax.plot(POINTS, v, ".-", color=col, label=a)
                else:
                    ax.plot(np.arange(8, 513, 8), v.reshape(-1, 8).mean(1), color=col, label=a)
            ax.axvline(int(c), color="#444", ls="--", lw=1)
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xscale("log", base=2)
            ax.set_xticks(
                [1, 4, 8, 16, 32, 64, 128, 256, 512], [1, 4, 8, 16, 32, 64, 128, 256, 512]
            )
            if i == 0:
                ax.set_title(f"Stage ending at {c} steps")
            if j == 0:
                ax.set_ylabel(label)
            if i == 3:
                ax.set_xlabel("History length at step 512")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "PushT · " + title + "    /    111 continuous trajectories",
        x=0.065,
        ha="left",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.07,
        0.022,
        "Top three rows average consecutive 8-step bins. Dashed lines mark training limits. Lower error is better.",
    )
    fig.subplots_adjust(top=0.9, bottom=0.1, left=0.07, right=0.98, hspace=0.18, wspace=0.08)
    fig.savefig(root / (filename + ".tmp"), format="png", dpi=150)
    plt.close(fig)
    os.replace(root / (filename + ".tmp"), root / filename)


def main(root):
    series = panel(root)
    assert len(series) > 0
    summary(series, root)
    for k, title, file in [
        ("block_px", "block position error (px)", "curves.png"),
        ("angle_deg", "block rotation error (deg)", "angles.png"),
        ("agent_px", "agent position error (px)", "agent.png"),
    ]:
        draw(series, root, k, title, file)


if __name__ == "__main__":
    main(Path(__file__).resolve().parent / "runs/paired/evaluation")
