"""Check paired PushT receipts and plot the verified epochs and closed-loop tests."""

from pathlib import Path
import sys
import json
import hashlib
import math
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from action_periods import contrast, validate_rows

NAMES = ["SmolVLA", "Hybrid"]
COLORS = ["#2455a5", "#cc571e"]


def read(p):
    return json.loads(p.read_bytes())


def verify(root):
    meta = read(root / "learning.json")
    spec = read(root / "spec.json")
    assert spec == meta["spec"] and spec["epochs"] == 25 and spec["steps"] == 1250
    assert spec["trainable"] == 99880992 and spec["batch"] == 512 and spec["periods"] == [50, 10]
    assert spec["warmup"] == 41 and spec["starts"] == [1000, 1099] and spec["plan"] == 50
    check = read(root / "verified.json")
    assert len(check["ranks"]) == 4
    assert all(
        r["matched_expert_grads"] == 153
        and r["same_prefix_action_max"] == 0
        and r["separate_kv_layers"] == 16
        and r["history_effect_mae"] > 0
        for r in check["ranks"]
    )
    hist = read(root / "history.json")
    assert hist["frames"] == 25650 and hist["replay_max_relative"] < 0.025
    rows = meta["rows"]
    assert 1 <= len(rows) <= 25 and len(rows) == len(meta["commits"])
    for i, (row, commit) in enumerate(zip(rows, meta["commits"], strict=True), 1):
        assert row["epoch"] == i == commit["epoch"] and row["step"] == 50 * i
        order = np.random.default_rng(999 + i).permutation(25650)[: 50 * 512].reshape(50, 4, 128)
        assert row["orders"] == [
            hashlib.sha256(order[:, k].tobytes()).hexdigest() for k in range(4)
        ]
        assert len(set(commit["sha"].values())) == 2
        for name in NAMES:
            assert all(math.isfinite(v) for v in row[name].values())
            assert 0 <= row[name]["clip_rate"] <= 1 and row[name]["loss"] >= 0
    print(
        "Verified epoch",
        len(rows),
        "step",
        rows[-1]["step"],
        [(k, rows[-1][k]) for k in NAMES],
        flush=True,
    )
    if not (root / "complete.json").exists():
        return rows, {}
    assert len(rows) == 25
    done = read(root / "complete.json")
    assert done["spec"] == dict(**spec, trained=meta["commits"][-1]["sha"])
    scores = done["scores"]
    groups = {}
    start = None
    for key in NAMES:
        for period in [50, 10]:
            label = f"{key}-{period}"
            rec = read(root / (label + ".json"))
            assert rec["spec"] == done["spec"] and rec["summary"] == scores[label]
            assert rec["period"] == period and rec["stage"] == key
            if start is None:
                start = rec["starts"]
            assert len(start) == 4 and rec["starts"] == start
            if period == 50:
                first = rec["first_plans"]
            assert rec["first_plans"] == first
            parts = [read(root / f"{label}-{i}.json") for i in range(4)]
            assert all(
                (p["spec"], p["rank"], p["stage"], p["period"]) == (done["spec"], i, key, period)
                for i, p in enumerate(parts)
            )
            assert [p["start_sha"] for p in parts] == start and [
                p["first_plan_sha"] for p in parts
            ] == first
            entries = groups[label] = rec["rows"]
            assert entries == [v for p in parts for v in p["rows"]]
            validate_rows(entries)
            s = scores[label]
            assert s["n"] == 100 and s["successes"] == sum(r["success"] for r in entries)
            assert s["coverage"] == float(np.mean([r["coverage"] for r in entries]))
            assert s["outside"] == sum(r["outside"] for r in entries)
            assert s["decisions"] == sum((r["steps"] + period - 1) // period for r in entries)
    pairs = [
        ("Hybrid-50", "SmolVLA-50"),
        ("Hybrid-10", "SmolVLA-10"),
        ("SmolVLA-10", "SmolVLA-50"),
        ("Hybrid-10", "Hybrid-50"),
    ]
    assert done["contrasts"] == {
        a + "_minus_" + b: contrast(groups[a], groups[b]) for a, b in pairs
    }
    print("400 episodes and four paired contrasts verified", scores)
    return rows, scores


def plot(root, rows, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update(
        {
            "axes.spines.right": False,
            "axes.spines.top": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#9ba7b9",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.7), layout="constrained")
    fig.suptitle(
        f"PushT   /   Paired SFT     ·     Epoch {len(rows)} of 25     ·     {len(rows) * 50:,} updates per model",
        fontsize=15,
        weight="bold",
    )
    for ax, (key, title, mult) in zip(
        axes.flat,
        [
            ("loss", "Flow matching loss", 1),
            ("grad", "Mean gradient norm before clipping", 1),
            ("clip_rate", "Updates clipped (%)", 100),
            ("ms", "Time per update (ms, slowest rank)", 1),
        ],
        strict=True,
    ):
        for k, color in zip(NAMES, COLORS, strict=True):
            x = [r["epoch"] for r in rows]
            y = [r[k][key] * mult for r in rows]
            ax.plot(x, y, "o-", markersize=4, color=color, label=f"{k}   {y[-1]:.4g}")
        ax.set_xlim(0.75, max(3.25, len(rows) + 0.25))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
        ax.set_xlabel("Epoch")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        if key == "clip_rate":
            ax.set_ylim(-1, 101)
    fig.savefig(root / "curve.tmp.png", dpi=145)
    (root / "curve.tmp.png").replace(root / "curve.png")
    plt.close(fig)
    if scores:
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5), layout="constrained")
        fig.suptitle(
            "PushT   /   100 paired starts   ·   50 predicted actions", fontsize=15, weight="bold"
        )
        for ax, metric, title in zip(
            axes, ["rate", "coverage"], ["Success (%)", "Mean peak coverage (%)"], strict=True
        ):
            for j, (name, c) in enumerate(zip(NAMES, COLORS, strict=True)):
                v = [100 * scores[f"{name}-{p}"][metric] for p in [50, 10]]
                bars = ax.bar(np.arange(2) + 0.36 * (j - 0.5), v, width=0.33, color=c, label=name)
                ax.bar_label(bars, fmt="%.1f", padding=3)
            ax.set_title(title, loc="left")
            ax.set_xticks([0, 1], ["Execute 50", "Execute 10"])
            ax.set_ylim(0, 112)
            ax.legend(frameon=False, loc="upper center", ncol=2)
        fig.savefig(root / "comparison.tmp.png", dpi=145)
        (root / "comparison.tmp.png").replace(root / "comparison.png")
        plt.close(fig)


def summary(root, output, rows, scores):
    """Export only aggregate measurements. All source receipts stay local."""
    text = [
        "# Paired PushT results",
        "",
        f"Verified {len(rows)} of 25 epochs and {rows[-1]['step']:,} updates per model. "
        "Each update uses the same 512 examples, validity masks, noise and flow times in both arms.",
        "",
        "![Loss, gradients, clipping and update time](curve.png)",
        "",
        "## Simulator evaluation",
        "",
    ]
    if scores:
        text.extend(
            [
                "All four groups used the same 100 starting observations and 300-step limit. "
                "Each model reproduced its first plan at both intervals.",
                "",
                "![Success and mean peak coverage](comparison.png)",
                "",
                "| Model | Execute | Success | Mean peak coverage | Decisions per episode | Out-of-bounds actions |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k in [50, 10]:
            for name in NAMES:
                r = scores[f"{name}-{k}"]
                text.append(
                    f"| {name} | {k} | {r['successes']}/100 | {100 * r['coverage']:.2f}% | {r['decisions'] / 100:.2f} | {r['outside']} |"
                )
        text.extend(
            [
                "",
                "| Contrast | A only | B only | Success Δ (pp) | Exact p | Coverage Δ (pp) | Paired 95% interval (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for key, value in read(root / "complete.json")["contrasts"].items():
            lo, hi = value["coverage_paired_95_pp"]
            label = key.replace("_minus_", " vs ")
            text.append(
                f"| {label} | {value['only_a']} | {value['only_b']} | {value['success_pp']:+.0f} | {value['mcnemar_two_sided']:.4g} | {value['peak_coverage_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"
            )
    else:
        text.append(
            "The four paired simulator groups are pending verification. Training loss alone cannot establish which policy controls the object better."
        )
    text.extend(
        [
            "",
            "## Training",
            "",
            "Loss and clipping are averaged over all updates in each epoch. Update times show the slowest rank's mean GPU time. The last column includes both models, synchronization, the joint checkpoint and its verification.",
            "",
            "| Epoch | Updates per model | SmolVLA loss | Hybrid loss | SmolVLA clipped | Hybrid clipped | SmolVLA ms | Hybrid ms | Epoch s |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    commits = read(root / "learning.json")["commits"]
    for row in rows:
        a, b = row["SmolVLA"], row["Hybrid"]
        duration = commits[row["epoch"] - 1]["seconds_with_io"]
        text.append(
            f"| {row['epoch']} | {row['step']} | {a['loss']:.5f} | {b['loss']:.5f} | {100 * a['clip_rate']:.1f}% | {100 * b['clip_rate']:.1f}% | {a['ms']:.1f} | {b['ms']:.1f} | {duration:.1f} |"
        )
    (output / "PROGRESS.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    rows, scores = verify(args.receipts)
    dest = args.summary or args.receipts
    dest.mkdir(exist_ok=True, parents=True)
    plot(dest, rows, scores)
    if args.summary:
        summary(args.receipts, dest, rows, scores)
