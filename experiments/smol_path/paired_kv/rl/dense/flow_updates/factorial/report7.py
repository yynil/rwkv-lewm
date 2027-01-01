"""Verify matched PushT flow updates and publish aggregate, matched estimates."""

import sys
from pathlib import Path

import numpy as np
from checks import agree, verify_report
from design import NAMES, TESTS, read
from factor_protocol import STAGES, ALL, check_previous, verify_stage, full_receipt, stage_receipt
from vision_spec import FIXED, RESERVED, SEEDS, verify as check_vision

LABEL = {
    "sft": "40k SFT",
    "full50": "Full 50",
    "frozen50": "Frozen 50",
    "full8": "Full 8",
    "frozen8": "Frozen 8",
}
COLORS = ["#68778b", "#244f86", "#008375", "#aa5523", "#8549a5"]
FAMILIES = ("D", "Drep")
RESAMPLES = np.random.default_rng(20261231).integers(0, 100, (20000, 100))


def load(fresh, code, receipt):
    root = fresh / "rl7"
    progress = dict(updates=0, episodes=0, complete=False, vision=0, tests=0)
    train, stats = {}, {}
    if not (root / "predecessor.json").exists():
        assert not any((root / s).exists() for s in ALL)
        return progress, train, stats
    parent = check_previous(fresh)
    assert read(root / "predecessor.json") == dict(code=code, parent=parent, audit=True)
    previous = True
    for stage in ALL:
        if not previous:
            assert not (root / stage).exists() and not (root / (stage + ".json")).exists()
        done = (root / (stage + ".json")).is_file()
        if done:
            assert read(root / (stage + ".json")) == stage_receipt(code, stage, parent)
        if stage == "vision":
            result = check_vision(fresh, code, receipt, final=done)
            progress.update(vision=result["steps"], tests=result["episodes"])
            previous = done
            continue
        result = verify_stage(fresh, stage, code, final=done)
        for k in ("updates", "episodes"):
            progress[k] += result[k]
        previous = done
        for name in NAMES:
            f = root / stage / name / "curve.json"
            if f.is_file():
                train[stage, name] = read(f)
    for tag, j in TESTS:
        for family in FAMILIES:
            for cell in LABEL:
                fits = []
                for seed in (1000, 2000):
                    name = f"{family}-{seed}"
                    base = read(fresh / "rl4" / "g95" / name / f"{tag}-{j:05d}.json")
                    verify_report(base, j, tag, False)
                    agree(base, read(fresh / "rl3" / name / f"{tag}-{j:05d}.json"), True, True)
                    if cell == "sft":
                        r = read(fresh / "rl4" / "g95" / f"SFT-{seed}" / f"{tag}-40000.json")
                        verify_report(r, 40000, tag, False)
                        assert r["sha"] == read(fresh / "rl3" / name / "spec.json")["parent_sha"]
                    else:
                        f = root / cell / name / f"{tag}-{j:05d}.json"
                        if not f.exists():
                            continue
                        r = read(f)
                    agree(r, base)
                    fits.append(r["rows"])
                if len(fits) == 2:
                    assert [z["seed"] for z in fits[0]] == [z["seed"] for z in fits[1]]
                    stats[family, tag, j, cell] = fits

    if (root / "complete.json").exists():
        assert previous and read(root / "complete.json") == full_receipt(code, parent)
        assert (
            progress["updates"],
            progress["episodes"],
            progress["vision"],
            progress["tests"],
        ) == (1536, 8000, 80000, 2000)
        progress["complete"] = True
    return progress, train, stats


def values(rows, k):
    return np.array([[r[k] for r in fit] for fit in rows], dtype=float)


def fraction(n, d):
    return f"{int(n)}/{int(d)} ({n / d:.1%})" if d else "—"


def effect(delta, mask=None):
    if mask is None:
        mask = np.ones_like(delta)
    if mask.sum() == 0:
        return "—"
    x = (delta * mask).sum(0)
    n = mask.sum(0)
    sums = n[RESAMPLES].sum(1)
    valid = sums > 0
    lo, hi = np.quantile(100 * x[RESAMPLES].sum(1)[valid] / sums[valid], [0.025, 0.975])
    return f"{100 * x.sum() / n.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]"


def estimates(arms, vision=False):
    contrasts = (
        [("E − A", {"E": 1, "A": -1})]
        if vision
        else [
            ("Freeze at 50", {"frozen50": 1, "full50": -1}),
            ("Prefix only", {"full8": 1, "full50": -1}),
            ("Both vs control", {"frozen8": 1, "full50": -1}),
            ("Freeze at 8", {"frozen8": 1, "full8": -1}),
            ("Prefix if frozen", {"frozen8": 1, "frozen50": -1}),
            ("Interaction", {"frozen8": 1, "full8": -1, "frozen50": -1, "full50": 1}),
            *((LABEL[k] + " vs SFT", {k: 1, "sft": -1}) for k in STAGES),
        ]
    )
    for label, weights in contrasts:
        if not set(weights) <= arms.keys():
            continue

        def mask(key, w=weights):
            return np.prod([values(arms[k], key) for k in w], axis=0)

        def delta(key, w=weights):
            return sum(v * values(arms[k], key) for k, v in w.items())

        near, eligible = mask("reach90"), mask("opportunity")
        yield [
            label,
            effect(delta("success")),
            effect(delta("success"), near),
            int(near.sum()),
            effect(delta("stall24"), eligible),
            int(eligible.sum()),
        ]


def training(rows):
    recent = rows[-8:]

    def total(key):
        return sum(r["motion"][key] for r in recent)

    second = [r["epochs"][-1] for r in recent]
    grad = np.mean([r["grad"] > 1 for r in second])
    ratio = "—" if "clip" not in second[0] else f"{np.mean([r['clip'] for r in second]):.2%}"
    cfm = "—" if "loss" not in second[0] else f"{np.mean([r['loss'] for r in second]):.4f}"
    positives = (
        "—"
        if "positive" not in recent[0]
        else f"{sum(r['positive'] for r in recent)}/{sum(r['historical'] for r in recent)}"
    )
    return [
        len(rows),
        fraction(total("successes"), total("n")),
        fraction(total("successes"), total("reach90")),
        fraction(total("stall24"), total("opportunity")),
        f"{np.mean([r['collect_s'] for r in recent]):.1f}",
        f"{np.mean([r['update_s'] for r in recent]):.1f}",
        cfm,
        positives,
        f"{grad:.1%}",
        ratio,
        sum(
            r["safety"]["bad_pose"] + r["safety"]["false_win"] + r["safety"]["paid_retreat90"]
            for r in rows
        ),
    ]


def describe(pair, baseline):
    win = values(pair, "success")
    old = values(baseline, "success")
    return [
        fraction(win.sum(), win.size),
        f"{values(pair, 'coverage').mean():.2%}",
        fraction(win.sum(), values(pair, "reach90").sum()),
        fraction(values(pair, "stall24").sum(), values(pair, "opportunity").sum()),
        int(values(pair, "slip").sum()),
        int((win * old).sum()),
        int(((1 - win) * old).sum()),
        int((win * (1 - old)).sum()),
    ]


def table(out, head, body):
    body = list(body)
    if not body:
        return

    def emit(items):
        out.append("| " + " | ".join(map(str, items)) + " |")

    emit(head)
    emit(["---"] * len(head))
    for row in body:
        assert len(row) == len(head)
        emit(row)
    out.append("")


def chart(out, groups):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=145)
    fig.subplots_adjust(left=0.074, right=0.966, bottom=0.135, top=0.79, wspace=0.28, hspace=0.3)
    fig.text(
        0.035,
        0.932,
        "PushT   /   Expert updates and replay horizon",
        fontsize=20,
        color="#193447",
        weight="bold",
    )
    fig.text(
        0.036,
        0.875,
        "Fixed starts   ·   100 scenes × two training seeds   ·   only complete seed pairs   ·   no added action jitter",
        fontsize=12,
        color="#456376",
    )
    lines = {}
    for row, family in enumerate(("D", "Drep")):
        for col, (title, top, denom) in enumerate(
            (
                ("Closed-loop success", "success", None),
                ("Conversion after 90%", "success", "reach90"),
                ("Stationary for 24 actions", "stall24", "opportunity"),
            )
        ):
            ax = axes[row, col]
            for mode, color in zip(LABEL, COLORS, strict=True):
                x = []
                y = []
                for j in (24, 48, 72, 96):
                    sets = groups.get((family, "eval", j, mode))
                    if not sets:
                        continue
                    data = [item for z in sets for item in z]
                    denominator = sum(r[denom] for r in data) if denom else len(data)
                    if denominator:
                        x.append(j)
                        y.append(sum(r[top] for r in data) / denominator)
                if x:
                    (lines[mode],) = ax.plot(x, y, marker="o", color=color, lw=2, label=LABEL[mode])
            if row == 0:
                ax.set_title(title, fontsize=13, color="#193447", weight="bold")
            if col == 0:
                ax.set_ylabel(family, weight="bold", fontsize=12)
            if row == 1:
                ax.set_xlabel("Update")
            if not ax.lines:
                ax.text(
                    0.5,
                    0.5,
                    "Waiting for both seeds",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#516878",
                )
            ax.set_xlim(20, 100)
            ax.set_xticks([24, 48, 72, 96])
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", color="#dbe3e8")
            ax.spines[["right", "top"]].set_visible(False)
    fig.legend(handles=list(lines.values()), loc="lower center", ncol=5, frameon=False)
    fig.savefig(out / "factorial.png")
    plt.close(fig)


def report(lines, title, arms, ref, vision=False):
    if len(arms) < 2:
        return
    lines.extend(["### " + title, ""])
    table(
        lines,
        [
            "Fit",
            "Success",
            "Peak",
            "Wins / reached 90%",
            "24-step stalls",
            "Slips",
            "Kept",
            "Lost",
            "Gained",
        ],
        [[LABEL.get(k, k), *describe(v, arms[ref])] for k, v in arms.items()],
    )
    table(
        lines,
        [
            "Contrast",
            "Δ success (pp)",
            "Δ wins if all reached 90% (pp)",
            "Common n",
            "Δ stalls (pp)",
            "Eligible n",
        ],
        estimates(arms, vision),
    )


def vision_summary(fresh, out, lines):
    root = fresh / "rl7/vision"
    progress = []
    for s in SEEDS:
        f = root / f"E-{s}" / "curve.json"
        if not f.exists():
            continue
        rows = read(f)
        if not rows:
            continue
        a = read(fresh / "readouts1" / f"A-{s}" / "curve.json")[: len(rows)]
        r = rows[-1]
        progress.append(
            [
                s,
                r["step"],
                f"{a[-1]['loss']:.4f}",
                f"{r['loss']:.4f}",
                f"{r['vision_grad']:.3f}",
                f"{r['clip']:.1%}",
                f"{r['seconds'] / r['count']:.3f}",
                round(r["peak_MiB"]),
            ]
        )
    lines.extend(
        [
            "## Visual fine-tuning during SFT",
            "",
            "E and A share the same update and sample stream. Loss and tower gradient refer to the latest logged window. Memory covers the training device.",
            "",
        ]
    )
    table(
        lines,
        ["Seed", "Step", "A loss", "E loss", "Tower gradient", "Clip", "s / step", "MiB"],
        progress,
    )
    data = {}
    for tag, points in (("eval", FIXED), ("new", RESERVED)):
        for j in points:
            panels = {}
            for arm, d in (("A", fresh / "readouts1"), ("E", root)):
                paths = [d / f"{arm}-{s}" / f"{tag}-{j:05d}.json" for s in SEEDS]
                if all(p.exists() for p in paths):
                    panels[arm] = [read(p)["rows"] for p in paths]
            if len(panels) == 2:
                data[tag, j] = panels
                report(
                    lines,
                    ("Fixed" if tag == "eval" else "Reserved") + f" · {j:,} steps",
                    panels,
                    "A",
                    True,
                )
    if not data:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=135, layout="constrained")
    for ax, (label, key, den) in zip(
        axes,
        [
            ("Closed-loop success", "success", None),
            ("Peak coverage", "coverage", None),
            ("Conversion after 90%", "success", "reach90"),
        ],
        strict=True,
    ):
        for arm, color in (("A", "#244f86"), ("E", "#008375")):
            x, y = [], []
            for (tag, j), pair in data.items():
                if tag != "eval":
                    continue
                v = pair[arm]
                n = values(v, den).sum() if den else 200
                if n:
                    x.append(j / 1000)
                    y.append(values(v, key).sum() / n)
            ax.plot(x, y, "o-", color=color, label="A · frozen" if arm == "A" else "E · tuned")
        ax.set_title(label)
        ax.set(ylim=(0, 1), xlim=(3, 42), xlabel="SFT updates (thousands)")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle("PushT   /   Vision tower   ·   100 fixed starts × two seeds", fontsize=16)
    fig.savefig(out / "vision.png")
    plt.close(fig)
    lines.extend(["![Paired SFT success and coverage](vision.png)", ""])


def render(fresh, out, code, receipt):
    p, train, history = load(fresh, code, receipt)
    out.mkdir(exist_ok=True, parents=True)
    lines = [
        "# PushT · Expert freezing, executed prefixes and visual fine-tuning",
        "",
        "[Protocol](README.md) · [Previous replay results](../PROGRESS.md)",
        "",
        f"Verified {p['updates']}/1536 replay batches and {p['episodes']}/8000 clean RL evaluations.",
        f"Vision E has {p['vision']}/80000 SFT updates and {p['tests']}/2000 clean evaluations.",
        "",
    ]
    if not train:
        lines.extend(
            [
                "Waiting for all four readout arms, both seeds, reserved panels, the independent audit and GPU release.",
                "",
            ]
        )
    if p["complete"]:
        lines.extend(["All stages verified.", ""])
    if any(k[-1] in STAGES for k in history):
        chart(out, history)
        lines.extend(["![Paired closed-loop curves](factorial.png)", ""])
    if train:
        lines.extend(
            [
                "## Exploration and success replay",
                "",
                "Latest eight rounds per fit. Loss and clipping use pass two. D and Drep identify distinct exploration streams. Flags count invalid poses, false wins and hypothetical paid retreats. Reward shaping is diagnostic only.",
                "",
            ]
        )
        table(
            lines,
            [
                "Fit",
                "Cell",
                "Round",
                "Wins",
                "Wins / ≥90%",
                "Stalls",
                "Collect s",
                "Update s",
                "CFM",
                "Online / old wins",
                "Grad >1",
                "Ratio clip",
                "Flags",
            ],
            [
                [name, LABEL[k], *training(train[k, name])]
                for k in STAGES
                for name in NAMES
                if train.get((k, name))
            ],
        )
        lines.extend(
            [
                "## Closed-loop evaluation",
                "",
                "Each panel requires both policy seeds. Kept, lost and gained refer to SFT or A. Differences show 95% intervals from 20,000 paired resamples of the 100 starts. Conversion contrasts restrict every included policy to common near-goal cases. Eligibility for stalls requires 24 remaining actions. Conditional contrasts are descriptive. The two trained seeds are fixed.",
                "",
            ]
        )
        for tag, j in TESTS:
            for family in FAMILIES:
                arms = {
                    k: history[family, tag, j, k] for k in LABEL if (family, tag, j, k) in history
                }
                report(
                    lines,
                    ("Reserved" if tag == "new" else "Fixed") + f" · {family} · round {j}",
                    arms,
                    "sft",
                )
    if p["vision"]:
        vision_summary(fresh, out, lines)
    (out / "PROGRESS.md").write_text(chr(10).join(lines).rstrip() + chr(10))


if __name__ == "__main__":
    render(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        read(Path(__file__).with_name("acceptance.json"))["vision"],
    )
