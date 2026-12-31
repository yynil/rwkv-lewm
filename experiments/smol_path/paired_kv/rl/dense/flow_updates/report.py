"""Verify matched PushT flow updates and publish aggregate, matched estimates."""

import sys
from pathlib import Path

import numpy as np
from checks import agree, verify_report
from design import NAMES, TESTS, read, sha
from flow_protocol import STAGES, check_previous, verify_stage

LABEL = {
    "sft": "40k SFT",
    "g95": "FPO λ .95",
    "B": "B • Success",
    "C": "C • Positive",
    "D": "D • Per-draw",
}
COLORS = ["#68778b", "#244f86", "#008375", "#aa5523", "#8549a5"]
FAMILIES = ("D", "Drep")
RESAMPLES = np.random.default_rng(20261231).integers(0, 100, (20000, 100))


def load(fresh, code):
    root = fresh / "rl6"
    progress = {"updates": 0, "episodes": 0, "complete": False}
    train, stats = {}, {}
    if not (root / "predecessor.json").exists():
        assert not any((root / s).exists() for s in STAGES)
        return progress, train, stats
    check_previous(fresh)
    prior = sha(fresh / "rl4/complete.json")
    assert read(root / "predecessor.json") == {
        "previous": prior,
        "control": sha(fresh / "rl3/complete.json"),
        "all_stages": True,
        "code": code,
        "control_metrics": sha(root / "control.json"),
    }
    controls = read(root / "control.json")
    for name in NAMES:
        base = read(fresh / "rl3" / name / "curve.json")
        assert len(base) == 96
        train["g95", name] = []
        for r, s in zip(base, controls[name], strict=True):
            assert r["step"] == s["step"] and r["train"]["successes"] == s["motion"]["successes"]
            train["g95", name].append({**r, **s})
    previous = True
    for stage in STAGES:
        marker = root / (stage + ".json")
        done = marker.is_file()
        if (root / stage).is_dir():
            assert previous
        if done:
            assert previous and read(marker) == {
                "code": code,
                "stage": stage,
                "strict_pairs": True,
                "prior": prior,
                "train_episodes": 12288,
                "episodes": 2000,
            }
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
                    elif cell == "g95":
                        r = base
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
        assert previous and read(root / "complete.json") == {
            "strict_pairs": True,
            "code": code,
            "stages": list(STAGES),
            "train_episodes": 36864,
            "archives": 1152,
            "evaluations": 6000,
            "reference": prior,
            "iterations": 96,
        }
        assert progress["updates"] == 1152 and progress["episodes"] == 6000 and len(stats) == 50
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


def estimates(arms):
    # The two paired seeds share each sampled simulator start.
    contrasts = [
        ("B vs SFT", {"B": 1, "sft": -1}),
        ("C vs SFT", {"C": 1, "sft": -1}),
        ("C vs B", {"C": 1, "B": -1}),
        ("D vs SFT", {"D": 1, "sft": -1}),
        ("D vs original FPO", {"D": 1, "g95": -1}),
        ("D vs C", {"D": 1, "C": -1}),
    ]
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
        "PushT   /   Success replay and flow policy updates",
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
    fig.savefig(out / "flows.png")
    plt.close(fig)


def render(fresh, out, code):
    progress, train, history = load(fresh, code)
    out.mkdir(exist_ok=True, parents=True)
    lines = [
        "# PushT · Success replay, positive credit and per-draw ratios",
        "",
        "[Design and acceptance](README.md) · [Previous experiments](../ablation/PROGRESS.md) · [Attribution audit](../credit_audit/README.md)",
        "",
        f"Verified {progress['updates']}/1152 new training batches and {progress['episodes']}/6000 clean evaluation episodes.",
        "",
    ]
    if not train:
        lines += [
            "Awaiting predecessor verification and resource release. B runs first, C second and D last.",
            "",
        ]
    else:
        if progress["complete"]:
            lines += ["All stages verified.", ""]
        if progress["episodes"]:
            chart(out, history)
            lines += ["![Matched fixed-start evaluations](flows.png)", ""]
        lines += [
            "## Training with exploration",
            "",
            "Current fits use their latest eight completed updates. The archived original is shown at each matching round. D and Drep in the fit column identify noise streams. B/C use no critic. CFM loss, gradient clipping and out-of-band ratios use pass two. Selected counts cover the same eight updates. Flags audit dense rewards, including counterfactual diagnostics for B/C. Only true terminal success selects B/C data.",
            "",
        ]
        rows = []
        for stage in STAGES:
            for name in NAMES:
                a = train.get((stage, name))
                if not a:
                    continue
                rows.extend(
                    [
                        [name, LABEL[stage], *training(a)],
                        [name, "Original", *training(train["g95", name][: len(a)])],
                    ]
                )
        table(
            lines,
            [
                "Fit",
                "Cell",
                "Round",
                "Success",
                "After 90%",
                "Stall 24",
                "Collect s",
                "Update s",
                "CFM",
                "Online / replay selected",
                "Grad > 1",
                "Ratio outside",
                "Flags",
            ],
            rows,
        )
        lines += [
            "## Closed loop without extra action jitter",
            "",
            "Each estimate uses the two matched training seeds on 100 common starts. Drep is separate. Stalls require a stationary T at ≥90% throughout 24 actions. The denominator requires arrival by step 276. Slip counts episodes dropping below 90% after reaching it. Retained, lost and new wins use the corresponding SFT parent.",
            "",
            "Contrasts give percentage-point changes with 95% intervals over 20,000 paired resamples of starts. Conditional comparisons restrict all involved policies to common eligible starts. Primary comparisons use round 96 on the reused reserved panel. These starts have appeared in earlier experiments. The D arm isolates per-draw clipping against original FPO within each noise stream.",
            "",
        ]
        for tag, j in TESTS:
            keys = [
                (fam, cell) for fam in FAMILIES for cell in STAGES if (fam, tag, j, cell) in history
            ]
            if not keys:
                continue
            lines.extend([f"### {'Reserved' if tag == 'new' else 'Fixed'} starts · round {j}", ""])
            outcomes, comparison, seed_wins = [], [], []
            for fam in FAMILIES:
                arms = {c: history[fam, tag, j, c] for c in LABEL if (fam, tag, j, c) in history}
                if not any(k in arms for k in STAGES):
                    continue
                outcomes.extend(
                    [[fam, LABEL[c], *describe(y, arms["sft"])] for c, y in arms.items()]
                )
                comparison.extend([[fam, *row] for row in estimates(arms)])
                for arm, pair in arms.items():
                    win = values(pair, "success").sum(1)
                    seed_wins.append([fam, LABEL[arm], int(win[0]), int(win[1])])
            table(
                lines,
                ["Stream", "Arm", "Wins / 100 · seed 1000", "Wins / 100 · seed 2000"],
                seed_wins,
            )
            table(
                lines,
                [
                    "Family",
                    "Cell",
                    "Success",
                    "Peak",
                    "After 90%",
                    "Stall 24",
                    "Slip",
                    "Kept",
                    "Lost",
                    "New",
                ],
                outcomes,
            )
            table(
                lines,
                [
                    "Family",
                    "Contrast",
                    "Success",
                    "Conversion",
                    "Common n",
                    "Stall 24",
                    "Eligible n",
                ],
                comparison,
            )
    (out / "PROGRESS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
