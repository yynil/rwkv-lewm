"""Plot validated aggregates, keeping exploratory returns separate from clean evaluation."""

import numpy as np
from pathlib import Path
import argparse
from verify_rl import JOBS, SEEDS, NAMES, verify, deltas

COLORS = {"PPO": "#175c9e", "FPO": "#b84b16", "SFT": "#46586a"}


def trailing(values, window=8):
    return [np.mean(values[max(0, i + 1 - window) : i + 1]) for i in range(len(values))]


def figure(curves, evals, output, *, jobs=JOBS, binary=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from matplotlib.lines import Line2D

    palette = dict(COLORS, D="#006f67", Drep="#9d5081")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.8), dpi=144)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.79, bottom=0.115, hspace=0.53, wspace=0.28)
    fig.text(
        0.05,
        0.93,
        "PushT    /    Success-only FPO + GAE"
        if binary
        else "PushT    /    Hybrid expert after 40k SFT",
        size=21,
        weight="bold",
        color="#122839",
    )
    fig.text(
        0.05,
        0.878,
        "Training uses exploration and fresh scenes. Evaluation reuses the same 100 starts without added jitter.",
        size=11,
        color="#455f72",
    )
    legend = []
    end = max(1, max(map(len, curves.values())))
    for method, seed in jobs:
        name = f"{method}-{seed}"
        shade = palette[method]
        style = "-" if seed == 1000 else "--"
        line = dict(color=shade, ls=style, lw=1.85)
        legend.append(Line2D([], [], **line, label=name))
        rows = curves[name]
        x = [r["step"] for r in rows]
        for axis, values in zip(
            axes[0],
            (
                [r["train"]["rate"] for r in rows],
                [r["train"]["coverage"] for r in rows],
                [r["critic"]["brier"] if binary else r["epochs"][-1]["clip"] for r in rows],
            ),
            strict=True,
        ):
            axis.plot(x, trailing(values), marker="o" if end <= 5 else None, ms=4, **line)
        checkpoints = sorted(
            j for m, s, tag, j in evals if m == method and s == seed and tag == "eval"
        )
        for axis, metric in zip(axes[1, :2], ("rate", "coverage"), strict=True):
            base = evals["SFT", seed, "eval", 0]["summary"][metric]
            values = [base] + [
                evals[method, seed, "eval", j]["summary"][metric] for j in checkpoints
            ]
            axis.plot([0] + checkpoints, values, **line)
            axis.scatter([0], [base], color=COLORS["SFT"], zorder=10, s=24)
            axis.scatter(checkpoints, values[1:], color=shade, s=23)
        axes[1, 2].plot(
            x,
            trailing([r["epochs"][-1]["policy_loss"] for r in rows]),
            marker="o" if end <= 5 else None,
            ms=4,
            **line,
        )
    fig.legend(
        handles=legend,
        ncol=4,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.968),
        frameon=False,
        fontsize=10,
    )
    for i, (ax, title) in enumerate(
        zip(
            axes.flat,
            (
                "Train  ·  Success",
                "Train  ·  Mean peak coverage",
                "Train  ·  Critic Brier score" if binary else "Train  ·  Ratio outside clip range",
                "Evaluation  ·  Success",
                "Evaluation  ·  Mean peak coverage",
                "Train  ·  Policy surrogate loss",
            ),
            strict=True,
        )
    ):
        ax.set_title(title, loc="left", fontsize=12, pad=12, color="#143449", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", color="#dce6ea", lw=0.9)
        ax.tick_params(colors="#41596c", labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#dce6ea")
        if i != 5 and not (i == 2 and binary):
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i in (3, 4):
            ax.set_xlim(-3, 99)
            ax.set_xticks([0, 24, 48, 72, 96], ["SFT", "24", "48", "72", "96"])
            ax.set_ylim(0, 1.02)
            if not any(k[:2] in jobs and k[2] == "eval" for k in evals):
                ax.text(
                    0.51,
                    0.52,
                    "First RL evaluation at round 24",
                    transform=ax.transAxes,
                    ha="center",
                    color="#586b7a",
                    fontsize=9,
                )
        else:
            from matplotlib.ticker import MaxNLocator

            ax.set_xlim(0.7, max(4, end + 0.3))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            if i == 2 and binary:
                ax.set_ylim(bottom=0)
            elif i < 3:
                ax.set_ylim(0, 1.02)
            ax.set_xlabel("Collection round", size=9, color="#405567")
    fig.text(
        0.05,
        0.037,
        "Training uses eight-round trailing means. Drep changes only exploration jitter. Critic scores use pre-update values and observed outcomes."
        if binary
        else "Training panels show trailing means over up to 8 rounds. Clip fraction and loss use the second pass. The two policy losses have different scales.",
        color="#455f72",
        fontsize=10,
    )
    fig.savefig(output)
    plt.close(fig)


def report(source, root, output):
    curves, evals, restored, done = verify(source, root)
    output.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Hybrid on PushT · Reinforcement learning",
        "",
        "[Protocol and code](README.md) · [Supervised baseline](../STUDY40_PROGRESS.md)",
        "",
        "![Training and closed-loop metrics](rl.png)",
        "",
    ]
    n = (len(evals) - 4) * 100
    if done:
        lines.append(
            "All four runs, 12,288 training episodes and 2,000 evaluation episodes passed the paired checks."
        )
    elif n:
        lines.append(
            f"Training or evaluation is in progress. {n:,} clean evaluation episodes have been verified."
        )
    else:
        lines.append(
            "No completed RL evaluation yet. The first clean comparison is scheduled after round 24."
        )
    lines += [
        "",
        "## Training with exploration",
        "",
        "Each round collects 32 episodes and updates the policy twice. Actual simulator actions depend on early success. Training success and coverage below use the most recent eight rounds or all available rounds if fewer. The loss and clipping fraction use the second optimizer pass.",
        "",
        "| Run | Rounds | Episodes | Actions | Success | Peak coverage | Policy loss | Ratio clipped | Reload verified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name in NAMES:
        rows = curves[name]
        if rows:
            w = rows[-8:]
            rate, coverage = [np.mean([r["train"][k] for r in w]) for k in ("rate", "coverage")]
            loss, clip = [np.mean([r["epochs"][-1][k] for r in w]) for k in ("policy_loss", "clip")]
            values = f"{rate:.1%} | {coverage:.2%} | {loss:.5f} | {clip:.1%}"
        else:
            values = "– | – | – | –"
        steps = sum(r["train"]["steps"] for r in rows)
        check = "yes" if restored[name] else "pending"
        lines.append(
            f"| {name} | {len(rows)} | {32 * len(rows):,} | {steps:,} | {values} | {check} |"
        )
    lines += [
        "",
        "The clipped fraction counts decisions whose ratio lies outside [0.8, 1.2]. PPO uses a conditional Gaussian ratio. FPO uses a flow matching proxy. Their loss values have different meanings.",
        "",
    ]
    for seed in SEEDS:
        j = min(len(curves[f"{m}-{seed}"]) for m in ("PPO", "FPO"))
        if j:
            lines.append(
                f"- Seed {seed} matched on the first executed trajectories and on starts and exploration draws through round {j}."
            )
    for tag, desc in (
        ("eval", "Original starts · 1000–1099"),
        ("new", "Reserved starts · 73000–73099"),
    ):
        lines += [
            "",
            "## " + desc,
            "",
            "| Round | Policy | Success | Mean peak coverage | Gain in success | Gain in peak coverage |",
            "| ---: | --- | ---: | ---: | ---: | ---: |",
        ]
        milestones = sorted(set(j for _, _, kind, j in evals if kind == tag))
        for j in milestones:
            jobs = JOBS if j else [("SFT", s) for s in SEEDS]
            for method, seed in jobs:
                key = method, seed, tag, j
                if key not in evals:
                    continue
                a = evals[key]["summary"]
                b = evals["SFT", seed, tag, 0]["summary"]
                diff = (
                    f"{100 * (a['rate'] - b['rate']):+.1f} pp | {100 * (a['coverage'] - b['coverage']):+.2f} pp"
                    if j
                    else "– | –"
                )
                lines.append(
                    f"| {j} | {method}-{seed} | {a['successes']}/100 | {a['coverage']:.2%} | {diff} |"
                )
        stats = [(j, *res) for j in milestones if j for res in deltas(evals, tag, j)]
        if stats:
            lines += [
                "",
                "| Round | Paired comparison | Success change, pp [95%] | Peak coverage change, pp [95%] |",
                "| ---: | --- | ---: | ---: |",
            ]
            for j, a, b, d, lo, hi in stats:
                data = " | ".join(
                    f"{x:+.2f} [{lower:+.2f}, {h:+.2f}]"
                    for x, lower, h in zip(d, lo, hi, strict=True)
                )
                lines.append(f"| {j} | {a} minus {b} | {data} |")
    lines += [
        "",
        "Round 0 is the corresponding 40,000-step SFT policy. Each clean evaluation predicts 50 actions and executes up to eight per decision, with ten flow steps and no extra exploration noise. A success requires peak coverage above 95%. The reserved starts were previously evaluated during SFT and are excluded from RL training.",
        "",
        "Intervals resample the 100 matched starts 20,000 times with both fitted seeds kept together. They describe variation over starts for these fits. The two seeds provide limited evidence about retraining variance. The primary comparison uses the final reserved evaluation.",
    ]
    figure(curves, evals, output / "rl.png")
    (output / "RL_PROGRESS.md").write_text("\n".join(lines) + "\n")
    print(
        {k: len(v) for k, v in curves.items()},
        n,
        "evaluation episodes",
        sum(restored.values()),
        "verified reloads",
        "complete" if done else "in progress",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report(args.source, args.root, args.output)
