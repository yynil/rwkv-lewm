"""Summarize the success-only arm after checking reference and new rollout receipts."""

import argparse
from pathlib import Path

import numpy as np

from rl_policy import D_JOBS, ITERS
from rl_report import figure
from verify_rl import SEEDS, verify, deltas


def paired_outcomes(trial, sft):
    matches = list(zip(trial["rows"], sft["rows"], strict=True))
    assert all(a["seed"] == b["seed"] for a, b in matches)
    reached = sum(a["coverage"] >= 0.90 for a, _ in matches)
    kept = sum(a["success"] and b["success"] for a, b in matches)
    lost = sft["summary"]["successes"] - kept
    gained = trial["summary"]["successes"] - kept
    return reached, kept, lost, gained


def quality(rows):
    hist = np.sum([row["critic"]["bins"] for row in rows], 0)
    total = hist[:, 0].sum()
    ece = np.abs(hist[:, 1] - hist[:, 2]).sum() / total
    brier = sum(row["critic"]["brier"] * row["active"] for row in rows) / total
    return brier, ece


def report(source, reference, root, output):
    curves, evals, restored, done = verify(source, root, reference=reference)
    output.mkdir(exist_ok=True, parents=True)
    entries = {k: v for k, v in evals.items() if k[:2] in D_JOBS}
    n = len(entries) * 100
    status = (
        "All four fits passed the paired checks."
        if done
        else "Training or evaluation is in progress."
    )
    lines = [
        "# PushT · Arm D with terminal success reward",
        "",
        "[Design](GROUP_D.md) · [Previous PPO and FPO study](RL_PROGRESS.md)",
        "",
        f"{status} Verified {n:,} of 2,000 clean evaluation episodes.",
        "",
        "![Learning curves and matched evaluations](d.png)",
        "",
        "## Training with exploration",
        "",
        "D uses the original training draws. Drep changes only the action jitter. Both start at 40k SFT. The last eight available rounds supply the averages. Each round covers 32 episodes and two optimizer passes.",
        "",
        "| Fit | Rounds | Episodes | Actions | Success = return | Peak coverage | Policy loss | Value MSE | Brier | ECE | Reload verified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, rows in curves.items():
        w = rows[-8:]
        counts = f"{len(rows)} | {32 * len(rows):,} | {sum(r['train']['steps'] for r in rows):,}"
        metrics = "– | – | – | – | – | –"
        if w:
            rate, peak = [np.mean([r["train"][k] for r in w]) for k in ("rate", "coverage")]
            loss, value = [
                np.mean([r["epochs"][-1][k] for r in w]) for k in ("policy_loss", "value_mse")
            ]
            brier, ece = quality(w)
            metrics = (
                f"{rate:.1%} | {peak:.2%} | {loss:.5f} | {value:.4f} | {brier:.4f} | {ece:.2%}"
            )
        check = "yes" if restored[name] else "pending"
        lines.append(f"| {name} | {counts} | {metrics} | {check} |")
    lines.extend(
        [
            "",
            "Value MSE measures fit to the GAE target on the second pass. Brier score and ten-bin expected calibration error (ECE) use predictions before each update, clipped to [0,1] for scoring against episode success. These are decision-weighted training diagnostics. Longer episodes contribute more decisions.",
        ]
    )
    for tag, title in (
        ("eval", "Fixed starts · 1000–1099"),
        ("new", "Reserved starts · 73000–73099"),
    ):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "Execution uses eight of 50 proposed actions without extra jitter. Success requires coverage strictly above 95%. Conversion counts successes among episodes reaching at least 90%. Kept, lost and gained compare the same starts with the matching SFT seed.",
                "",
                "| Round | Fit | Success | Mean peak | Success vs SFT | Peak vs SFT | Conversion | Kept | Lost | Gained |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for seed in SEEDS:
            b = evals["SFT", seed, tag, 0]
            nb = b["summary"]["successes"]
            reached, *_ = paired_outcomes(b, b)
            lines.append(
                f"| 0 | SFT-{seed} | {nb}/100 | {b['summary']['coverage']:.2%} | – | – | {nb}/{reached} | – | – | – |"
            )
        milestones = sorted({j for _, _, kind, j in entries if kind == tag})
        for j in milestones:
            for method, seed in D_JOBS:
                t = entries.get((method, seed, tag, j))
                if t is None:
                    continue
                b = evals["SFT", seed, tag, 0]
                reached, kept, lost, gained = paired_outcomes(t, b)
                peak = t["summary"]["coverage"]
                success = t["summary"]["successes"]
                dp = (peak - b["summary"]["coverage"]) * 100
                lines.append(
                    f"| {j} | {method}-{seed} | {success}/100 | {peak:.2%} | {gained - lost:+d} pp | {dp:+.2f} pp | {success}/{reached} | {kept} | {lost} | {gained} |"
                )
        stats = [(j, *x) for j in milestones for x in deltas(evals, tag, j, binary=True)]
        if stats:
            lines.extend(
                [
                    "",
                    "| Round | Paired contrast | Success change, pp [95%] | Peak change, pp [95%] |",
                    "| ---: | --- | ---: | ---: |",
                ]
            )
            for j, a, b, d, lo, hi in stats:
                vals = " | ".join(
                    f"{x:+.2f} [{lower:+.2f}, {h:+.2f}]"
                    for x, lower, h in zip(d, lo, hi, strict=True)
                )
                lines.append(f"| {j} | {a} minus {b} | {vals} |")
    lines.extend(
        [
            "",
            f"The primary comparison is D versus SFT at round {ITERS} on the reserved starts, previously used for SFT evaluation. Intervals resample 100 starts 20,000 times and keep both training seeds together. Drep is a separate sensitivity check. Multiple factors changed relative to each prior RL arm.",
        ]
    )
    figure(curves, evals, output / "d.png", jobs=D_JOBS, binary=True)
    (output / "D_PROGRESS.md").write_text("\n".join(lines) + "\n")
    print(
        {k: len(v) for k, v in curves.items()},
        n,
        "episodes",
        sum(restored.values()),
        "verified reloads",
        status,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "reference", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.source, args.reference, args.root, args.output)
