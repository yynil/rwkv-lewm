"""Check dense D receipts against the original D and SFT runs. Publish aggregates only."""

import argparse
import json
from pathlib import Path

import numpy as np
from check40 import validate_trial
from report_d import paired_outcomes, quality
from reward import WEIGHTS
from rl_policy import D_JOBS
from rl_report import trailing
from verify_rl import check_row, verify


def read(f):
    return json.loads(f.read_bytes())


def checked(fresh, root):
    old, baseline, _, complete = verify(fresh / "study2", fresh / "rl2", reference=fresh / "rl1")
    assert complete and __debug__
    done = (root / "complete.json").exists()
    runs, tests, anchors, restart = {}, {}, {}, {}
    for method, seed in D_JOBS:
        name = f"{method}-{seed}"
        folder = root / name
        spec = read(folder / "spec.json")
        ref = read(fresh / "rl2" / name / "spec.json")
        assert all(spec[k] == v for k, v in ref.items() if k not in ("reward", "code"))
        assert spec["reward"] == "sft_potential_v2" and spec["reference_code"] == ref["code"]
        assert spec["weights"] == list(WEIGHTS)
        assert anchors.setdefault("scale", spec["scale"]) == spec["scale"]
        assert anchors.setdefault("code", spec["code"]) == spec["code"]
        rows = runs[name] = read(folder / "curve.json")
        assert len(rows) <= 96
        if rows:
            proof = read(folder / "first.json")
            assert proof["code"] == spec["code"] and proof["parent"] == spec["parent_sha"]
            assert all(
                proof[k] == rows[0][k]
                for k in (
                    "commands",
                    "decisions",
                    "sample",
                    "normalized",
                    "rewards",
                    "stream",
                    "jitter",
                    "common_draws",
                )
            )
            peaks = read(folder / "precision.json")
            assert len(peaks) == 32
            np.testing.assert_allclose(
                peaks, read(fresh / "rl2" / name / "precision.json"), rtol=0, atol=1e-12
            )
        for i, r in enumerate(rows):
            check_row(r, binary=True)
            original = old[name][i]
            assert r["step"] == i + 1
            assert all(r[k] == original[k] for k in ("stream", "jitter", "common_draws"))
            if i == 0:
                assert all(
                    r[k] == original[k]
                    for k in ("commands", "decisions", "sample", "normalized", "rewards")
                )
            s = r["safety"]
            assert s["converted"] == r["train"]["successes"] <= s["peak90"] <= 32
            assert s["nonterminal"] + 32 == r["active"]
            assert not (s["false_win"] or s["bad_pose"]) and s["max_imbalance"] <= 2e-12
            assert s["max_failed_return"] is None or s["max_failed_return"] <= 0
            assert s["min_success_return"] is None or s["min_success_return"] > 0
            assert 0 <= s["paid_retreat90"] <= s["retreat90"] <= s["near90"] <= s["nonterminal"]
            assert 0 <= s["flat90"] <= s["near90"] and 0 <= s["feedback"] <= s["nonterminal"]
            assert all(len(bytes.fromhex(r[k])) == 32 for k in ("credit_sha", "trajectory_sha"))
        restart[name] = (folder / "restart.json").exists() and read(folder / "restart.json")[
            "restored"
        ]
        if restart[name]:
            reload = read(folder / "restart.json")
            assert reload["step"] == 1 and reload["sha"] != spec["parent_sha"]
        for tag, j in [("eval", i) for i in (24, 48, 72, 96)] + [("new", 96)]:
            path = folder / f"{tag}-{j:05d}.json"
            if not path.exists():
                assert not done
                continue
            rec = tests[method, seed, tag, j] = read(path)
            assert j <= len(rows)
            validate_trial(rec, spec, j, 1000 if tag == "eval" else 73000, anchors)
            prev = baseline[method, seed, tag, j]
            assert all(
                a[k] == b[k]
                for a, b in zip(rec["blocks"], prev["blocks"], strict=True)
                for k in ("start_sha", "first_noise_sha")
            )
            if tag == "new":
                assert rec["sha"] == tests[method, seed, "eval", 96]["sha"]
        if done:
            receipt = read(folder / "complete.json")
            assert len(rows) == 96 and restart[name] and receipt["episodes"] == 3072
            assert (
                receipt["spec"] == spec and receipt["sha"] == tests[method, seed, "eval", 96]["sha"]
            )
            assert receipt["env_steps"] == sum(r["train"]["steps"] for r in rows)
    if done:
        receipt = read(root / "complete.json")
        assert len(tests) == 20 and receipt["archives"] == 384 and receipt["strict_pairs"]
        assert receipt["train_episodes"] == 12288 and receipt["episodes"] == 2000
    return runs, tests, baseline, restart, done


def changes(tests, baseline, method, tag, j):
    if any((method, s, tag, j) not in tests for s in (1000, 2000)):
        return

    def data(trial):
        return np.array([[a["success"], a["coverage"]] for a in trial["rows"]])

    for base in (method, "SFT"):
        diff = (
            np.mean(
                [
                    data(tests[method, s, tag, j])
                    - data(baseline[base, s, tag, 0 if base == "SFT" else j])
                    for s in (1000, 2000)
                ],
                0,
            )
            * 100
        )
        ix = np.random.default_rng(47021).integers(0, 100, (20000, 100))
        low, high = np.quantile(diff[ix].mean(1), [0.025, 0.975], axis=0)
        vals = " | ".join(
            f"{v:+.2f} [{a:+.2f}, {b:+.2f}]"
            for v, a, b in zip(diff.mean(0), low, high, strict=True)
        )
        yield f"| {j} | Dense {method} vs {('terminal ' + base) if base != 'SFT' else base} | {vals} |"


def chart(runs, tests, baseline, out):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=130)
    fig.subplots_adjust(left=0.065, top=0.8, bottom=0.09, right=0.97, hspace=0.5, wspace=0.28)
    fig.text(
        0.05,
        0.93,
        "PushT   /   Dense FPO + GAE + Critic",
        fontsize=20,
        weight="bold",
        color="#193447",
    )
    fig.text(
        0.05,
        0.875,
        "Top row shows eight-round training averages. Bottom row uses 100 shared starts without added jitter. Gray markers show SFT at 40k.",
        fontsize=11,
    )
    for method, seed in D_JOBS:
        name = f"{method}-{seed}"
        rows = runs[name]
        x = np.arange(1, len(rows) + 1)
        style = {
            "color": {
                "D-1000": "#08796e",
                "D-2000": "#316db3",
                "Drep-1000": "#ac396f",
                "Drep-2000": "#c86c0e",
            }[name],
            "ls": "-" if seed == 1000 else "--",
            "lw": 1.8,
        }
        for ax, y in zip(
            axes[0],
            (
                [r["train"]["rate"] for r in rows],
                [r["safety"]["feedback"] / r["safety"]["nonterminal"] for r in rows],
                [r["critic"]["brier"] for r in rows],
            ),
            strict=True,
        ):
            ax.plot(
                x,
                trailing(y),
                **style,
                marker=("o" if seed == 1000 else "s") if len(x) < 4 else None,
                label=name,
            )
        ys = [(0, baseline["SFT", seed, "eval", 0])] + [
            (j, tests[method, seed, "eval", j])
            for j in (24, 48, 72, 96)
            if (method, seed, "eval", j) in tests
        ]
        for i, ax in enumerate(axes[1]):
            y = []
            for j, t in ys:
                reached = sum(r["coverage"] >= 0.9 for r in t["rows"])
                y.append(
                    (
                        t["summary"]["rate"],
                        t["summary"]["successes"] / reached if reached else np.nan,
                        t["summary"]["coverage"],
                    )[i]
                )
            if len(ys) > 1:
                ax.plot([j for j, _ in ys], y, **style, marker="o" if seed == 1000 else "s", ms=5)
            if method == "D":
                ax.plot(
                    [0],
                    [y[0]],
                    marker="o" if seed == 1000 else "s",
                    color="#536578",
                    ms=5,
                    zorder=5,
                )
    if not tests:
        for ax in axes[1]:
            ax.text(
                0.54,
                0.52,
                "First evaluation at round 24",
                transform=ax.transAxes,
                ha="center",
                color="#536578",
                fontsize=10,
            )
    for i, (ax, title) in enumerate(
        zip(
            axes.flat,
            (
                "Exploration success",
                "Nonterminal |reward| > 0.001",
                "Pre-update Brier score",
                "Closed-loop success",
                "Success after reaching 90%",
                "Mean peak coverage",
            ),
            strict=True,
        )
    ):
        ax.set_title(title, loc="left", fontsize=12, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Round")
        if i != 2:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if i >= 3:
            ax.set_xticks([0, 24, 48, 72, 96])
            ax.set_xlim(-4, 100)
            ax.set_ylim(0, 1)
        else:
            ax.set_xlim(0, max(4, max(map(len, runs.values()))) + 1)
            upper = max((r["critic"]["brier"] for rows in runs.values() for r in rows), default=0)
            ax.set_ylim(0, 1 if i != 2 else max(0.4, upper * 1.1))
            ax.xaxis.get_major_locator().set_params(integer=True)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=4,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(0.97, 0.898),
    )
    fig.savefig(out)
    plt.close(fig)


def conversion(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "–"


def report(fresh, root, out):
    runs, tests, baseline, restart, done = checked(fresh, root)
    out.mkdir(exist_ok=True, parents=True)
    status = "Complete" if done else "In progress"
    lines = [
        "# PushT · Dense FPO with GAE and an independent critic",
        "",
        "[Reward design](README.md) · [Offline audit](AUDIT.md) · [Terminal-only reference](../D_PROGRESS.md)",
        "",
        f"{status}. Verified {sum(map(len, runs.values())):,}/384 training batches and {100 * len(tests):,}/2,000 clean evaluation episodes.",
        "",
        "![Learning and matched closed-loop performance](dense.png)",
        "",
        "## Training with exploration",
        "",
        "Only the reward changes from the matching terminal-only run. Drep redraws the extra action noise. Each update uses 32 episodes, two optimizer passes and eight of 50 commands. Rates and timings cover the latest eight completed rounds per fit. Curves show trailing eight-round averages above and fixed-start evaluations below.",
        "",
        "| Fit | Rounds | Episodes | Success | Peak | Conversion | Feedback | Brier | ECE | Seconds per round¹ | Reload |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, rows in runs.items():
        w = rows[-8:]
        if not w:
            continue
        brier, ece = quality(w)

        def total(k, w=w):
            return sum(r["safety"][k] for r in w)

        speed = np.mean([r["collect_s"] + r["update_s"] for r in w])
        lines.append(
            f"| {name} | {len(rows)} | {32 * len(rows):,} | {total('converted') / (len(w) * 32):.1%} | {np.mean([r['train']['coverage'] for r in w]):.2%} | {conversion(total('converted'), total('peak90'))} | {total('feedback') / total('nonterminal'):.1%} | {brier:.4f} | {ece:.2%} | {speed:.1f} | {'yes' if restart[name] else 'pending'} |"
        )
    lines.extend(
        [
            "",
            "¹ Includes simulation, replay, archiving and updates. Excludes checkpointing and clean evaluation. Conversion counts successful episodes among those reaching 90% coverage. Feedback counts absolute process rewards above 0.001 outside terminal intervals. Brier and calibration error use decision-weighted pre-update predictions in success units.",
            "",
            "## Reward checks across all completed rounds",
            "",
            "| Fit | False wins | Rewarded worse poses | Paid retreats after 90% | Flat intervals after 90% | Largest return residual |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, rows in runs.items():
        if not rows:
            continue
        ss = [r["safety"] for r in rows]

        def num(k, ss=ss):
            return sum(s[k] for s in ss)

        lines.append(
            f"| {name} | {num('false_win')} | {num('bad_pose')} | {num('paid_retreat90')}/{num('retreat90')} | {num('flat90')}/{num('near90')} | {max(s['max_imbalance'] for s in ss):.2e} |"
        )
    lines.extend(
        [
            "",
            "A false win is a disagreement between the sign of total return and simulator success. A worse pose loses over 0.1 coverage point while neither position nor angle improves. The retreat and flat counts only cover nonterminal decision intervals. Paid retreats lose over 0.1 point from at least 90% coverage and still collect positive credit. Flat intervals have unchanged endpoint coverage within 1e−10. The balance check compares total reward plus reset potential against true success. Zero violations cannot rule out every learned shortcut.",
            "",
        ]
    )
    for tag, title in (("eval", "Fixed starts"), ("new", "Reserved starts")):
        lines.extend(
            [
                "## " + title,
                "",
                "No added action jitter. Success requires coverage strictly above 95%. Retention refers to successful starts from the seed-matched 40k SFT policy.",
                "",
                "| Round | Fit | Success | Mean peak | Conversion | Kept | Lost | New | vs terminal | vs SFT |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        comparisons = []
        for s in (1000, 2000):
            b = baseline["SFT", s, tag, 0]
            n = b["summary"]["successes"]
            lines.append(
                f"| 0 | SFT-{s} | {n}/100 | {b['summary']['coverage']:.2%} | {conversion(n, paired_outcomes(b, b)[0])} | – | – | – | – | – |"
            )
        for j in (24, 48, 72, 96):
            for m, s in D_JOBS:
                rec = tests.get((m, s, tag, j))
                if not rec:
                    continue
                base = baseline["SFT", s, tag, 0]
                near, kept, lost, gained = paired_outcomes(rec, base)
                success = rec["summary"]["successes"]
                delta = success - baseline[m, s, tag, j]["summary"]["successes"]
                lines.append(
                    f"| {j} | {m}-{s} | {success}/100 | {rec['summary']['coverage']:.2%} | {conversion(success, near)} | {kept} | {lost} | {gained} | {delta:+d} pp | {gained - lost:+d} pp |"
                )
            for m in ("D", "Drep"):
                comparisons.extend(changes(tests, baseline, m, tag, j))
        lines.append("")
        if comparisons:
            lines.extend(
                [
                    "| Round | Paired comparison | Success change in pp [95%] | Peak change in pp [95%] |",
                    "| ---: | --- | ---: | ---: |",
                    *comparisons,
                    "",
                ]
            )
        else:
            lines.extend(["Pending the first complete evaluation.", ""])
    lines.extend(
        [
            "The primary comparison pairs D with its terminal-only counterpart at round 96 on the reserved starts. The same reserved starts were used to test SFT and the terminal-only policies. Drep is a separate sensitivity check. Intervals resample 100 matched starts 20,000 times while keeping the two seeds together. These intervals describe variation across starts for these fits.",
            "",
        ]
    )
    (out / "PROGRESS.md").write_text("\n".join(lines))
    chart(runs, tests, baseline, out / "dense.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fresh", "root", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report(args.fresh, args.root, args.out)
