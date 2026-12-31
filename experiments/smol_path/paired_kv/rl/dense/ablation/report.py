"""Render aggregate-only progress after validation. The input tree contains private JSON receipts."""

import sys
from pathlib import Path

import numpy as np
from checks import tests, verify_stage
from design import NAMES, SOURCES, STAGES, check_ref, read, sha

LABEL = {
    "g95": "Fixed 8 · λ 0.95",
    "adaptive": "Adaptive · λ 0.95",
    "g80": "Fixed 8 · λ 0.80",
    "g50": "Fixed 8 · λ 0.50",
}
COLORS = ["#1c4361", "#028279", "#ba571c", "#784ca6"]


def rate(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "—"


def load(fresh, code):
    root = fresh / "rl4"
    history = {}
    training = {}
    counts = {}
    if root.is_dir():
        check_ref(read(fresh / "rl3/complete.json"))
        for stage in STAGES:
            done = root / (stage + ".json")
            if done.exists():
                receipt = read(done)
                assert (
                    receipt["stage"] == stage
                    and receipt["code"] == code
                    and receipt["strict_pairs"]
                )
                assert receipt["prior"] == sha(fresh / "rl3/complete.json")
            counts[stage] = verify_stage(fresh, stage, code, final=done.exists())
        for mode in SOURCES:
            for name in NAMES + (["SFT-1000", "SFT-2000"] if mode in ("g95", "adaptive") else []):
                folder = root / mode / name
                if (folder / "curve.json").exists():
                    training[mode, name] = read(folder / "curve.json")
                for tag, j in tests(name):
                    path = folder / f"{tag}-{j:05}.json"
                    if path.is_file():
                        history[mode, name, tag, j] = read(path)
    finished = (root / "complete.json").exists()
    n = sum(len(z) for z in training.values())
    m = len(history) * 100
    if finished:
        final = read(root / "complete.json")
        assert final["strict_pairs"] and final["code"] == code and final["train_episodes"] == 24576
        assert final["archives"] == n == 768 and final["evaluations"] == m == 8800
        assert final["stages"] == list(STAGES) and all(
            (root / (s + ".json")).exists() for s in STAGES
        )
    return training, history, finished


def grouped(history):
    for family in ("SFT", "D", "Drep"):
        for tag, j in tests(family + "-1000"):
            for mode in SOURCES:
                fits = [history.get((mode, f"{family}-{s}", tag, j)) for s in (1000, 2000)]
                if all(fits):
                    assert [x["seed"] for x in fits[0]["rows"]] == [
                        x["seed"] for x in fits[1]["rows"]
                    ]
                    yield (family, tag, j, mode), [f["rows"] for f in fits]


def compare(x, y):
    def array(z, k):
        return np.array([[row[k] for row in run] for run in z], dtype=np.int64)

    assert np.array_equal(array(x, "seed"), array(y, "seed"))
    d = array(x, "success") - array(y, "success")
    by_scene = d.mean(0)
    idx = np.random.default_rng(550219).integers(0, 100, (20000, 100))
    l, h = np.quantile(by_scene[idx].mean(1) * 100, [0.025, 0.975])
    near = array(x, "reach90") * array(y, "reach90")
    both = array(x, "opportunity") * array(y, "opportunity")
    late = array(x, "stall24") - array(y, "stall24")

    def delta(change, mask):
        return (
            f"{100 * (change * mask).sum() / mask.sum():+.1f} ({mask.sum()})" if mask.sum() else "—"
        )

    return (
        f"{d.mean() * 100:+.1f} [{l:+.1f}, {h:+.1f}]",
        int((d > 0).sum()),
        int((d < 0).sum()),
        delta(d, near),
        delta(late, both),
    )


def chart(out, groups):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=145)
    fig.subplots_adjust(left=0.074, right=0.966, bottom=0.135, top=0.79, wspace=0.28, hspace=0.3)
    fig.text(
        0.035, 0.932, "PushT   /   Replanning and GAE", fontsize=20, color="#193447", weight="bold"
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
            for mode, color in zip(SOURCES, COLORS, strict=True):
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
    fig.legend(handles=list(lines.values()), loc="lower center", ncol=4, frameon=False)
    fig.savefig(out / "ablation.png")
    plt.close(fig)


def render(out, training, history, done):
    out.mkdir(exist_ok=True, parents=True)
    groups = dict(grouped(history))
    lines = [
        "# PushT control and credit ablations",
        "",
        "[Protocol](README.md) · [Dense control](../PROGRESS.md) · [Near-goal diagnosis](../near_goal/README.md)",
        "",
        f"Verified {sum(map(len, training.values()))}/768 new training batches and {len(history) * 100}/8800 clean evaluation episodes.",
        "",
        (
            "All stages verified."
            if done
            else "In progress."
            if training or history
            else "Queued behind the four dense control fits and their archive checks."
        ),
        "",
    ]
    if any(k[0] != "SFT" and k[1] == "eval" for k in groups):
        chart(out, groups)
        lines += ["![Matched fixed-start results](ablation.png)", ""]
    if training:
        lines += [
            "## Training with action noise",
            "",
            "The last eight completed rounds per fit are shown separately from clean control.",
            "",
            "| λ | Fit | Updates | Wins | Conversion | Peak | Sample s | Update s | Peak MiB |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for (mode, name), series in sorted(training.items()):
            if not series:
                continue
            z = series[-8:]
            wins = sum(r["train"]["successes"] for r in z)
            near = sum(r["safety"]["peak90"] for r in z)
            lines.append(
                f"| {LABEL[mode][-4:]} | {name} | {len(series)}/96 | {rate(wins, len(z) * 32)} | {rate(wins, near)} | {np.mean([r['train']['coverage'] for r in z]):.1%} | {np.mean([r['collect_s'] for r in z]):.1f} | {np.mean([r['update_s'] for r in z]):.1f} | {max(r['peak_mib'] for r in z)} |"
            )
        lines += [""]
    if history:
        lines += [
            "## Clean closed loop",
            "",
            "Success requires a first hit strictly above 95%. Conversion divides wins by starts reaching 90%. Long stalls count episodes with 24 consecutive stationary actions at or above 90%, among episodes first reaching 90% with at least 24 actions left. Slips count any subsequent dip below 90%. Calls are per episode.",
            "",
        ]
        for tag, name in (("eval", "Fixed starts"), ("new", "Reserved starts")):
            rows = [(key, r) for key, r in history.items() if key[2] == tag]
            if not rows:
                continue
            lines += [
                f"### {name}",
                "",
                "| Round | Actor | Condition | Wins | Peak | Conversion | Long stalls | Slips | Calls |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for (mode, fit, _, j), r in sorted(
                rows, key=lambda t: (t[0][3] % 40000, t[0][1], SOURCES.index(t[0][0]))
            ):
                m = r["metrics"]
                label = LABEL[mode] if j != 40000 else LABEL[mode].split(" ·")[0]
                lines.append(
                    f"| {0 if j == 40000 else j} | {fit} | {label} | {m['successes']}/100 | {m['peak']:.2%} | {rate(m['successes'], m['reach90'])} | {rate(m['stall24'], m['opportunity'])} | {rate(m['slip'], m['reach90'])} | {m['calls'] / 100:.1f} |"
                )
            lines += [""]
    pairs = [(k, v) for k, v in groups.items() if k[3] != "g95" and (*k[:3], "g95") in groups]
    if pairs:
        lines += [
            "## Paired differences",
            "",
            "Each comparison subtracts the fixed 8-step control at the same round and seeds. SFT has no λ. Other controls use 0.95. Differences are percentage points. The success interval resamples the 100 scene indices 20,000 times, retaining both seeds. The last two columns use common eligible episodes only, with denominators in parentheses. These conditional populations depend on the policies.",
            "",
            "| Split | Fit | Round | Variant | Δ success [95%] | New | Lost | Δ conversion | Δ long stalls |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for (family, tag, j, mode), r in pairs:
            x = compare(r, groups[family, tag, j, "g95"])
            lines.append(
                f"| {tag} | {family} | {0 if j == 40000 else j} | {'Adaptive' if family == 'SFT' else LABEL[mode]} | "
                + " | ".join(map(str, x))
                + " |"
            )
    (out / "PROGRESS.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    render(Path(sys.argv[2]), *load(Path(sys.argv[1]), sys.argv[3]))
