"""Validate paired receipts and render aggregate PushT training and rollout curves."""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent), str(HERE.parent / "periods_v1")])
from action_periods import contrast, validate_rows  # noqa: E402

STEPS = (5000, 10000, 15000, 20000)
MODELS = ("SmolVLA", "Hybrid")
SEEDS = (1000, 2000)
NAMES = [f"{m}-{s}" for s in SEEDS for m in MODELS]


def read(path):
    return json.loads(path.read_bytes())


def check(folder):
    stats = {}
    common = set()
    anchor = {}
    curves = {}
    trials = {}
    marker = folder / "complete.json"
    finished = marker.is_file() or all((folder / n / "complete.json").is_file() for n in NAMES)
    for name in NAMES:
        wd = folder / name
        if not (wd / "curve.json").is_file():
            assert not finished
            continue
        spec = read(wd / "spec.json")
        assert f"{spec['model']}-{spec['seed']}" == name
        assert (spec["batch"], spec["steps"], spec["warmup"], spec["decay"]) == (
            32,
            20000,
            1000,
            20000,
        )
        assert (spec["lr"], spec["floor"], spec["clip"]) == (1e-4, 2.5e-6, 10.0)
        assert spec["eval_steps"] == list(STEPS) and spec["starts"] == [1000, 1099]
        assert (
            spec["eval_batch"],
            spec["eval_seed"],
            spec["interval"],
            spec["flow"],
            spec["plan"],
            spec["horizon"],
        ) == (10, 1000, 8, 10, 50, 300)
        assert spec["frozen_vision"] and spec["frozen_world"] and spec["trainable"] == 99880992
        common.add(
            json.dumps(
                {k: v for k, v in spec.items() if k not in ("model", "seed", "order")},
                sort_keys=True,
            )
        )
        proof = read(wd / "restart.json")
        assert proof["replayed"] and proof["initial"] == spec["initial"]
        rows = read(wd / "curve.json")
        prev = 0
        trace = {}
        for r in rows:
            i = r["step"] - 1
            assert i < 20000 and 1 <= r["count"] <= 50 and r["step"] == prev + r["count"]
            prev = r["step"]
            factor = (
                (i + 1) / 1001
                if i < 1000
                else 0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * i / 20000))
            )
            assert math.isclose(r["lr"], 1e-4 * factor, rel_tol=1e-8)
            assert all(
                math.isfinite(r[k]) for k in ("loss", "grad", "max_grad", "lr", "clip", "seconds")
            )
            assert r["seconds"] > 0 and 0 <= r["clip"] <= 1 and r["loss"] >= 0
            trace[prev] = r["stream"]
        curves[name] = rows
        st = read(wd / "status.json")
        recent = [r for r in rows if r["step"] > max(0, prev - 200)]
        size = sum(r["count"] for r in recent)

        def mean(key):
            return sum(r[key] * r["count"] for r in recent) / size

        stats[name] = dict(
            step=prev,
            checkpoint=st["checkpoint"],
            phase=st["phase"],
            episodes=st["evaluated"],
            loss=mean("loss"),
            grad=mean("grad"),
            clip=mean("clip"),
            span=size,
            lr=rows[-1]["lr"],
            peak=max(x["peak_MiB"] for x in rows),
            ms=1000 * sum(r["seconds"] for r in recent) / size,
            trace=trace,
            order=spec["order"],
        )
        for step in STEPS:
            ep = wd / f"eval-{step:05}.json"
            if not ep.exists():
                assert not finished
                continue
            e = read(ep)
            assert e["spec"] == spec and e["step"] == step
            validate_rows(e["rows"])
            summary = e["summary"]
            assert (
                summary["n"] == 100
                and sum(int(x["success"]) for x in e["rows"]) == summary["successes"]
            )
            assert math.isclose(
                summary["coverage"], statistics.mean(x["coverage"] for x in e["rows"])
            )
            assert len(e["blocks"]) == 10
            for i, block in enumerate(e["blocks"]):
                key = (block["start_sha"], block["first_noise_sha"])
                assert anchor.setdefault(i, key) == key and 1 <= block["calls"] <= 38
            trials[name, step] = e
        if finished:
            assert prev == st["checkpoint"] == 20000 and len(trace) > 0
            done = read(wd / "complete.json")
            assert (
                done["sha"] == trials[name, 20000]["sha"]
                and done["spec"] == spec
                and done["stream"] == trace[20000]
            )
    if not stats:
        raise ValueError("No validated updates available yet")
    assert len(common) == 1
    matched = {}
    for seed in SEEDS:
        one, two = [stats.get(f"{m}-{seed}") for m in MODELS]
        if not one or not two:
            continue
        assert one["order"] == two["order"]
        ix = one["trace"].keys() & two["trace"].keys()
        assert all(one["trace"][s] == two["trace"][s] for s in ix)
        matched[seed] = max(ix, default=0)
    if len(stats) == 4:
        assert stats[NAMES[0]]["order"] != stats[NAMES[2]]["order"]
    if finished:
        assert len(trials) == 16 and list(matched.values()) == [20000, 20000]
        if marker.exists():
            assert read(marker)["episodes"] == 1600
    paired = {}
    for seed in SEEDS:
        for step in STEPS:
            a, b = [trials.get((f"{m}-{seed}", step)) for m in MODELS]
            if a and b:
                paired[f"{seed}/{step}"] = contrast(b["rows"], a["rows"])
    return stats, curves, trials, matched, paired, finished


def render(folder, out):
    stats, curves, trials, matched, paired, finished = check(folder)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 6.8), dpi=145)
    fig.subplots_adjust(top=0.81, bottom=0.1, left=0.085, right=0.965, hspace=0.48, wspace=0.20)
    fig.text(
        0.045,
        0.935,
        "PushT   /   Frozen vision   ·   20,000 updates per policy",
        weight="bold",
        fontsize=17,
        color="#10293e",
    )
    colors = ["#175DA0", "#bf4a10", "#388caf", "#e79332"]
    for num, name in enumerate(NAMES):
        if name not in curves:
            continue
        rows = curves[name]
        style = dict(color=colors[num], ls="--" if num >= 2 else "-", lw=1.85, label=name)
        x = [r["step"] for r in rows]
        for ax, k in zip(axes[0], ("loss", "grad")):
            ax.plot(x, [r[k] for r in rows], **style)
        tests = [s for s in STEPS if (name, s) in trials]
        for ax, k in zip(axes[1], ("rate", "coverage")):
            ax.plot(
                tests,
                [trials[name, s]["summary"][k] for s in tests],
                marker="o" if num < 2 else "s",
                **style,
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.038, 0.916),
        ncol=4,
        frameon=False,
    )
    for i, (ax, title) in enumerate(
        zip(
            axes.flatten(),
            (
                "Masked flow loss",
                "Gradient norm before clipping",
                "Success on 100 starts",
                "Mean peak coverage",
            ),
        )
    ):
        ax.set_title(title, fontweight="bold", loc="left", fontsize=11, color="#273e54")
        ax.set_xlabel("Optimizer update", fontsize=9)
        ax.grid(axis="y", color="#dce4ea", linewidth=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        if i >= 2:
            ax.set_ylim(0, 1.01)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xticks(STEPS)
            ax.set_xlim(4400, 20600)
            if i == 2:
                ax.axhline(0.42, ls=":", color="#606e78", lw=1)
            if not trials:
                ax.text(
                    0.5,
                    0.63,
                    "First evaluation at update 5,000",
                    ha="center",
                    color="#53697c",
                    transform=ax.transAxes,
                )
        else:
            ax.set_ylim(bottom=0)
            if max(s["step"] for s in stats.values()) >= 1000:
                ax.axvline(1000, color="#667682", lw=1, ls=":")
    tmp = out / "study20.png.tmp"
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(out / "study20.png")
    lines = [
        "# PushT frozen-vision SFT · 20,000 updates",
        "",
        "[Training design and verification](STUDY20.md)",
        "",
        "![Training loss, gradient norms, success and coverage](study20.png)",
        "",
        "All four policies completed training and evaluation."
        if finished
        else "This snapshot shows the most recent verified training windows. Rollouts appear only after all 100 starts finish for a checkpoint.",
        "",
        "| Policy | Updates | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in stats.items():
        lines.append(
            f"| {name} | {s['step']:,} | {s['span']} | {s['loss']:.5f} | {s['grad']:.3f} | {s['clip']:.1%} | {s['lr']:.3g} |"
        )
        print(
            name,
            s["step"],
            s["phase"],
            "last checkpoint",
            s["checkpoint"],
            "window",
            s["span"],
            "loss",
            round(s["loss"], 5),
            "grad",
            round(s["grad"], 3),
            "ms",
            round(s["ms"], 2),
            "peak MiB",
            round(s["peak"]),
        )
    lines += [
        "",
        "The plots use nonoverlapping windows of up to 50 updates. The table weights the latest windows by their update counts. The dotted line in the success plot marks the 42% reference.",
        "",
    ]
    for seed, step in matched.items():
        lines.append(
            f"- Seed {seed} has matching frame order, masks, flow noise and times through update {step:,}."
        )
    if trials:
        lines += [
            "",
            "## Fixed-start closed loop",
            "",
            "| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
        for step in STEPS:
            for name in NAMES:
                if (name, step) in trials:
                    s = trials[name, step]["summary"]
                    lo, hi = s["ci95"]
                    lines.append(
                        f"| {step:,} | {name} | {s['successes']}/100 | {lo:.1%}–{hi:.1%} | {s['coverage']:.2%} |"
                    )
        if paired:
            lines += [
                "",
                "## Hybrid minus SmolVLA on paired starts",
                "",
                "| Seed / update | Hybrid only | SmolVLA only | Exact paired p | Peak difference (pp) | Paired 95% interval (pp) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
            for key, s in paired.items():
                lo, hi = s["coverage_paired_95_pp"]
                lines.append(
                    f"| {key} | {s['only_a']} | {s['only_b']} | {s['mcnemar_two_sided']:.4g} | {s['peak_coverage_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |"
                )
        if finished:
            lines += ["", "## Final checkpoint", ""]
            for model in MODELS:
                x = [trials[f"{model}-{s}", 20000]["summary"] for s in SEEDS]
                hits = [q["successes"] for q in x]
                score = statistics.mean(hits)
                cov = statistics.mean(q["coverage"] for q in x)
                lines.append(
                    f"- {model} reached {score:.1f}% mean success ({hits[0]} and {hits[1]} per 100) and {cov:.2%} mean peak coverage. The difference from 42% is {score - 42:+.1f} percentage points."
                )
        lines += [
            "",
            "Both seeds reuse the same starts. Intervals describe starts within a training seed. Comparisons across checkpoints are exploratory.",
        ]
    tmp = out / "STUDY20_PROGRESS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "STUDY20_PROGRESS.md")
    print("Matched through", matched, "rollouts", len(trials) * 100, "complete", finished)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    render(args.records, args.output or args.records)
