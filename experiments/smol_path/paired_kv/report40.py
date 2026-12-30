"""Render checked 20k to 40k PushT results as aggregate Markdown and PNG."""

import argparse
from pathlib import Path

import numpy as np

from check40 import check
from study40 import END, MILESTONES, START, rate
from study_report import MODELS, NAMES, SEEDS

FIXED = (START, *MILESTONES)
COLORS = ("#165d9b", "#be490d", "#3b8dbb", "#e68236")


def latest(rows):
    training = [row for row in rows if row["step"] > START]
    if not training:
        raise ValueError("Waiting for the first extension window in each run")
    subset = [r for r in training if r["step"] - r["count"] >= rows[-1]["step"] - 200]
    n = sum(r["count"] for r in subset)
    return dict(
        step=rows[-1]["step"],
        n=n,
        lr=rows[-1]["lr"],
        ms=1000 * sum(r["seconds"] for r in subset) / n,
        peak=max(r["peak_MiB"] for r in training),
        **{k: sum(r[k] * r["count"] for r in subset) / n for k in ("loss", "grad", "clip")},
    )


def per_start(table, model, step):
    """Keep the two fits of each start together before computing any differences."""
    runs = [table[f"{model}-{seed}", step]["rows"] for seed in SEEDS]
    assert [x["seed"] for x in runs[0]] == [x["seed"] for x in runs[1]]
    return np.mean([[[r["success"], r["coverage"]] for r in rows] for rows in runs], axis=0)


def differences(table):
    """Resample common starts, conditional on the two fitted seeds."""
    a, b = MODELS
    data = {(m, s): per_start(table, m, s) for m in MODELS for s in (START, END)}
    rng = np.random.default_rng(47021)
    ix = rng.integers(0, 100, size=(20000, 100))
    for label, delta in (
        (f"{a} 40k minus 20k", data[a, END] - data[a, START]),
        (f"{b} 40k minus 20k", data[b, END] - data[b, START]),
        ("Hybrid minus SmolVLA at 40k", data[b, END] - data[a, END]),
    ):
        lower, upper = np.quantile(delta[ix].mean(axis=1) * 100, [0.025, 0.975], axis=0)
        yield label, delta.mean(axis=0) * 100, lower, upper


def figure(curves, fixed, new, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, FuncFormatter

    fig, axes = plt.subplots(2, 3, figsize=(14.3, 7.3), dpi=145)
    fig.subplots_adjust(left=0.06, top=0.8, right=0.98, bottom=0.10, wspace=0.26, hspace=0.50)
    fig.text(
        0.045,
        0.93,
        "PushT    /    Frozen vision and backbone    ·    SFT continuation",
        fontsize=18,
        color="#142f44",
        weight="bold",
    )
    for i, name in enumerate(NAMES):
        style = dict(color=COLORS[i], ls="--" if i >= 2 else "-", lw=1.6, label=name)
        rows = [r for r in curves[name] if r["step"] >= 18000]
        for ax, key in zip(axes[0, :2], ("loss", "grad")):
            # Aggregate consecutive points by absolute 200-update windows.
            groups = {}
            for r in rows:
                groups.setdefault((r["step"] - 1) // 200, []).append(r)
            xs = [batch[-1]["step"] for batch in groups.values()]
            ys = [
                sum(r[key] * r["count"] for r in batch) / sum(r["count"] for r in batch)
                for batch in groups.values()
            ]
            ax.plot(xs, ys, **style)
        for ax, table, steps, key in (
            (axes[1, 0], fixed, FIXED, "rate"),
            (axes[1, 1], fixed, FIXED, "coverage"),
            (axes[1, 2], new, (START, END), "rate"),
        ):
            points = [s for s in steps if (name, s) in table]
            if points:
                ax.plot(
                    points,
                    [table[name, s]["summary"][key] for s in points],
                    marker="o" if i < 2 else "s",
                    markersize=5,
                    **style,
                )

    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.04, 0.905),
        ncol=4,
        frameon=False,
    )
    lr = axes[0, 2]
    last = min(rows[-1]["step"] for rows in curves.values())
    xs = sorted(set(range(START + 1, END, 50)) | {20500, last, END})
    for x, ls, color, name in (
        (xs, ":", "#8496a5", "Planned"),
        ([x for x in xs if x <= last], "-", "#177264", "All four runs"),
    ):
        lr.plot(x, [rate(None, i - 1, END) * 1e6 for i in x], ls=ls, lw=2, color=color, label=name)
    lr.legend(frameon=False, fontsize=8, loc="upper right")
    titles = (
        "Masked flow loss",
        "Gradient norm before clipping",
        "Learning rate  (× 10⁻⁶)",
        "Success · original starts",
        "Mean peak coverage · original",
        "Success · new starts",
    )
    for i, (ax, title) in enumerate(zip(axes.flat, titles)):
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color="#213b51")
        ax.set_xlabel("Optimizer update", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#dce4ea", linewidth=0.65)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
        ax.tick_params(labelsize=9)
        if i < 2:
            ax.axvline(START, color="#82909e", ls=":", lw=1)
            if last < 24000:
                ax.set_xlim(17900, max(21000, max(t[-1]["step"] for t in curves.values()) + 100))
            ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        else:
            ax.set_xticks(FIXED if i != 5 else [START, END])
            ax.set_xlim(19300, 40700)
        if i >= 3:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if i != 5 or new:
                vals = [
                    s["summary"]["coverage" if i == 4 else "rate"]
                    for s in (new if i == 5 else fixed).values()
                ]
                bounds = [0.7, 0.9] if i == 4 else [0.3, 0.5]
                low = max(0.0, np.floor(20 * min(bounds[0], min(vals) - 0.025)) / 20)
                high = min(1.01, np.ceil(20 * max(bounds[1], max(vals) + 0.025)) / 20)
                ax.set_ylim(low, high)
                ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
            else:
                ax.set_ylim(0, 1.01)
        if i == 3:
            ax.axhline(0.42, color="#687581", ls=":", lw=1)
        if i == 5 and not new:
            ax.text(
                0.5,
                0.56,
                "Reserved for the final comparison\n20k and 40k on 100 new starts",
                color="#486377",
                fontsize=10,
                ha="center",
                va="center",
                transform=ax.transAxes,
                bbox=dict(facecolor="white", edgecolor="none", pad=6),
            )
    tmp = out / "study40.png.tmp"
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(out / "study40.png")


def outcomes(table, steps, title):
    lines = [
        "",
        "## " + title,
        "",
        "| Update | Policy | Success | Wilson 95% interval | Mean peak coverage |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for step in steps:
        for name in NAMES:
            if (name, step) in table:
                s = table[name, step]["summary"]
                lo, hi = s["ci95"]
                lines.append(
                    f"| {step:,} | {name} | {s['successes']}/100 | {lo:.1%}–{hi:.1%} | "
                    f"{s['coverage']:.2%} |"
                )
    if all((n, k) in table for n in NAMES for k in (START, END)):
        lines += ["", "### Two-seed means", ""]
        for model in MODELS:
            values = [per_start(table, model, step).mean(axis=0) for step in (START, END)]
            lines.append(
                f"- {model} went from {values[0][0]:.1%} to {values[1][0]:.1%} success "
                f"and from {values[0][1]:.2%} to {values[1][1]:.2%} mean peak coverage."
            )
        lines += [
            "",
            "| Paired change | Success, pp (95% interval) | Peak coverage, pp (95% interval) |",
            "| --- | ---: | ---: |",
        ]
        for label, d, lo, hi in differences(table):
            cells = [f"{v:+.2f} [{a:+.2f}, {b:+.2f}]" for v, a, b in zip(d, lo, hi)]
            lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    return lines


def render(parent, folder, out):
    curves, status, fixed, new, matched, final = check(parent, folder)
    stats = {n: latest(curves[n]) for n in NAMES}
    out.mkdir(parents=True, exist_ok=True)
    figure(curves, fixed, new, out)
    lines = [
        "# PushT · 20k to 40k continuation",
        "",
        "[Protocol](STUDY40.md) · [Original 20k results](STUDY20_PROGRESS.md)",
        "",
        "![Training, learning rate and simulator results](study40.png)",
        "",
        "All four continuations and 2,400 additional simulator episodes passed verification."
        if final
        else "Training and evaluation are in progress. Each published score includes 100 completed episodes.",
        "",
        "| Policy | Update | Window | Mean loss | Mean gradient norm | Clipped | Learning rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, s in stats.items():
        lines.append(
            f"| {name} | {s['step']:,} | {s['n']} | {s['loss']:.5f} | {s['grad']:.3f} "
            f"| {s['clip']:.1%} | {s['lr']:.4g} |"
        )
        st = status[name]
        print(
            name,
            s["step"],
            st["phase"],
            "saved",
            st["checkpoint"],
            "window",
            s["n"],
            "loss",
            round(s["loss"], 5),
            "grad",
            round(s["grad"], 3),
            "clip",
            s["clip"],
            "ms",
            round(s["ms"], 2),
            "peak MiB",
            round(s["peak"]),
        )
    lines += [
        "",
        "The vertical line marks the continuation. Training curves show weighted windows of up "
        "to 200 updates. The dotted success reference is 42%.",
        "",
        "All four runs reloaded the original AdamW moments and reproduced update 20,001 twice.",
        "",
    ]
    for seed, shared in matched.items():
        lines.append(
            f"- Seed {seed} matches on samples, masks, noise and flow times through update {shared:,}."
        )
    lines += outcomes(fixed, FIXED, "Original starts · 1000–1099")
    if new:
        lines += outcomes(new, (START, END), "New starts · 73000–73099")
    else:
        lines += [
            "",
            "The reserved starts open after all four 40k evaluations on the original starts.",
        ]
    lines += [
        "",
        "The 20k scores on original starts come from the completed study. Training seeds share "
        "the same 100 starts within each set. Paired intervals resample starts and keep both "
        "training seeds together. They condition on the two trained seeds.",
    ]
    tmp = out / "STUDY40_PROGRESS.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "STUDY40_PROGRESS.md")
    print(
        "Matched",
        matched,
        "additional episodes",
        100 * (len(fixed) - 4 + len(new)),
        "complete",
        final,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.parent, args.records, args.output)
