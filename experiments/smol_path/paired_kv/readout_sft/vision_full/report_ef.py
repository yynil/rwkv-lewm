"""Render aggregate paired results. Do not send trace rows or machine telemetry to git."""

from pathlib import Path
import sys
import numpy as np
from protocol import read, sha, FIXED, RESERVED, SEEDS, full_receipt, reference_rows
from vision_spec import JOBS, SFT, verify, verify_curves, INITIAL


def table(out, names):
    out.extend(
        ["", "| " + " | ".join(names.split("/")) + " |", "|" + "---|" * len(names.split("/"))]
    )


def row(out, *v):
    out.append("| " + " | ".join(map(str, v)) + " |")


def contrast(pair):
    # Keep both model seeds for the same physical start together.
    rng = np.random.default_rng(310720)
    ids = rng.integers(0, 100, (10000, 100))

    def matrix(field):
        x, y = [
            np.array([[float(t[field]) for t in report["rows"]] for report in arm]) for arm in pair
        ]
        return x, y

    x, y = matrix("success")
    x90, y90 = matrix("reach90")

    def estimate(a, b):
        m = a.sum(0)
        d = b.sum(0)
        r = d[ids].sum(1)
        if d.sum() == 0:
            return "—"
        draws = 100 * m[ids].sum(1)[r > 0] / r[r > 0]
        lo, hi = np.quantile(draws, [0.025, 0.975])
        return f"{100 * m.sum() / d.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]"

    both = x90 * y90
    return estimate(x - y, np.ones_like(x)), int(both.sum()), estimate((x - y) * both, both)


def chart(out, curves, panels, probes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    colors = {"E": "#076a70", "F": "#bc5018", "A": "#768196"}
    for n, rows in sorted(curves.items()):
        arm, seed = n.split("-")
        style = dict(color=colors[arm], ls="-" if seed == "1000" else "--", label=n, lw=1.6)
        step = [r["step"] for r in rows]
        for ax, k in zip(axes[0], ("loss", "clip")):
            x = np.array([r[k] for r in rows])
            # Trailing intervals. No lookahead and no overlap between fits.
            y = [x[max(0, i - 7) : i + 1].mean() for i in range(len(x))]
            ax.plot(step, y, **style)
        ev = [
            (j, panels[("eval", j, int(seed), arm)]["metrics"])
            for j in FIXED
            if ("eval", j, int(seed), arm) in panels
        ]
        for ax, k in zip(axes[1], ("successes", "peak")):
            ax.plot(
                [j for j, r in ev],
                [r[k] * (1 if k == "successes" else 100) for j, r in ev],
                marker="o",
                **style,
            )
        pr = [
            (j, probes[("eval", j, int(seed), arm)])
            for j in FIXED
            if ("eval", j, int(seed), arm) in probes
        ]
        if pr:
            axes[2, 0].plot(
                [j for j, r in pr], [r["Z"]["rank"] for j, r in pr], marker="o", **style
            )
            axes[2, 1].plot(
                [j for j, r in pr],
                [
                    r["predictions"]["8"]["recursive"]
                    / max(1e-12, r["predictions"]["8"]["persistence"])
                    for j, r in pr
                ],
                marker="o",
                **style,
            )
    for i, (a, k) in enumerate(
        zip(
            axes.flat,
            (
                "Masked flow loss",
                "Clipped updates · fraction",
                "Success · fixed 100 (%)",
                "Mean peak overlap (%)",
                "Reset Z · entropy rank",
                "40-step recursive MSE / persistence",
            ),
        )
    ):
        a.set_title(k, loc="left")
        a.set_xlim((0, 40500))
        a.grid(alpha=0.18)
        a.set_xlabel("Optimizer step")
        if i == 0:
            a.set_yscale("log")
        if i in (2, 3):
            a.set_ylim((-1, 101))
        if i == 5:
            a.axhline(1, ls=":", color="grey")
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle("PushT  ·  A frozen   /   E vision   /   F full policy", fontsize=15)
    fig.savefig(out / "curves.png", dpi=145)
    plt.close(fig)


def render(fresh, out, code):
    root = fresh / "ef1"
    lines = [
        "# PushT paired imitation learning",
        "",
        "[Experiment design and metric definitions](README.md) · [A–D reference](../PROGRESS.md)",
        "",
        "RL is on hold. E and F use the same 206 demonstrations, 32-example batches, 40k schedule and 50-action plans with 8 commands executed. The two seeds are 1000 and 2000.",
    ]
    if not (root / "predecessor.json").is_file():
        lines += [
            "",
            "Waiting for the complete readout archive, independent audit and four free workers. The local two-update checks are excluded.",
            "",
            "Verified 0/160000 SFT updates and 0/4000 closed-loop episodes.",
        ]
        return lines
    base = fresh / "readouts1"
    assert read(base / "complete.json") == full_receipt(SFT, sha(fresh / "rl6/complete.json"))
    assert read(root / "predecessor.json") == dict(
        code=code, parent=sha(base / "complete.json"), audit=True
    )
    final = (root / "complete.json").is_file()
    counts = verify(fresh, code, final=final)
    if final:
        assert read(root / "complete.json") == dict(
            code=code,
            parent=sha(base / "complete.json"),
            strict_pairs=True,
            fits=4,
            updates=160000,
            evaluations=4000,
            checkpoints=32,
            blocks=400,
            stages=["vision"],
        )
    curves, panels, probes = {}, {}, {}
    training = []
    steps = 0
    for arm, s in JOBS:
        n = f"{arm}-{s}"
        d = root / "vision" / n
        ref = base / f"A-{s}"
        anchor = read(ref / "curve.json")
        verify_curves_a = reference_rows(fresh, s)
        from protocol import validate_streams

        validate_streams(anchor, verify_curves_a)
        curves[f"A-{s}"] = anchor
        if not (d / "status.json").exists():
            continue
        state = read(d / "status.json")
        assert state["model"] == arm and state["seed"] == s
        durable = int(state["checkpoint"])
        if not durable:
            continue
        assert 2 <= durable <= state["step"] <= 40000
        restart = read(d / "restart.json")
        assert restart["initial"] == INITIAL[arm] and restart["replayed"] and restart["step"] == 2
        steps += durable
        rows = [r for r in read(d / "curve.json") if r["step"] <= durable]
        verify_curves(rows, anchor, arm)
        assert rows[-1]["step"] == durable
        curves[n] = rows
        recent = rows[-8:]
        total = sum(r["count"] for r in recent)

        def stat(k):
            return sum(r[k] * r["count"] for r in recent) / total

        training.append(
            (
                n,
                durable,
                f"{stat('loss'):.5f}",
                f"{stat('clip'):.1%}",
                f"{stat('vision_grad'):.3f}",
                f"{stat('world_grad'):.3f}",
                f"{sum(r['seconds'] for r in recent) / total:.3f}",
                f"{max(r['peak_MiB'] for r in recent) / 1024:.2f}",
            )
        )
        for tag, items in (("eval", FIXED), ("new", RESERVED)):
            for j in items:
                path = d / f"{tag}-{j:05}.json"
                if not path.exists():
                    continue
                assert j <= durable
                panels[(tag, j, s, arm)] = read(path)
                panels[(tag, j, s, "A")] = read(ref / path.name)
                fp = d / f"forecast-{path.name}"
                if fp.exists():
                    probes[(tag, j, s, arm)] = read(fp)
    assert steps <= counts["steps"]
    if final:
        assert steps == 160000 and counts["episodes"] == 4000 and len(probes) == 40
    lines += [
        "",
        f"Verified {steps}/160000 SFT updates and {counts['episodes']}/4000 closed-loop episodes.",
        "",
        "All four fits and panels verified." if final else "Awaiting the final archive checks.",
    ]
    if not steps:
        return lines
    lines += [
        "",
        "![Training and closed-loop curves](curves.png)",
        "",
        "## Latest durable checkpoints",
        "",
        "Training values summarize up to eight recent log intervals per fit. Seconds exclude evaluation and checkpoint writes. Gradient norms precede clipping.",
    ]
    table(lines, "Run/Step/Loss/Clip/Vision grad/World grad/s per batch/Peak GiB")
    for r in training:
        row(lines, *r)
    chart(out, curves, panels, probes)
    for tag, title in (
        ("eval", "Fixed starts"),
        ("new", "Reserved starts, previously used in other studies"),
    ):
        keys = sorted(k for k in panels if k[0] == tag)
        if not keys:
            continue
        lines += [
            "",
            "## " + title,
            "",
            "Each row covers 100 complete rollouts. Conversion is successful scenes over scenes reaching 90% overlap. Stalls count 24-step stationary periods per eligible scene.",
        ]
        table(lines, "Step/Seed/Arm/Success/Peak/Conversion/Stall 24/Slips")
        for key in keys:
            _, j, s, a = key
            m = panels[key]["metrics"]
            row(
                lines,
                j,
                s,
                a,
                f"{m['successes']}%",
                f"{m['peak']:.1%}",
                f"{m['successes']}/{m['reach90']}",
                f"{m['stall24']}/{m['opportunity']}",
                m["slip"],
            )
        lines += [
            "",
            "Paired differences in percentage points with 95% scene-bootstrap intervals. Both seeds share each resampled scene. Conditional differences use the common 90% subset only.",
        ]
        table(lines, "Step/Contrast/Success difference/Common 90% pairs/Conditional difference")
        for j in sorted(set(k[1] for k in keys)):
            for a, b in ("FE", "EA", "FA"):
                if all((tag, j, s, k) in panels for s in SEEDS for k in (a, b)):
                    pair = [[panels[(tag, j, s, k)] for s in SEEDS] for k in (a, b)]
                    row(lines, j, a + " − " + b, *contrast(pair))
    if probes:
        lines += [
            "",
            "## State prediction on the same archived A trials",
            "",
            "Forecast horizon is measured in simulator commands. Only trajectories long enough for that horizon enter the denominator. Each pair of errors uses recorded and shuffled controls. H and Z are measured at reset. Latent distances can change scale as weights move.",
        ]
        table(lines, "Panel/Step/Run/H rank/H energy/Z rank/Z energy")
        for (tag, j, s, a), p in sorted(probes.items()):
            row(
                lines,
                tag,
                j,
                f"{a}-{s}",
                *[f"{p[k][v]:.3f}" for k in ("H", "Z") for v in ("rank", "energy")],
            )
        table(lines, "Panel/Step/Run/Horizon/N/Persistence/Recursive/Shuffled/Direct/Shuffled")
        for (tag, j, s, a), p in sorted(probes.items()):
            for h, m in p["predictions"].items():
                row(
                    lines,
                    tag,
                    j,
                    f"{a}-{s}",
                    5 * int(h),
                    m["count"],
                    *[
                        f"{m[x]:.5g}"
                        for x in (
                            "persistence",
                            "recursive",
                            "recursive_shuffled",
                            "direct",
                            "direct_shuffled",
                        )
                    ],
                )
    return lines


if __name__ == "__main__":
    inputs, out, code = sys.argv[1:]
    lines = render(Path(inputs), Path(out), code)
    (Path(out) / "PROGRESS.md").write_text("\n".join(lines) + "\n")
