"""Audit paired PushT snapshots and publish only aggregate results."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMS = ("J1", "J2", "J3", "J4")
SEEDS = (1000, 2000)
JOBS = [(a, s) for s in SEEDS for a in ARMS]
PANELS = {"eval": list(range(5000, 40001, 5000)), "new": [20000, 40000]}


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def finite(obj):
    if isinstance(obj, dict):
        for x in obj.values():
            finite(x)
    elif isinstance(obj, list):
        for x in obj:
            finite(x)
    elif isinstance(obj, float):
        assert math.isfinite(obj)


def table(lines, columns, rows):
    if rows:
        lines += ["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in rows:
            assert len(row) == len(columns)
            lines.append("| " + " | ".join(map(str, row)) + " |")


def accept(root, code):
    proof = read(root / "accepted.json")
    assert proof["code"] == code and len(proof["checks"]) == 8
    known, specs = {}, {}
    for arm, seed in JOBS:
        name = f"{arm}-{seed}"
        f = root / "checks" / f"{name}.json"
        assert sha(f) == proof["checks"][name]
        r = read(f)
        finite(r)
        assert (
            r["replayed"]
            and r["target_grad"] > 0
            and r["padding"]
            and r["padding_grad"]
        )
        s = specs[name] = r["spec"]
        assert (s["arm"], s["seed"], s["code"]) == (arm, seed, code)
        assert (s["batch"], s["plan"], s["interval"], s["steps"]) == (32, 50, 8, 40000)
        assert s["rank"] == (8 if arm in ("J1", "J3") else 0)
        assert s["head"] == ("mlp" if arm in ("J1", "J2") else "transformer")
        assert s["weights_loss"] == [1.0, 1.0, 0.25, 0.05, 0.015, 0.01]
        assert s["eval_steps"] == PANELS["eval"] and s["new_steps"] == PANELS["new"]
        init = (
            s["order"],
            s["sig_seed"],
            s["initial_tower"],
            s["weights"],
            r["observed"],
            r["frames"],
            r["mask"],
            *(r["metrics"][k] for k in ("jepa", "direct", "recursive", "sig", "sadl")),
        )
        assert known.setdefault(seed, init) == init
        head = (s["initial_head"], r["head"], r["metrics"]["loss"])
        assert known.setdefault((seed, s["head"]), head) == head
    return specs


def panel(folder, spec, tag, j, starts, sources):
    name = f"{tag}-{j:05}.json"
    verify = folder / f"verified-{j:05}.json"
    if not all(
        f.is_file() for f in (folder / name, folder / ("forecast-" + name), verify)
    ):
        return None
    d, p, v = read(folder / name), read(folder / ("forecast-" + name)), read(verify)
    finite(d)
    finite(p)
    assert (
        d["spec"] == spec
        and d["step"] == v["step"] == j
        and d["sha"] == v["sha"] == p["meta"]["sha"]
    )
    assert not d["adaptive"]
    source = p["meta"]["source"]
    assert sources.setdefault(tag, source) == source
    assert p["meta"] == dict(
        source=source,
        step=j,
        sha=d["sha"],
        panel=tag,
        code=spec["code"],
        arm=spec["arm"],
        seed=spec["seed"],
    )
    ids = [b["start_sha"] for b in d["blocks"]]
    assert len(ids) == 10 and starts.setdefault(tag, ids) == ids
    first = 1000 if tag == "eval" else 73000
    rows = d["rows"]
    assert [r["seed"] for r in rows] == list(range(first, first + 100))
    for r in rows:
        assert 0 <= r["coverage"] <= 1.000001 and 0 < r["steps"] <= 300
        assert r["calls"] == math.ceil(r["steps"] / 8) and (
            r["success"] or r["steps"] == 300
        )
        assert r["success"] == (r["coverage"] > 0.95) and r["reach90"] == (
            r["coverage"] >= 0.90
        )
    m = d["metrics"]
    assert m["n"] == 100 and m["successes"] == sum(r["success"] for r in rows)
    assert all(
        m[k] == sum(r[k] for r in rows)
        for k in ("reach90", "stall24", "slip", "steps", "calls")
    )
    assert abs(m["peak"] - np.mean([r["coverage"] for r in rows])) < 1.0e-7
    assert list(sorted(map(int, p["predictions"]))) == [1, 4, 8, 16]
    for h, w in p["predictions"].items():
        expected = 99 if (tag, h) == ("eval", "16") else 100
        assert w["count"] == expected and min(w.values()) >= 0
    assert all(p[k]["rank"] > 0 and p[k]["energy"] >= 0 for k in ("H", "Z"))
    return d, p


def paired(data, tag, j, a, b):
    # Resample scene IDs, keeping both training seeds together.
    def values(arm, k):
        return np.array(
            [[float(r[k]) for r in data[tag, j, arm, s][0]["rows"]] for s in SEEDS]
        )

    diff = values(a, "success") - values(b, "success")
    both = values(a, "reach90") * values(b, "reach90")
    ix = np.random.default_rng(310720).integers(0, 100, (10000, 100))

    def interval(mask):
        if mask.sum() == 0:
            return "—"
        den = mask.sum(0)[ix].sum(1)
        num = (diff * mask).sum(0)[ix].sum(1)
        lo, hi = np.quantile(100 * num[den > 0] / den[den > 0], [0.025, 0.975])
        return f"{100 * (diff * mask).sum() / mask.sum():+.1f} [{lo:+.1f}, {hi:+.1f}]"

    return interval(np.ones_like(diff)), int(both.sum()), interval(both)


def plot(out, curves, data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    vmax = max(rr[-1]["step"] for rr in curves.values())
    for (arm, seed), rr in sorted(curves.items()):
        style = dict(
            color=("#1354A5", "#CC561A", "#08775A", "#813FA2")[ARMS.index(arm)],
            ls="-" if seed == 1000 else "--",
            label=f"{arm}-{seed}",
            lw=1.65,
        )
        x = [r["step"] for r in rr]
        sizes = np.array([r["count"] for r in rr])
        for ax, key in zip(axes.flat, ("loss", "action", "jepa", "clip")):
            v = np.array([r[key] for r in rr])

            def smooth(t):
                c = np.cumsum(t)
                c[8:] -= c[:-8].copy()
                return c

            y = smooth(v * sizes) / smooth(sizes)
            ax.plot(x, y, marker="." if len(x) < 3 else None, **style)
        for j in PANELS["eval"]:
            if ("eval", j, arm, seed) in data:
                break
        else:
            continue
        panels = [
            (j, data["eval", j, arm, seed][0]["metrics"])
            for j in PANELS["eval"]
            if ("eval", j, arm, seed) in data
        ]
        for ax, k in zip(axes[2], ("successes", "peak")):
            ax.plot(
                [j for j, m in panels],
                [m[k] * (100 if k == "peak" else 1) for j, m in panels],
                marker="o",
                **style,
            )
    for i, (ax, title) in enumerate(
        zip(
            axes.flat,
            (
                "Joint loss",
                "Masked action loss",
                "One-step latent MSE",
                "Clip fraction",
                "Fixed success (%)",
                "Mean peak coverage (%)",
            ),
        )
    ):
        ax.set_title(title, loc="left")
        ax.grid(alpha=0.18)
        ax.set_xlabel("Optimizer step")
        ax.set_xlim(0, max(50, 1.03 * vmax) if i < 4 else 40500)
        if i == 3:
            ax.set_ylim(-0.015, 1.015)
        if i >= 4:
            ax.set_ylim(-2, 102)
            if not ax.lines:
                ax.text(
                    0.5,
                    0.5,
                    "First evaluation at 5,000 steps",
                    ha="center",
                    transform=ax.transAxes,
                    color="#687488",
                )
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle(
        "PushT    /    Parallel regression    ·    MLP J1–J2    ·    Transformer J3–J4",
        fontsize=15,
    )
    fig.savefig(out / "curves.png", dpi=140)
    plt.close(fig)


def render(root, out, code):
    specs = accept(root, code)
    curves, data, streams, starts, sources = {}, {}, {}, {}, {}
    training = []
    durable = live = 0
    epochs = {math.ceil(i * 25650 / 32) for i in range(1, 50)}
    stops = sorted(epochs | set(range(50, 40001, 50)) | {2, 10})
    done = (root / "complete.json").is_file()
    for arm, seed in JOBS:
        name = f"{arm}-{seed}"
        d = root / "vision" / name
        if not (d / "status.json").is_file():
            continue
        spec = specs[name]
        assert read(d / "spec.json") == spec
        state = read(d / "status.json")
        saved = state["checkpoint"]
        rr = read(d / "curve.json")
        finite(rr)
        assert saved in (epochs | set(PANELS["eval"]) | {0})
        assert [r["step"] for r in rr] == stops[: len(rr)]
        step = 0
        for r in rr:
            assert (
                r["step"] == step + r["count"]
                and r["seconds"] > 0
                and r["peak_MiB"] > 0
            )
            step = r["step"]
            assert 0 <= r["clip"] <= 1 and abs(r["sadl"] - 0.01 * r["sadl_raw"]) < 1e-5
            objective = (
                r["action"]
                + r["jepa"]
                + 0.25 * r["direct"]
                + 0.05 * r["recursive"]
                + 0.015 * r["sig"]
                + r["sadl"]
            )
            assert math.isclose(r["loss"], objective, abs_tol=2e-5, rel_tol=1e-5)
            assert streams.setdefault((seed, step), r["stream"]) == r["stream"]
        assert 0 <= saved <= step <= 40000
        if done:
            progress = read(d / "progress.json")
            assert (
                saved == step == progress["step"] == 40000
                and state["phase"] == "complete"
            )
            assert progress["stream"] == rr[-1]["stream"] and progress["code"] == code
            assert progress["sha"] == read(d / "verified-40000.json")["sha"]
        if not rr:
            continue
        curves[arm, seed] = rr
        live += step
        durable += saved
        recent = rr[-8:]
        n = sum(r["count"] for r in recent)

        def avg(k):
            return sum(r[k] * r["count"] for r in recent) / n

        warm = [r for r in recent if r["step"] - r["count"] >= 10]
        sec = (
            sum(r["seconds"] for r in warm) / sum(r["count"] for r in warm)
            if warm
            else None
        )
        training.append(
            [
                name,
                step,
                saved,
                f"{step * 32 / 25650:.3f}",
                *(f"{avg(k):.5f}" for k in ("loss", "action", "jepa")),
                f"{avg('grad'):.2f}",
                f"{avg('clip'):.1%}",
                f"{sec:.3f}" if sec else "—",
                f"{max(r['peak_MiB'] for r in rr) / 1024:.2f}",
            ]
        )
        for tag, items in PANELS.items():
            for j in items:
                if j > saved:
                    continue
                result = panel(d, spec, tag, j, starts, sources)
                if result is not None:
                    data[tag, j, arm, seed] = result
    lines = [
        "# PushT · Joint adaptation and action regression",
        "",
        "[Study protocol](README.md) · [E/F reference](../vision_full/PROGRESS.md)",
        "",
        f"Verified {durable}/320000 checkpointed updates and {len(data) * 100}/8000 closed-loop episodes.",
        "",
        f"Observed {live} formal updates including unsaved work. All eight startup and restore checks passed. Rehearsal updates are excluded.",
    ]
    if done:
        assert read(root / "complete.json") == dict(
            code=code, steps=320000, episodes=8000, fits=8
        )
        assert durable == 320000 and len(data) == 80
        lines += ["", "All eight fits and panels verified."]
    lines += [
        "",
        "## Training",
        "",
        "J1 and J2 use an MLP. J3 and J4 use a parallel Transformer. J1 and J3 use LoRA. J2 and J4 adapt the full backbone. A dash indicates insufficient timing samples.",
        "",
        "The trailing eight intervals are weighted by update count. Timing omits the first ten updates, evaluation and checkpoint I/O. Peak allocated memory is the maximum over reported training intervals. Saved steps may trail the live curves.",
    ]
    table(
        lines,
        [
            "Fit",
            "Step",
            "Saved",
            "Passes",
            "Joint",
            "Action",
            "JEPA",
            "Grad",
            "Clip",
            "s/batch",
            "GiB",
        ],
        training,
    )
    if curves:
        plot(out, curves, data)
        lines += ["", "![Loss and closed-loop curves](curves.png)"]
    if not data:
        lines += [
            "",
            "The first fixed panel requires 5,000 updates and 100 completed episodes. No closed-loop estimate yet.",
        ]
    for tag, items in PANELS.items():
        rows, contrasts, forecasts = [], [], []
        for j in items:
            for a, s in JOBS:
                if (tag, j, a, s) not in data:
                    continue
                d, p = data[tag, j, a, s]
                m = d["metrics"]
                reach = m["reach90"]
                rows.append(
                    [
                        f"{a}-{s}",
                        j,
                        m["successes"],
                        f"{m['peak']:.1%}",
                        reach,
                        f"{m['successes'] / reach:.1%}" if reach else "—",
                        m["stall24"],
                        m["slip"],
                    ]
                )
                for h in (1, 4, 8, 16):
                    w = p["predictions"][str(h)]
                    forecasts.append(
                        [
                            f"{a}-{s}",
                            j,
                            h * 5,
                            w["count"],
                            *(
                                f"{w[k]:.5g}"
                                for k in (
                                    "persistence",
                                    "recursive",
                                    "recursive_shuffled",
                                    "direct",
                                    "direct_shuffled",
                                )
                            ),
                            *(
                                f"{p[t]['rank']:.2f} / {p[t]['energy']:.4g}"
                                for t in ("H", "Z")
                            ),
                        ]
                    )
            for a, b in (("J3", "J1"), ("J4", "J2"), ("J2", "J1"), ("J4", "J3")):
                if all((tag, j, t, s) in data for t in (a, b) for s in SEEDS):
                    contrasts.append([j, f"{a} − {b}", *paired(data, tag, j, a, b)])
        if not rows:
            continue
        lines += [
            "",
            "## "
            + (
                "Fixed starts"
                if tag == "eval"
                else "Reserved starts used in prior studies"
            ),
            "",
            "Each row has 100 scenes. Conversion conditions on reaching 90% overlap. Success requires peak overlap above 95%.",
        ]
        table(
            lines,
            [
                "Fit",
                "Step",
                "Wins",
                "Mean peak",
                "Reached 90%",
                "Conversion",
                "Stall 24",
                "Slip",
            ],
            rows,
        )
        if contrasts:
            lines += [
                "",
                "Differences in percentage points with 95% paired bootstrap intervals over starts. Both training seeds stay together. The common-reach subset is descriptive.",
            ]
            table(
                lines,
                ["Step", "Contrast", "Success Δ", "Both reached 90%", "Conversion Δ"],
                contrasts,
            )
        lines += [
            "",
            "### Archived action forecasts",
            "",
            "Latent MSE on common action sequences. H and Z show reset entropy rank and centered energy. Changing representation scales limit cross-model MSE comparisons.",
        ]
        table(
            lines,
            [
                "Fit",
                "Step",
                "Horizon",
                "N",
                "Persistence",
                "Recursive",
                "Recursive shuffled",
                "Direct",
                "Direct shuffled",
                "H rank / energy",
                "Z rank / energy",
            ],
            forecasts,
        )
    (out / "PROGRESS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    assert __debug__
    render(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
