"""Publish verified aggregates. Only small metadata files are needed on the controller."""

import sys
from pathlib import Path

import numpy as np

from checks import agree, verify_report
from protocol import (
    ARMS,
    FIXED,
    RESERVED,
    NAMES,
    SEEDS,
    STAGES,
    START_SHA,
    PARENT,
    expected_spec,
    read,
    sha,
    reference_rows,
    validate_streams,
    stage_receipt,
    full_receipt,
    verify_anchors,
)


def inspect(fresh, code):
    root = fresh / "readouts1"
    curves, panels, done = {}, {}, []
    if not (root / "predecessor.json").exists():
        assert not root.exists()
        return curves, panels, done, False
    verify_anchors(fresh)
    parent = sha(fresh / "rl6/complete.json")
    prior = read(fresh / "rl6/complete.json")
    assert prior["strict_pairs"] and prior["code"] == PARENT and prior["evaluations"] == 6000
    assert prior["stages"]==["B","C","D"]
    assert prior["archives"] == 1152 and prior["train_episodes"] == 36864
    assert read(root / "predecessor.json") == dict(code=code, parent=parent, audit=True)
    for stage in STAGES:
        marker = root / (stage + ".json")
        if marker.is_file():
            assert stage == STAGES[len(done)] and read(marker) == stage_receipt(code, stage, parent)
            done.append(stage)
    for seed in SEEDS:
        ref = reference_rows(fresh, seed)
        for arm in ARMS:
            name = f"{arm}-{seed}"
            d = root / name
            if not (d / "spec.json").exists():
                assert f"fit{seed}" not in done
                continue
            spec = expected_spec(fresh, code, arm, seed)
            assert spec == read(d / "spec.json") and spec["initial"] == START_SHA
            rows = read(d / "curve.json") if (d / "curve.json").is_file() else []
            validate_streams(rows, ref)
            st = read(d / "status.json") if (d / "status.json").exists() else {}
            durable = st.get("checkpoint", 0)
            if durable:
                assert st.get("model") == arm and st["seed"] == seed
                assert 2 <= durable <= st["step"] <= 40000
                replay = read(d / "restart.json")
                assert replay["initial"] == START_SHA and replay["replayed"] and replay["step"] == 2
                assert all(
                    len(bytes.fromhex(replay[k])) == 32 for k in ("model", "optimizer", "draws")
                )
                rows = [x for x in rows if x["step"] <= durable]
                assert rows[-1]["step"] == durable
                curves[name] = rows
            for tag, points in (("eval", FIXED), ("new", RESERVED)):
                if tag == "new" and len(done) < 2:
                    assert not any(d.glob("new-*.json"))
                    continue
                anchor = read(fresh / f"rl4/g95/SFT-{seed}/{tag}-40000.json")
                seen = []
                for j in points:
                    path = d / f"{tag}-{j:05}.json"
                    if not path.exists():
                        continue
                    assert j == points[len(seen)] and j <= durable
                    result = read(path)
                    assert result["spec"] == spec
                    verify_report(result, j, tag, False)
                    agree(result, anchor)
                    if tag == "new":
                        assert panels[("eval", j, seed, arm)]["sha"] == result["sha"]
                    panels[(tag, j, seed, arm)] = result
                    seen.append(j)
            if f"fit{seed}" in done:
                assert durable == 40000 and len(rows) == 850
                scores = {str(k): panels[("eval", k, seed, arm)]["summary"] for k in FIXED}
                assert read(d / "complete.json") == dict(
                    spec=spec,
                    stream=ref[-1]["stream"],
                    step=40000,
                    sha=panels[("eval", 40000, seed, arm)]["sha"],
                    scores=scores,
                )
            if f"test{seed}" in done:
                results = {str(j): panels[("new", j, seed, arm)]["metrics"] for j in RESERVED}
                assert read(d / "reserved.json") == dict(spec=spec, results=results)
    complete = (root / "complete.json").is_file()
    if complete:
        assert tuple(done) == STAGES and len(panels) == 80 and len(curves) == 8
        assert read(root / "complete.json") == full_receipt(code, parent)
    return curves, panels, done, complete


def contrast(pairs):
    # One draw per physical start. All matched arms and training seeds stay together.
    delta = []
    for x, y in pairs:
        agree(x, y)
        a, b = x["rows"], y["rows"]
        delta.append(
            [
                [int(u["success"]) - int(v["success"]), u["coverage"] - v["coverage"]]
                for u, v in zip(a, b, strict=True)
            ]
        )
    delta = np.mean(delta, axis=0) * 100
    ix = np.random.default_rng(7804).integers(0, 100, (5000, 100))
    q = np.percentile(delta[ix].mean(1), [2.5, 97.5], axis=0)
    return [f"{m:+.1f} [{l:+.1f}, {h:+.1f}]" for m, l, h in zip(delta.mean(0), *q)]


def paired_wins(a, b):
    agree(a, b)
    pairs = [
        (int(x["success"]), int(y["success"])) for x, y in zip(a["rows"], b["rows"], strict=True)
    ]
    return "/".join(str(pairs.count(x)) for x in [(1, 1), (0, 1), (1, 0)])


def plot(curves, panels, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = dict(A="#5b6479", B="#096aba", C="#078767", D="#cc590d")
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), dpi=150, layout="constrained")
    for (i, j), ax in np.ndenumerate(axs):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_xlabel("Optimizer updates (thousands)")
        ax.set_xlim(0, 40.5)
        ax.set_title(
            [
                ["Flow loss by update", "Gradient clipping (%)"],
                ["Fixed starts · success (%)", "Fixed starts · mean peak coverage (%)"],
            ][i][j],
            loc="left",
            fontweight="bold",
            fontsize=11,
        )
        if i or j:
            ax.set_ylim(-1, 101)
    for name, rows in curves.items():
        arm, seed = name.split("-")
        style = dict(color=colors[arm], linestyle="-" if seed == "1000" else "--", lw=1.55)
        bins = {}
        for r in rows:
            bins.setdefault((r["step"] - 1) // 250, []).append(r)
        for j, key in enumerate(("loss", "clip")):
            x = [rr[-1]["step"] / 1000 for rr in bins.values()]
            y = [
                np.average([r[key] for r in rr], weights=[r["count"] for r in rr])
                for rr in bins.values()
            ]
            axs[0, j].plot(
                x, np.asarray(y) * (100 if j else 1), **style, marker="." if len(x) < 3 else None
            )
        fixed = [
            (k / 1000, panels[("eval", k, int(seed), arm)]["metrics"])
            for k in FIXED
            if ("eval", k, int(seed), arm) in panels
        ]
        if fixed:
            for j, key in enumerate(("successes", "peak")):
                axs[1, j].plot(
                    [k for k, m in fixed],
                    [m[key] * (100 if j else 1) for k, m in fixed],
                    marker="o",
                    markersize=4,
                    **style,
                )
    if not panels:
        for ax in axs[1]:
            ax.text(
                0.5,
                0.5,
                "First evaluation at 5k",
                ha="center",
                transform=ax.transAxes,
                color="#5b6479",
            )
    keys = ["A  Direct + layers", "B  H", "C  H + Z", "D  Layers"]
    handles = [Line2D([], [], color=colors[k[0]], label=k, lw=2.5) for k in keys]
    handles += [
        Line2D([], [], color="black", ls=s, label=f"Seed {i}") for i, s in zip(SEEDS, ("-", "--"))
    ]
    fig.suptitle(
        "PushT  /  Frozen Hybrid and vision tower     •     Paired SFT",
        fontweight="bold",
        fontsize=15,
    )
    fig.legend(handles=handles, ncol=6, loc="outside lower center", frameon=False)
    fig.savefig(out / "readouts.png", facecolor="white")
    plt.close(fig)


def report(fresh, out, code):
    curves, panels, done, complete = inspect(fresh, code)
    count = sum(rr[-1]["step"] for rr in curves.values())
    lines = [
        "# PushT · What does the action expert need?",
        "",
        f"Verified {count}/320000 SFT updates and {100 * len(panels)}/8000 closed-loop episodes.",
        "",
        "[Protocol and controls](README.md) · Frozen visual tower and Hybrid · Two training seeds",
        "",
        "A uses direct visual features plus layer outputs. B uses final H. "
        "C uses H and current Z. D uses only layer outputs.",
        "",
    ]
    if complete:
        lines += ["All stages verified. Independent archive audit is reported separately.", ""]
    elif not (fresh / "readouts1/predecessor.json").exists():
        lines += [
            "Queued after [B, C and D flow updates](../rl/dense/flow_updates/PROGRESS.md) and independent verification of their archives.",
            "",
            "No formal SFT results yet. Local interface tests are excluded from all counts.",
            "",
        ]
    else:
        lines += ["Completed stages are " + (", ".join(done) if done else "pending") + ".", ""]
    if curves:
        plot(curves, panels, out)
        lines += [
            "![Training loss, clipping, success and coverage](readouts.png)",
            "",
            "Training curves use 250-update bins weighted by update count. "
            "The table reports up to 500 recent updates through the durable checkpoint. "
            "Throughput excludes evaluation and checkpoint writes.",
            "",
        ]
    lines += [
        "| Arm | Seed | Checkpoint / 40k | Loss | Clip | ms/update | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        arm, seed = name.split("-")
        rows = curves.get(name, [])
        if not rows:
            lines.append(f"| {arm} | {seed} | 0 | — | — | — | — |")
            continue
        n = rows[-1]["step"]
        tail = [r for r in rows if r["step"] > n - 500]
        weights = [min(r["count"], r["step"] - n + 500) for r in tail]

        def mean(key):
            return np.average([r[key] for r in tail], weights=weights)

        ms = 1000 * sum(r["seconds"] for r in tail) / sum(r["count"] for r in tail)
        peak = max(r["peak_MiB"] for r in rows) / 1024
        lines.append(
            f"| {arm} | {seed} | {n} | {mean('loss'):.5f} | {100 * mean('clip'):.1f}% | {ms:.1f} | {peak:.2f} |"
        )
    for tag, points in (("eval", FIXED), ("new", RESERVED)):
        if not any(k[0] == tag for k in panels):
            continue
        lines += [
            "",
            "## " + ("Fixed starts" if tag == "eval" else "Reserved starts"),
            "",
            "Each row covers 100 starts. Peak and final coverage are episode means. "
            "Wins vs A show kept, lost and gained successes. A dash indicates a pending comparison.",
            "",
            "| Step | Seed | Arm | Success | Peak | Final | Won / ≥90% | Stall / eligible | Slips | Wins vs A |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for j in points:
            for s in SEEDS:
                a = panels.get((tag, j, s, "A"))
                for arm in ARMS:
                    x = panels.get((tag, j, s, arm))
                    if not x:
                        continue
                    m = x["metrics"]
                    win = paired_wins(x, a) if a and arm != "A" else "—"
                    final = np.mean([v["final"] for v in x["rows"]])
                    lines.append(
                        f"| {j} | {s} | {arm} | {m['successes']}% | {100 * m['peak']:.1f}% | "
                        f"{100 * final:.1f}% | {m['successes']}/{m['reach90']} | "
                        f"{m['stall24']}/{m['opportunity']} | {m['slip']} | {win} |"
                    )
        for j in RESERVED:
            if not all((tag, j, s, a) in panels for s in SEEDS for a in ARMS):
                continue
            lines += [
                "",
                f"### Paired differences at {j} updates",
                "",
                "| Contrast | Success Δ pp [95%] | Peak coverage Δ pp [95%] |",
                "|---|---:|---:|",
            ]
            for a, b in ("BA", "CA", "CB", "DA", "BD", "CD"):
                d, c = contrast([(panels[tag, j, s, a], panels[tag, j, s, b]) for s in SEEDS])
                lines.append(f"| {a} − {b} | {d} | {c} |")
            lines += [
                "",
                "Intervals resample 100 starts, keeping both training seeds together. "
                "They do not capture uncertainty across new training seeds.",
            ]
    lines += [
        "",
        "All comparisons use the same initial scene and full flow noise stream for each start. "
        "SFT predicts 50 actions, executes eight and replans. Success requires coverage above 95%.",
        "",
        "Reserved scenes were used in prior studies. Only the current experiment holds them back.",
        "",
    ]
    (out / "PROGRESS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    assert __debug__
    report(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
