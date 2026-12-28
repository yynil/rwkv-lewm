"""Aggregate only approved numeric fields. Never publish individual rollouts."""

import statistics as st
import sys
from pathlib import Path
from protocol import put, read, cases, select, ARMS, SEEDS, SCREEN, TEST


def metrics(d, stage, fields):
    path = d / (stage + ".json")
    if not path.exists():
        return []
    log = read(path)
    rows = [{k: r[k] for k in fields.split()} for r in log["rows"]]
    assert all(type(x) in (float, int) for r in rows for x in r.values())
    assert rows[-1]["step" if stage == "sft" else "iter"] == log["step"]
    return rows


def group(rates):
    return dict(mean=st.mean(rates), sample_sd=round(st.stdev(rates), 4))


def paired(root, a, b, stage, base):
    # Each training seed gets equal weight. Starts are repeated across policies.
    deltas = []
    wins = losses = 0
    for s in SEEDS:
        lhs = read(root / a / str(s) / f"test-{stage}.json")["rows"]
        rhs = read(root / b / str(s) / f"test-{base}.json")["rows"]
        diff = [int(l["success"]) - int(r["success"]) for l, r in zip(lhs, rhs, strict=True)]
        wins += diff.count(1)
        losses += diff.count(-1)
        deltas.append(sum(diff))
    return dict(**group(deltas), by_seed=deltas, gained=wins, lost=losses)


def aggregate(home):
    root = home / "runs"
    cpu = read(home / "logs/cpu.json")
    gpu = home / "logs/cuda.json"
    if gpu.exists():
        assert read(gpu)["code"] == cpu["code"]
    queue = read(home / "logs/queue.json")["stage"]
    if queue.startswith("worker failure"):
        queue = "worker failure"
    assert queue in (
        "waiting for idle RTX 4090",
        "waiting for cap16 release",
        "check",
        "sft",
        "rl",
        "complete",
        "worker failure",
    )
    runs = []
    result = dict(
        stage=queue,
        cuda_verified=gpu.exists(),
        sft_done=0,
        rl_done=0,
        interactions=0,
        selected=[],
        runs=runs,
        groups={},
    )
    if (root / "selection.json").exists():
        sel = read(root / "selection.json")
        assert sel["paired"] and sel["selected"] == select(root)["selected"]
        result["selected"] = sel["selected"]
    for a in ARMS:
        per = []
        for s in SEEDS:
            d = root / a / str(s)
            row = dict(
                arm=a,
                seed=s,
                sft=metrics(d, "sft", "step loss grad lr steps_s peak_MiB"),
                rl=metrics(
                    d,
                    "rl",
                    "iter total policy_loss value_loss bc kl_sft actor_grad critic_grad clip seconds peak_MiB",
                ),
            )
            if row["rl"]:
                assert a in result["selected"]
                result["interactions"] += row["rl"][-1]["total"]
            row["dev32"] = [
                dict(iter=i, hits=cases(d / f"dev-{i}.json", list(range(81000, 81032))))
                for i in range(16, 97, 16)
                if (d / f"dev-{i}.json").exists()
            ]
            for panel, name, ids in [
                ("screen", "screen", SCREEN),
                ("test-sft", "after_sft", TEST),
                ("test-rl", "after_rl", TEST),
            ]:
                path = d / (panel + ".json")
                if path.exists():
                    row[name] = cases(path, ids)
                    row[name + "_coverage"] = round(
                        st.mean(float(v["coverage"]) for v in read(path)["rows"]), 5
                    )
            for tag in ["sft", "rl"]:
                if (d / (tag + "-done.json")).exists():
                    assert row["after_" + tag] == read(d / (tag + "-done.json"))["hits"]
                    result[tag + "_done"] += 1
            runs.append(row)
            per.append(row)
        g = result["groups"][a] = dict(trainable=cpu["rows"][a]["parameters"])
        for k in ("screen", "after_sft", "after_rl"):
            if all(k in row for row in per):
                g[k] = group([row[k] for row in per])
        if "after_rl" in g:
            g["rl_minus_sft"] = paired(root, a, a, "rl", "sft")
    for a, b in ["BA", "CA", "DA", "EA", "FA", "CB", "DC", "EC", "FD"]:
        if all("after_sft" in result["groups"][k] for k in (a, b)):
            result["groups"][a]["sft_minus_" + b] = paired(root, a, b, "sft", "sft")
    if (root / "complete.json").exists():
        assert result["interactions"] == read(root / "complete.json")["interactions"]
        assert result["sft_done"] == 24 and result["rl_done"] == 8
        result["stage"] = "complete"
    return result


def plot(out, r):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    colors = ["#505868", "#006dc0", "#008065", "#d26500", "#9a47b2", "#bb254c"]
    labels = [
        "SFT flow loss",
        "SFT gradient norm before clipping",
        "Fixed 100 starts · success (%)",
        "Monitoring only · 32 starts · success (%)",
    ]
    for axis, title in zip(ax.flat, labels):
        axis.set_title(title, loc="left", size=11, weight="bold")
        axis.grid(True, alpha=0.17)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in ax[0]:
        axis.set_xlabel("SFT step")
    ax[1, 1].set_xlabel("PPO update")
    ax[1, 0].set_xticks(range(6), ARMS)
    for axis in ax[1]:
        axis.set_ylim(-2, 102)
    ax[1, 0].axhline(68, color="gray", ls=":", lw=1)
    for i, a in enumerate(ARMS):
        c = colors[i]
        rows = [row for row in r["runs"] if row["arm"] == a]
        for j, row in enumerate(rows):
            for axis, k in zip(ax[0], ["loss", "grad"]):
                axis.plot(
                    [v["step"] for v in row["sft"]],
                    [v[k] for v in row["sft"]],
                    color=c,
                    alpha=0.48,
                    lw=1.3,
                    marker=".",
                    ms=3,
                )
            for k, x, m in [("after_sft", -0.14, "o"), ("after_rl", 0.14, "^")]:
                if k in row:
                    ax[1, 0].scatter(i + x + (j - 1.5) * 0.05, row[k], c=c, marker=m, s=30)
            ax[1, 1].plot(
                [v["iter"] for v in row["dev32"]],
                [100 * v["hits"] / 32 for v in row["dev32"]],
                color=c,
                lw=1.3,
                alpha=0.65,
                marker=".",
            )
    for axis in ax.flat:
        if not axis.collections and not any(
            len(l.get_xdata()) and l.get_linestyle() != ":" for l in axis.lines
        ):
            axis.text(
                0.5,
                0.55,
                "Awaiting measurements",
                transform=axis.transAxes,
                ha="center",
                color="#666666",
            )
    ax[1, 0].set_xlabel("Circles = SFT     Triangles = PPO     Dotted = 68% reference")
    ax[0, 1].legend(
        handles=[Line2D([], [], lw=3, color=c, label=a) for a, c in zip(ARMS, colors)],
        ncol=6,
        fontsize=8,
        loc="upper right",
    )
    fig.suptitle(
        "PushT   /   Hybrid 3:1   /   V3     •     One trace or point per training seed",
        weight="bold",
    )
    fig.savefig(out / "curves.tmp", format="png", dpi=140)
    (out / "curves.tmp").replace(out / "curves.png")
    plt.close(fig)


def report(home, out):
    r = aggregate(home)
    out.mkdir(exist_ok=True, parents=True)
    put(out / "summary.json", r)
    lines = [
        "# PushT · Hybrid 3∶1 · V3",
        "",
        "[Protocol and code](../../experiments/pusht_rl_v3/README.md) · [Numerical results](summary.json) · [V2](../pusht-flow-v2/README.md)",
        "",
        f"Queue status **{r['stage']}**. CPU checks passed. CUDA acceptance {'passed' if r['cuda_verified'] else 'pending'}.",
        f"Completed **{r['sft_done']}/24 SFT** and **{r['rl_done']}/8 direct PPO** runs with {r['interactions']:,} checkpointed training actions from PPO.",
        "",
        "Select the top two arms using 100 separate screening starts per seed after all SFT evaluations. The fixed 100 test starts and the 32 monitoring starts never enter selection.",
        "Selected arms are " + (", ".join(r["selected"]) or "pending") + ".",
        "",
        "Success requires overlap above 95% within 300 actions. Values below show the mean and sample SD in percentage points across four training seeds. A dash marks missing or incomplete results. The 68% [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4) comes from a different training budget. We share a pretrained backbone and use RGB-derived geometry.",
        "",
        "| Arm | Trainable in SFT | Screen | SFT test | PPO test | PPO − SFT (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a, g in r["groups"].items():

        def fmt(k):
            return f"{g[k]['mean']:.2f} ± {g[k]['sample_sd']:.2f}" if k in g else "—"

        lines.append(
            f"| {a} | {g['trainable']:,} | "
            + " | ".join(fmt(k) for k in ("screen", "after_sft", "after_rl", "rl_minus_sft"))
            + " |"
        )
    if any(row["sft"] for row in r["runs"]):
        plot(out, r)
        lines += [
            "",
            "![Learning curves and closed-loop success](curves.png)",
            "",
            "| Arm | Seed | SFT step | Screen /100 | SFT /100 | PPO update | PPO actions | PPO /100 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in r["runs"]:
            if not row["sft"]:
                continue
            last = row["rl"][-1] if row["rl"] else {}
            lines.append(
                "| "
                + " | ".join(
                    map(
                        str,
                        [
                            row["arm"],
                            row["seed"],
                            row["sft"][-1]["step"],
                            row.get("screen", "—"),
                            row.get("after_sft", "—"),
                            last.get("iter", "—"),
                            last.get("total", "—"),
                            row.get("after_rl", "—"),
                        ],
                    )
                )
                + " |"
            )
        lines += [
            "",
            "Paired differences, gains and losses on matched starts are in the numerical results. The same starts recur across seeds.",
        ]
    else:
        lines += ["", "Curves will appear after the first training checkpoint."]
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
