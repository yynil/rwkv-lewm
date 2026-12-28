"""Public aggregates for the Full MHA baseline. Keep individual starts private."""
import json
import math
from pathlib import Path
import statistics as stats
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from receipts import CONDITIONS, SEEDS, check_test, read, ready


def scores(folder):
    result = {}
    for stage in ("sft", "rl"):
        for cond in CONDITIONS:
            label = stage + "_" + cond
            counts = {}
            for seed in SEEDS:
                p = folder / str(seed) / f"test-{stage}-{cond}.json"
                if p.exists():
                    counts[str(seed)] = check_test(read(p))
            result[label] = rec = dict(success_percent=counts)
            if len(counts) == len(SEEDS):
                rec.update(mean=stats.mean(counts.values()), sd=stats.stdev(counts.values()))
                if label == "sft_clean":
                    rec["gap_to_external_pp"] = rec["mean"] - 68
    return result


def report(folder, dest):
    dest.mkdir(parents=True, exist_ok=True)
    results = scores(folder)
    summary = dict(all_receipts=ready(folder, weights=False), closed_loop=results, seeds={})
    lines = ["# PushT · Full causal multi-head attention", "",
             "[Protocol](../../experiments/smol_full/README.md) · [Aggregates](summary.json) · [Hybrid](../pusht-smol-d/README.md)", "",
             "## Simulator success", "",
             "Primary endpoint: clean SFT success over 100 fixed starts per seed. "
             "[SmolVLA with vision adaptation](https://arxiv.org/html/2612.05650v1#S4.SS3) reports 68 ± 5% at 20k steps. "
             "Our simulator pretraining and action horizons differ. PPO adds online training. "
             "Means and sample SD require all four seeds. Dashes indicate pending tests.", "",
             "| Stage | Condition | 1000 | 2000 | 3000 | 4000 | Mean ± SD (%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for key, r in results.items():
        stage, cond = key.split("_")
        cols = [str(r["success_percent"].get(str(s), "—")) for s in SEEDS]
        avg = f"{r['mean']:.2f} ± {r['sd']:.2f}" if "mean" in r else "—"
        lines.append("| " + " | ".join(["SFT" if stage == "sft" else "PPO", cond, *cols, avg]) + " |")
    lines += ["", "## Training", "", "Metrics use up to ten recent committed updates at the current sequence length.", "",
              "| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(4, 2, figsize=(12, 13), layout="constrained")
    titles = ["World loss", "One-step train MSE", "64-step train MSE", "Gradient before clipping",
              "Validation · observed / persistence", "Validation · free rollout / static",
              "Flow SFT loss", "PPO training success (%)"]
    table = []
    for i, seed in enumerate(SEEDS):
        d = folder / str(seed)
        color = f"C{i}"
        def log(stage):
            p = d / (stage + ".json")
            return read(p) if p.exists() else dict(step=0, rows=[])
        world, sft, rl = map(log, ("world", "sft", "rl"))
        rows = world["rows"]
        n = world["step"]
        rec = summary["seeds"][str(seed)] = dict(world=n, sft=sft["step"], ppo=rl["step"], validation=[])
        if not n:
            continue
        assert world["spec"]["layout"] == "FFFFFFFF" and world["spec"]["seed"] == seed
        assert [v["step"] for v in rows] == list(range(1, n+1))
        assert all(math.isfinite(x) for v in rows for x in v.values() if isinstance(x, float))
        last = rows[-1]
        group = [v for v in rows[-10:] if v["length"] == last["length"]]
        fields = ("loss pred ar4 ar8 ar16 ar32 ar64 persistence H_energy Z_energy grad "
                  "active_visual visual_grad patch_grad top_grad boundary_grad seconds").split()
        a = {k:stats.mean(v[k] for v in group) for k in fields}
        a.update(clip=stats.mean(v["grad"] > 1 for v in group), peak=max(v["peak_MiB"] for v in group))
        rec.update(epoch=last["epoch"], length=last["length"], recent=a,
                   first_update_changed_visual=rows[0]["changed_visual"])
        lines.append(f"| {seed} | {n} | {last['epoch']} | {last['length']} | {a['loss']:.5f} | {a['pred']:.5f} | "
                     f"{a['ar64']:.5f} | {a['clip']:.0%} | {a['seconds']:.2f} | {a['peak']:.0f} | {sft['step']} | {rl['step']} |")
        for ax, k in zip(axes.flat, ("loss", "pred", "ar64", "grad")):
            ax.plot([r["step"] for r in rows], [r[k] for r in rows], ".-", color=color, label=str(seed))
        for epoch in range(1, 11):
            if not (d / f"val-{epoch:02}-cal.json").exists():
                break
            for bn in ("raw", "cal"):
                val = read(d / f"val-{epoch:02}-{bn}.json")
                assert val["n"] == 56832
                for k in ("H", "Z"):
                    val[k].pop("eigenvalues", None)
                rec["validation"].append(val)
        for v in rec["validation"][-2:]:
            vals = [v["errors"][k]["mean"] for k in ("observed", "persistence", "shuffled", "free", "static")]
            vals += [v[k]["erank_cov"] for k in ("H", "Z")]
            table.append(f"| {seed} | {v['epoch']} | {v['bn']} | " + " | ".join(f"{a:.5f}" for a in vals) + " |")
        for ax, num, den in ((axes[2,0],"observed","persistence"), (axes[2,1],"free","static")):
            for bn, style in (("cal", ".-"), ("raw", ".--")):
                vals = [v["errors"] for v in rec["validation"] if v["bn"] == bn]
                ax.plot(range(1, len(vals)+1), [v[num]["mean"]/v[den]["mean"] if v[den]["mean"] else math.nan
                                                for v in vals], style, color=color)
        for ax, stage, x, y, scale in ((axes[3,0],sft,"step","loss",1), (axes[3,1],rl,"iter","rate",100)):
            ax.plot([r[x] for r in stage["rows"]], [r[y]*scale for r in stage["rows"]], ".-", color=color)
    for i, ax in enumerate(axes.flat):
        ax.set_title(titles[i])
        ax.set_xlabel((["World update"]*4 + ["Epoch"]*2 + ["SFT step", "PPO iteration"])[i])
        ax.grid(alpha=.2)
        if i in (4,5):
            ax.axhline(1, color="gray", lw=1)
    if axes[0,0].lines:
        axes[0,0].legend()
    fig.suptitle("PushT   /   Full MHA  ·  JEPA + SADL + INTACT  ·  trainable SmolVLA vision", weight="bold")
    fig.savefig(dest / "curves.png", dpi=135)
    plt.close(fig)
    lines += ["", "![Training and validation curves](curves.png)", "",
              "Validation uses all 111 held-out trajectories of 512 transitions. Dashed curves use raw BN. "
              "Solid curves use BN recalibrated on training data. Values below one beat the corresponding baseline.", ""]
    if table:
        lines += ["| Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|", *table]
    (dest / "README.md").write_text("\n".join(lines).rstrip()+"\n")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
