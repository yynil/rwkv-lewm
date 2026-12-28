"""Build public summaries from verified JSON mirrors, without private IDs or paths."""
from pathlib import Path
import json
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare256 import ARMS, SEEDS, audit, control, folders, read, speed, timings


def report(root, dest):
    runs, paired, complete = audit(root)
    paths = folders(root)
    dest.mkdir(parents=True, exist_ok=True)
    tests = control(paths)
    summary = dict(all_records=complete, paired_steps=paired, tests=tests, training={}, speed={})
    lines = ["# PushT · 256 px · Full vs 3:1 Hybrid", "",
             "[Experiment](../../experiments/smol256/README.md) · [Aggregate results](summary.json) · "
             "[512 Full](../pusht-smol-full/README.md) · [512 Hybrid](../pusht-smol-d/README.md)", "",
             "Both 512 px runs are paused before control evaluation. Missing scores are unavailable. "
             "The 256 px models start from the pretrained tower with fresh optimizer states.", "",
             "## Simulator success", "",
             "Primary endpoint is clean SFT at 20k updates. Each entry requires all four training seeds and "
             "100 identical starts per seed. Values give the mean and sample SD in percent. "
             "Differences are paired by seed and start and reported in percentage points.", "",
             "| Stage | Condition | Full 256 | Hybrid 256 | Hybrid − Full | Full 256 − 512 | Hybrid 256 − 512 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for label, data in tests.items():
        stage, condition = label.split("_")
        row = ["SFT" if stage == "sft" else "PPO", condition]
        for k in ("full256", "hybrid256", "hybrid256-full256", "full256-full512", "hybrid256-hybrid512"):
            d = data[k]
            suffix = "_pp" if "-" in k else ""
            a, b = "mean"+suffix, "sd"+suffix
            row.append(f"{d[a]:.2f} ± {d[b]:.2f}" if a in d else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Training", "", "World metrics average up to ten latest committed batches at the current length. "
              "The two architectures may be at different steps. Paired counts refer to verified identical windows and anchors.", "",
              "| Model | Seed | World /264 | Paired | Epoch | Length | Loss | MSE | AR64 | Clip | SFT /20k | PPO /96 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    series = {}
    fields = "loss pred ar64 grad H_energy Z_energy visual_grad sadl persistence".split()
    for arm in ARMS:
        folder = paths[arm+"256"]
        series[arm] = []
        summary["training"][arm] = {}
        for seed in SEEDS:
            d = folder / str(seed)
            cfg, rows = runs[arm,seed]
            if not rows:
                continue
            series[arm].append(rows)
            current = rows[-1]
            group = [r for r in rows[-10:] if r["length"] == current["length"]]
            a = {k: st.mean(r[k] for r in group) for k in fields}
            a["clip"] = st.mean(r["grad"] > 1 for r in group)
            rec = dict(world=len(rows), epoch=current["epoch"], length=current["length"], recent=a,
                       first_changed=rows[0]["changed_visual"], validation=[])
            for name in ("sft", "rl"):
                file = d / (name + ".json")
                rec[name] = read(file)["step"] if file.exists() else 0
            for file in sorted(d.glob("val-*.json")):
                v = read(file)
                assert v["n"] == 56832
                for key in ("H","Z"):
                    v[key].pop("eigenvalues", None)
                rec["validation"].append(v)
            summary["training"][arm][seed] = rec
            lines.append(f"| {arm.title()} | {seed} | {len(rows)} | {paired[seed]['arms']} | {rec['epoch']} | "
                         f"{rec['length']} | {a['loss']:.5f} | {a['pred']:.5f} | {a['ar64']:.5f} | "
                         f"{a['clip']:.0%} | {rec['sft']} | {rec['rl']} |")
    lines += ["", "![Training curves](curves.png)", "", "## RTX 4090 timing", "",
              "Exclude the first update of each epoch. Update includes RGB loading and optimizer. "
              "Total includes the atomic checkpoint. Peak is allocated GPU memory. Validation is separate.", "",
              "| Model | Length | Batches | Update (s) | Save (s) | Total (s) | Frames/s | Peak MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        samples = []
        for seed in SEEDS:
            samples.extend(timings(paths[arm+"256"]/str(seed), *runs[arm,seed]))
        for length in (64,128,256):
            s = speed([x for x in samples if x["length"] == length])
            if s:
                summary["speed"][f"{arm}_{length}"] = s
                lines.append(f"| {arm.title()} | {length} | {s['n']} | {s['seconds']:.2f} | {s['commit_s']:.2f} | "
                             f"{s['total_s']:.2f} | {s['frames_s']:.1f} | {s['peak_MiB']:.0f} |")
    summary["resolution_speed"] = {}
    lines += ["", "## Matched 512 px timing", "",
              "Same model, training seed, step and window order. Values exclude saves for both sizes. "
              "These are historical comparisons across runs. Card assignments and I/O contention can vary.", "",
              "| Model | Length | Matched batches | 512 (s) | 256 (s) | Speedup | 512 peak MiB | 256 peak MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        pairs = []
        for seed in SEEDS:
            old = paths[arm+"512"] / str(seed) / "world.json"
            if not old.exists():
                continue
            past = read(old)["rows"]
            now = runs[arm,seed][1]
            assert min(len(now), len(past)) == paired[seed][arm]
            pairs.extend((x, y) for x, y in zip(past, now) if x["batch"] > 1)
        for length in (64,128,256):
            matched = [(x,y) for x,y in pairs if x["length"] == length]
            if not matched:
                continue
            old_s, new_s = [st.mean(x["seconds"] for x in group) for group in zip(*matched)]
            old_mem, new_mem = [max(x["peak_MiB"] for x in group) for group in zip(*matched)]
            summary["resolution_speed"][f"{arm}_{length}"] = dict(n=len(matched), seconds512=old_s,
                seconds256=new_s, speedup=old_s/new_s, peak512_MiB=old_mem, peak256_MiB=new_mem)
            lines.append(f"| {arm.title()} | {length} | {len(matched)} | {old_s:.2f} | {new_s:.2f} | "
                         f"{old_s/new_s:.2f}× | {old_mem:.0f} | {new_mem:.0f} |")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, name, title in zip(axes.flat, fields, ("World loss", "One-step MSE", "64-step rollout MSE", "Gradient norm before clipping")):
        for arm, color in (("full","#126B96"), ("hybrid","#C95821")):
            traces = series[arm]
            if not traces:
                continue
            for trace in traces:
                ax.plot([r["step"] for r in trace], [r[name] for r in trace], color=color, alpha=.24, lw=1)
            # Use the common prefix so the mean never silently drops slower seeds.
            vals = [st.mean(v[name] for v in batch) for batch in zip(*traces)]
            ax.plot(range(1,len(vals)+1), vals, color=color, marker=("o" if arm=="full" else "x") if len(vals)<30 else None,
                    markerfacecolor="white", linestyle="-" if arm=="full" else "--",
                    label=f"{arm.title()} (n={len(traces)})", lw=2)
        ax.set(title=title, xlabel="World update")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=.18)
        if ax.lines:
            ax.legend()
    fig.suptitle("PushT  /  256 px     •     solid and dashed lines show seed means")
    fig.savefig(dest/"curves.png", dpi=140)
    plt.close(fig)
    (dest/"README.md").write_text("\n".join(lines)+"\n")
    (dest/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    report(Path(__file__).resolve().parent, Path(sys.argv[1]))
