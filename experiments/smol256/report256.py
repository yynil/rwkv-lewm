"""Build public summaries from verified JSON mirrors, without private IDs or paths."""
from pathlib import Path
import json
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from compare256 import ARMS, SEEDS, audit, control, folders, read, speed, timings, SWITCH, transition


def report(root, dest):
    runs, paired, complete = audit(root)
    paths = folders(root)
    dest.mkdir(parents=True, exist_ok=True)
    from sadl_screen.report import render
    render(root, dest/"sadl-screen")
    tests = control(paths)
    summary = dict(all_records=complete, paired_steps=paired, tests=tests, training={}, speed={})
    lines = ["# PushT · 256 px · Full vs 3:1 Hybrid", "",
             "[Experiment](../../experiments/smol256/README.md) · [Aggregate results](summary.json) · "
             "[512 Full](../pusht-smol-full/README.md) · [512 Hybrid](../pusht-smol-d/README.md)", "",
             "Both 512 px runs are paused before control evaluation. Missing scores are unavailable. "
             "The 256 px models start from the pretrained tower with fresh optimizer states.", "",
             "**[Seed 1000 SADL screen](sadl-screen/README.md)** · Finish the four current world jobs first. "
             "The remaining seeds, SFT and PPO are paused pending review.", "",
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
    lines += ["", "## Training", "", "World metrics average up to ten latest committed batches at the current length and chunk size. "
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
            group = [r for r in rows[-10:] if r["length"] == current["length"]
                     and r.get("visual_chunk", 16) == current.get("visual_chunk", 16)]
            a = {k: st.mean(r[k] for r in group) for k in fields}
            a["clip"] = st.mean(r["grad"] > 1 for r in group)
            rec = dict(chunk=current.get("visual_chunk", 16), world=len(rows), epoch=current["epoch"], length=current["length"], recent=a,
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
    lines += ["", "![Training curves](curves.png)", "", "## Visual execution change at update 10", "",
              "The first nine updates used 16 frames per visual chunk. Subsequent updates use 64 frames and "
              "cached position indices. The batch size, training objectives and optimizer are unchanged. "
              "For the first two seeds a disposable 16-frame update used the exact step-9 state, sample IDs "
              "and random streams of the first 64-frame update. Deltas are new minus old. "
              "These are training diagnostics. Task success requires the simulator tests above.", "",
              "| Model | Seed | Δ loss | Δ MSE | Δ AR64 | Δ grad norm | Δ H energy | Δ Z energy |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    summary["transition"] = {}
    for arm in ARMS:
        for seed in SEEDS:
            record = transition(paths[arm+"256"]/str(seed), *runs[arm,seed])
            if record:
                summary["transition"][f"{arm}_{seed}"] = record
                cols = [f"{record[k]['delta']:+.6f}" for k in ("loss","pred","ar64","grad","H_energy","Z_energy")]
                lines.append(f"| {arm.title()} | {seed} | " + " | ".join(cols) + " |")
    lines += ["", "## RTX 4090 timing", "",
              "Separate synchronous and overlapped I/O. Exclude update 10, epoch starts and cold asynchronous loads. "
              "Update includes exposed loading and any optimizer wait for the previous write. Save counts blocking time "
              "including snapshot creation and any epoch-end drain. Disk writes run concurrently in overlap mode. "
              "Cycle is foreground time per update. Validation is separate. Peak is allocated GPU memory.", "",
              "| Model | Length | Chunk | I/O | Batches | Update (s) | Save (s) | Cycle (s) | Frames/s | Peak MiB |",
              "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        samples = []
        for seed in SEEDS:
            samples.extend(timings(paths[arm+"256"]/str(seed), *runs[arm,seed]))
        for length in (64,128,256):
            for chunk in (16, 64):
                for overlap in (False, True):
                    group = [x for x in samples if x["length"] == length and x["chunk"] == chunk
                             and ("io_sha" in x) == overlap and x.get("prefetched", True)]
                    if not group:
                        continue
                    s = speed(group)
                    key = f"{arm}_{length}_c{chunk}"
                    label = "overlap" if overlap else "sync"
                    if overlap:
                        key += "_overlap"
                        s.update({k: st.mean(x[k] for x in group) for k in
                                  ("load_s", "load_wait_s", "snapshot_s", "write_s", "writer_wait_s")})
                    summary["speed"][key] = s
                    lines.append(f"| {arm.title()} | {length} | {chunk} | {label} | {s['n']} | "
                                 f"{s['seconds']:.2f} | {s['commit_s']:.2f} | "
                                 f"{s['total_s']:.2f} | {s['frames_s']:.1f} | {s['peak_MiB']:.0f} |")
    benchmark = root / "logs/iobench/paired.json"
    if benchmark.exists():
        io_comparison = read(benchmark)
        lines += ["", "## Live I/O comparison on four RTX 4090 cards", "",
                  "Three consecutive matched 64-transition batches per model and I/O mode after warmup. "
                  "Timing starts when the training thread requests the first batch and ends after the third durable "
                  "checkpoint. GPU busy is time-weighted and includes data and I/O stalls. The summary records polling gaps and raw means. Each model uses different seeds and devices "
                  "for the two modes. [Method](../../experiments/smol256/README.md#overlapping-rgb-loading-and-checkpoint-writes)", "",
                  "| Model | Steps | I/O | Seconds/batch | Frames/s | GPU busy | RGB wait (s) | Blocking save (s) | Throughput gain |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        summary["io_comparison"] = {}
        for arm in ARMS:
            entry = io_comparison[arm]
            table = summary["io_comparison"][arm] = dict(gain_pct=float(entry["gain_pct"]))
            for mode in ("sync", "overlap"):
                item = entry[mode]
                assert item["n"] == 3
                t = table[mode] = {k: float(item[k]) for k in
                    ("first_step", "n", "seconds", "frames_s", "gpu_pct", "samples", "sample_pct", "max_gap_s", "coverage",
                     "gap_low_pct", "gap_high_pct", "peak_MiB",
                     "train_s", "load_wait_s", "load_s", "save_s", "writer_wait_s")}
                if mode == "overlap":
                    t["disk_s"] = float(item["disk_s"])
                i = int(t["first_step"])
                gain = f"{table['gain_pct']:+.1f}%" if mode == "overlap" else "—"
                lines.append(f"| {arm.title()} | {i}–{i+2} | {mode} | {t['seconds']:.2f} | {t['frames_s']:.1f} | "
                             f"{t['gpu_pct']:.1f}% | {t['load_wait_s']:.3f} | {t['save_s']:.2f} | {gain} |")
    if any(d["validation"] for group in summary["training"].values() for d in group.values()):
        lines += ["", "## Latest validation on 111 held-out paths", "",
                  "Raw BN uses the online buffers. Calibrated BN uses only training trajectories. "
                  "Each row covers 56,832 transitions. Compare MSE with the same model’s baselines.", "",
                  "| Model | Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |",
                  "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm, group in summary["training"].items():
            for seed, rec in group.items():
                for bn in ("raw", "cal"):
                    items = [v for v in rec["validation"] if v["bn"] == bn]
                    if not items:
                        continue
                    v = max(items, key=lambda a: a["epoch"])
                    vals = [v["errors"][k]["mean"] for k in ("observed","persistence","shuffled","free","static")]
                    vals.extend(v[k]["erank_cov"] for k in ("H", "Z"))
                    lines.append(f"| {arm.title()} | {seed} | {v['epoch']} | {bn} | "
                                 + " | ".join(f"{x:.5f}" for x in vals) + " |")
    util = root / "logs/fast64/summary.json"
    if util.exists():
        measurements = read(util)
        assert measurements["before"]["seconds"] == measurements["after"]["seconds"] == 404
        summary["gpu_util_percent"] = {k: measurements[k]["util"] for k in ("before", "after")}
        values = summary["gpu_util_percent"]
        lines.extend(["", f"Mean GPU utilization across the four RTX 4090 cards was {values['before']:.1f}% "
                      f"before the 16 to 64 chunk change and {values['after']:.1f}% afterwards. Each 101-second window "
                      "includes one sample per second per card during normal training. Timing of data preparation "
                      "and checkpoint writes can affect these short windows."])
    summary["resolution_speed"] = {}
    lines += ["", "## Matched 512 px timing", "",
              "Same model, training seed, step and window order, limited to the original chunk of 16. Values exclude saves for both sizes. "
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
            pairs.extend((x, y) for x, y in zip(past, now) if x["batch"] > 1 and y.get("visual_chunk", 16) == 16)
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
        if any(len(t) >= SWITCH for traces in series.values() for t in traces):
            ax.axvline(SWITCH-.5, color="#666666", linestyle=":", lw=1.4)
        ax.set(title=title, xlabel="World update")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=.18)
        if ax.lines:
            ax.legend()
    fig.suptitle("PushT  /  256 px     •     seed means     •     vertical line marks the chunk change")
    fig.savefig(dest/"curves.png", dpi=140)
    plt.close(fig)
    (dest/"README.md").write_text("\n".join(lines)+"\n")
    (dest/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    report(Path(__file__).resolve().parent, Path(sys.argv[1]))
