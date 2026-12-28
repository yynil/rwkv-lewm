"""Generate aggregate benchmark tables and throughput figure."""
from pathlib import Path
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from summarize import summarize, load


def render(dest):
    data = summarize(load())
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"metrics.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    text = ["# PushT 256 px · RTX 4090 visual chunk benchmark", "",
            "[Training progress](../README.md) · [Protocol and code](../../../experiments/smol256/benchmark/README.md)", "",
            "Each comparison starts from the corresponding seed’s step-18 checkpoint with identical optimizer and random states. "
            "The two seeds use opposite chunk orders. Visual positions are cached throughout. "
            "Each seed contributes one observation per setting after warmup. Results are specific to 64 transitions and a 250 W limit.", "",
            "![Throughput and allocated memory](benchmark.png)", "",
            "| Model | Batch | Chunk | Prepare s | Train s | Save s | Total s | Frames/s | Frames/s without save | Peak GiB | GPU busy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    entries=[]
    for arm in ('full','hybrid'):
        for batch in (128,256):
            for chunk in (64,128):
                row = data.get(f"{arm}_{batch}_{chunk}")
                if not row:
                    continue
                assert row['n']==2
                entries.append((arm,batch,chunk,row))
                text.append(f"| {arm.title()} | {batch} | {chunk} | {row['prep']:.2f} | {row['train']:.2f} | "
                            f"{row['save']:.2f} | {row['total']:.2f} | {row['fps']:.1f} | {row['fps_no_save']:.1f} | "
                            f"{row['peak_GiB']:.2f} | {row['gpu_pct']:.1f}% |")
    text.extend(["", "Throughput counts 65 RGB frames per sequence, including the future target. Total time includes an atomic "
                 "checkpoint on the training volume. Paired trials charge the same measured RGB preparation time to both chunks. "
                 "GPU busy is the average utilization sampled once per second during updates. Peak is allocated PyTorch memory.", "",
                 "## Chunk 128 relative to chunk 64", "",
                 "The decision rule requires improved throughput for both seeds and at least 5% mean gain including RGB loading. "
                 "Checkpoint time is reported separately because simultaneous writes can stall. The paired changes below use each "
                 "seed’s own timings. Maximum absolute MSE differences are within-batch diagnostics.", "",
                 "| Model | Batch | Mean gain | Seed range | Clear gain | Max Δ MSE | Max Δ AR64 |",
                 "|---|---:|---:|---:|---|---:|---:|"])
    for arm in ('full','hybrid'):
        for batch in (128,256):
            d=data.get(f"{arm}_{batch}")
            if not d:continue
            text.append(f"| {arm.title()} | {batch} | {d['mean_gain_pct']:+.2f}% | "
                        f"{d['min_gain_pct']:+.2f}% to {d['max_gain_pct']:+.2f}% | "
                        f"{'Yes' if d['clear'] else 'No'} | {d['max_abs_delta']['pred']:.7f} | {d['max_abs_delta']['ar64']:.7f} |")
    text.extend(["", "Batch 256 joins two consecutive disjoint minibatches and changes the batch statistics and count of optimizer updates. "
                 "Samples per second alone cannot establish equivalent training or simulator success. All benchmark updates were discarded."])
    (dest/"README.md").write_text("\n".join(text)+"\n")
    fig,axes=plt.subplots(1,2,figsize=(11,5.6),layout="constrained")
    for ax,key,title in zip(axes,("fps_no_save","peak_GiB"),("Frames/s including data prep","Peak allocated memory (GiB)")):
        vals=[row[key] for *_,row in entries]
        ys=[i+i//2*.38 for i in range(len(entries))]
        ax.barh(ys,vals,color=['#087c77' if c==64 else '#d37732' for _,_,c,_ in entries],height=.72)
        ax.set_yticks(ys,[f"{arm.title()}   B{b}   C{c}" if ax is axes[0] else '' for arm,b,c,_ in entries])
        ax.invert_yaxis()
        ax.set_xlim(0,max(vals)*1.18)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.14)
        ax.set_title(title,loc='left')
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        for y,v in zip(ys,vals):ax.text(v+max(vals)*.017,y,f"{v:.1f}",va='center')
    fig.suptitle('PushT   /   RTX 4090     •     B = sequences per batch     C = frames per visual chunk',fontsize=13)
    fig.savefig(dest/'benchmark.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    render(Path(sys.argv[1]))
