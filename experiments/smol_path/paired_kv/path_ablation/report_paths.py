"""Render the pairwise outcomes and simulator trajectories from checked batches only."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from path_stats import analyze, compare_after_eight, result_tables, TITLES, interval
from swap_inputs import check_swaps
from verify_paths import verified, ARMS, SEEDS

LABELS = {73000: "Reserved starts", 1000: "Original starts"}
COLORS = dict(full="#174c84", reset="#c45d22", no_world="#8851a4", no_direct="#08786c", neither="#687583")
DASH = {"full": "-", "reset": (0, (5, 2)), "no_world": (0, (3, 2)), "no_direct": "-", "neither": (0, (1, 2))}


def plot(out, path, final):
    ink, muted = "#142c3e", "#435b70"
    n = out["full"]["n"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
                         "font.size": 11, "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    fig = plt.figure(figsize=(13.4, 7.5), facecolor="white")
    fig.text(.045,.924, "Which inputs does the Hybrid action expert use?", fontsize=21, weight="bold")
    status = "Complete" if final else "Interim"
    fig.text(.046, .874, f"{status}  /  PushT  •  40k SFT  •  {n//2} starts × 2 fits per condition  •  8 actions per decision",
             color=muted, fontsize=12)
    # Scaled bars convey absolute success, with exact denominators for zero counts.
    left = fig.add_axes([.044,.505,.91,.315], xlim=(0,1),ylim=(-.5,5.4))
    left.axis("off")
    for x,title,ha in [(0,"INPUTS","left"),(.228,"CLOSED-LOOP SUCCESS","left"),(.687,"SOLVED","right"),
                       (.805,"PEAK","right"),(.99,"CHANGE VS BOTH","right")]:
        left.text(x,4.92,title,color=muted,weight="bold",size=10,ha=ha,va="center")
    for j,arm in enumerate(ARMS):
        y, color, row = 4-j, COLORS[arm], out[arm]
        left.plot([.002,.031],[y,y],lw=3.5,ls=DASH[arm],c=color,solid_capstyle="round")
        left.text(.043,y,TITLES[arm],va="center",weight="bold",size=11)
        left.barh(y,.26,left=.228,height=.35,color="#eaf0f5")
        left.barh(y,.26*row["rate"]/100,left=.228,height=.35,color=color)
        left.text(.565,y,f'{row["rate"]:.2f}%',size=11,va="center",ha="right",weight="bold")
        left.text(.687,y,f'{row["successes"]}/{n}',va="center",ha="right")
        left.text(.805,y,f'{row["peak"]:.2f}%',va="center",ha="right")
        left.text(.99,y,"Reference" if arm=="full" else f'{row["delta"][0]:+.2f} pp',ha="right",va="center")
    for i,title,field in [(0,"Episodes solved by each action","solved"), (1,"Mean best coverage so far","curves")]:
        ax = fig.add_axes([.077+.489*i,.114,.365,.298])
        for arm in ARMS[::-1]:
            ax.plot(np.arange(1,301), out[arm][field], label=TITLES[arm], c=COLORS[arm],
                    linestyle=DASH[arm], lw=2.15 if arm in ("full","reset") else 1.9)
        top = max(50,10*np.ceil((max(v["rate"] for v in out.values())+2)/10)) if not i else 100
        ticks = np.linspace(0,top,6)
        ax.set(ylim=(-1,top),xlim=(0,300),xticks=range(0,301,50),yticks=ticks,
               yticklabels=[f"{t:.0f}%" for t in ticks])
        ax.tick_params(length=0,pad=6,labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#e2e9ef")
        ax.set_title(title,loc="left",weight="bold",pad=12,fontsize=13,color=ink)
    fig.text(.046,.026,"Success requires overlap above 95% within 300 actions. Peak is each episode’s best overlap, averaged across episodes.",
             color=muted,fontsize=10.2)
    fig.savefig(path, dpi=144)
    plt.close(fig)


def write(root, output, panels, final, reference=False):
    out = analyze(panels)
    mixed = out["full"]
    n = mixed["n"]
    steps = sum(r["steps"] for r in out.values())
    calls = sum(r["calls"] for r in out.values())
    second = compare_after_eight(panels)
    status = "Complete" if final else "Interim"
    lines = [
        f"# {status} PushT input ablation at 40k SFT", "",
        "[Protocol and limitations](README.md) · [Original 40k study](../STUDY40.md)", "",
        f'Each condition covers {n//2} matched starts with each of two frozen policies. '
        f'The five conditions contain {5*n:,} verified episodes, {steps:,} commands and {calls:,} decisions. '
        'Only complete batches shared by both fits and all five conditions enter these tables.', "",
        "![Closed-loop success and running peak coverage](paths.png)", "",
        "## Combined starts", "",
        "Success requires overlap strictly above 95% in at most 300 actions. Peak is the mean of each "
        "episode’s maximum overlap after an action. Reach and stall columns count episodes. A stall "
        "requires at least 24 consecutive actions without block motion while overlap stays at or above 90%.", "",
        "All changes compare the intervention with both paths enabled. Lost and gained refer to matched "
        "start and fit pairs. Paired 95% percentile intervals resample starts 20,000 times within each "
        "split and keep the two fits together. They describe start variation for these two fits.", "",
        *result_tables(out), "",
    ]
    lines.extend(["## What happened before the outcome", "",
                  "Exploratory diagnostics use saved simulator states. Movement means the block XY position "
                  "ever exceeded one simulator unit of displacement from reset. Gain subtracts reset coverage "
                  "from peak coverage. A command is outside if either XY component falls outside [0, 512]. "
                  "Movement alone need not be purposeful, and the block can rotate in place.", "",
                  "| Condition | Block moved | Mean gain in pp | Outside commands |",
                  "| --- | ---: | ---: | ---: |"])
    for arm, r in out.items():
        lines.append(f'| {TITLES[arm]} | {r["moved"]}/{n} ({100*r["moved"]/n:.2f}%) | {r["gain"]:+.2f} '
                     f'| {r["outside"]:,}/{r["steps"]:,} ({100*r["outside"]/r["steps"]:.3f}%) |')
    lines.append("")
    for first, batches in panels.items():
        lines.extend([f"## {LABELS[first]} {first}–{first+10*len(batches)-1}", "",
                      *result_tables(analyze({first:batches})), ""])
    lines.extend(["## Dependence on history", "",
                  f'All {n} first plans match exactly between the full and history-reset policies. '
                  'Executed commands, frames and physical state through the first decision interval agree. '
                  f'Of the {len(second)} pairs that replan, {(second > 0).sum()} change at least one '
                  'command during the second interval. The median across pairs of the mean command '
                  f'displacement is {np.median(second):.2f} simulator units. This comparison uses only '
                  'the common executed portion of actions 9–16, with identical inputs at decision time '
                  'apart from the stored history.', "",
                  f'The reset changes success by {interval(out["reset"]["delta"])} percentage points. '
                  f'It loses {out["reset"]["lost"]} successes and gains {out["reset"]["gained"]}. '
                  'The effect on individual actions and the net change in success answer different questions.', ""])
    if final:
        swaps = check_swaps(root, panels)
        lines.extend(["## First-decision content swaps", "",
                      "Each test replaces one input with the preceding scene’s real features in a circular "
                      "batch of ten. The other input, task, robot position and flow noise stay fixed. The "
                      "unmodified eager policy reproduced every archived first plan. Distances are mean "
                      "Euclidean changes over the first eight planned XY commands in the 512-unit workspace.", "",
                      "| Swapped features | Plans changed | Median | 25th–75th percentile |",
                      "| --- | ---: | ---: | ---: |"])
        for k, title in (("swap_w","World readout"), ("swap_v","Direct connector")):
            v = swaps[k]
            assert len(v) == n
            lo, mid, hi = np.quantile(v,[.25,.5,.75])
            lines.append(f"| {title} | {(v > 0).sum()}/{len(v)} | {mid:.2f} | {lo:.2f}–{hi:.2f} |")
        lines.extend(["", "These probes measure immediate sensitivity. The inputs can describe inconsistent "
                      "scenes, so the distances do not assign a fraction of task success to either source.", ""])
    else:
        lines.extend(["Only a subset of the evaluation is available. The final comparison will include "
                      "both sets of 100 starts and the first-decision swap check.", ""])
    refs = [item[s,"full"]["record"] for batches in panels.values() for item in batches for s in SEEDS]
    identical = sum(r["same_first_plan_as_study"] for r in refs)
    lines.extend(["## Local controls", "",
                  f'All {len(refs)} full-policy batches matched the archived 40k study starts and first '
                  f'noise draws. {identical}/{len(refs)} first-plan hashes matched across machines. '
                  'Every comparison here uses the local full-policy rerun on the same GPU as the masks. '
                  'Checks covered model identity, packed episode data, the time-indexed noise stream, '
                  'first commands, termination and a complete re-score from the saved trajectories.', ""])
    if reference:
        from reference_compare import summary as reference_summary
        assert final
        lines.extend(reference_summary(root, Path(os.environ["F"])))
    output.mkdir(parents=True, exist_ok=True)
    plot(out, output / "paths.png", final)
    (output/"PROGRESS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(result_tables(out)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--reference", action="store_true", help="Compare with the archived SFT baseline")
    args = parser.parse_args()
    root = Path(os.environ["W"])
    panels = verified(root, Path(os.environ["F"]), final=not args.partial)
    if not panels:
        parser.error("No fully matched blocks")
    write(root, args.output, panels, final=not args.partial, reference=args.reference)
