"""Render only scalar summaries from the mirrored per-seed results."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
read=lambda p: json.loads(p.read_text())
fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
variant="V2" if dest.name.endswith("-v2") else "V1"
fig.suptitle(f"PushT   /   Hybrid 3:1   {variant}     •     206 demos    +    on-policy PPO",weight='bold',size=15)
lines=[f"# Standard PushT · Hybrid 3∶1 · {variant}", "",
       "[Protocol and reproduction](../../experiments/pusht_rl/README.md) · [SmolVLA reference](https://arxiv.org/html/2612.05650v1#S4)",
       "", "The published vision-adapted SmolVLA mean is 68% on this task. This run uses a pretrained dynamics model, a task-specific RGB pose estimate and additional simulator interactions for PPO. Training costs differ. Each test uses 100 starts, seeds 1000–1099, and at most 300 actions per start. A dash denotes an unfinished evaluation.",
       "", "| Seed | SFT steps | SFT hits | PPO updates | RL interactions | PPO hits | SFT / PPO mean peak coverage |",
       "|---|---:|---:|---:|---:|---:|---:|"]
lines[4:4] = [
    ("V1 ends after seed 1000. The [V2 schedule](../../experiments/pusht_rl/README.md) keeps all four seeds."
     if variant=="V1" else "V2 uses luminance and the largest connected component. Only seed 1000 overlaps with V1."),
    ""
]
summaries=[]
paired=[]
for seed,c in zip([1000,2000,3000,4000],['#00767a','#dd7620','#6052aa','#d33760']):
    d=src/str(seed)
    if not (d/'sft.json').exists():continue
    s=read(d/'sft.json')
    r=read(d/'rl.json') if (d/'rl.json').exists() else dict(step=0,rows=[])
    entry=dict(seed=seed,sft_step=s['step'],updates=r['step'],interactions=r['rows'][-1]['total'] if r['rows'] else 0)
    axes[0,0].plot([a['step'] for a in s['rows']],[a['loss'] for a in s['rows']],color=c,label=str(seed))
    dev=sorted(d.glob('dev-*.json'),key=lambda p:int(p.stem.split('-')[1]))
    if dev:
        entry["dev"] = {p.stem:read(p)["summary"] for p in dev}
        axes[0,1].plot([int(p.stem.split('-')[1]) for p in dev],
                       [100*read(p)['summary']['rate'] for p in dev],'o-',color=c)
    if r['rows']:
        axes[1,0].plot([a['total'] for a in r['rows']],[100*a['mean_coverage'] for a in r['rows']],color=c)
    results=[]
    cov=[]
    scores=[]
    for col,kind in enumerate(('sft','rl')):
        f=d/f'test-{kind}.json'
        if not f.exists():
            cov.append('—')
            scores.append('—')
            continue
        test=read(f)
        assert [i['seed'] for i in test['rows']]==list(range(1000,1100))
        outcomes=np.array([int(i['success']) for i in test['rows']])
        n=int(outcomes.sum())
        assert n==test['summary']['hits']
        entry[kind]=test['summary']
        results.append(outcomes)
        scores.append(str(n))
        cov.append(f"{test['summary']['mean_coverage']:.3f}")
        axes[1,1].bar(col+(seed/1000-2.5)*.16,n,width=.14,color=c)
    if len(results)==2:paired.append(results[1]-results[0])
    summaries.append(entry)
    lines.append(f"| {seed} | {s['step']} | {scores[0]} | {r['step']} | {entry['interactions']} | {scores[1]} | {' / '.join(cov)} |")
if len(paired)==4:
    delta=np.stack(paired)
    rng=np.random.default_rng(6487)
    boot=delta[rng.integers(0,4,(10000,4,1)),rng.integers(0,100,(10000,1,100))].mean((1,2))*100
    lo,hi=np.quantile(boot,[.025,.975])
    for key in ['sft','rl']:
        rates=[v[key]['hits'] for v in summaries]
        lines.extend(['',f"{key.upper()} mean across four seeds is {np.mean(rates):.2f}% (sample SD {np.std(rates,ddof=1):.2f} points)."])
    lines.extend(['',f"PPO minus SFT is {delta.mean()*100:+.2f} percentage points. The exploratory paired bootstrap interval is [{lo:.2f}, {hi:.2f}] using 10,000 resamples of training seeds and common starts. Only four policy seeds were tested and all share the same backbone."])
for ax,title,xlab in zip(axes.flat,['SFT flow loss','Dev success (%) · 32 starts','PPO training peak coverage (%)','Fixed test success (%) · 100 starts'],['SFT updates','PPO updates','Training simulator actions','']):
    ax.set_title(title,loc='left',weight='bold',fontsize=11)
    ax.set_xlabel(xlab)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
    if ax is not axes[0,0]:ax.set_ylim(0,100)
    if not ax.has_data():ax.text(.5,.42,'Pending',ha='center',transform=ax.transAxes,color='#677481')
axes[0,1].set_xlim(0,100)
axes[0,1].set_xticks([0,16,32,48,64,80,96])
if not any('rl' in e for e in summaries):
    axes[1,1].text(1,18,'Pending',ha='center',color='#677481')
axes[0,0].set_yscale('log')
axes[0,0].legend(title='Seed',frameon=False)
axes[1,1].axhline(68,color='#7a4250',ls='--')
axes[1,1].text(.5,71,'Paper mean 68%',ha='center',color='#7a4250')
axes[1,1].set_xticks([0,1],['SFT','SFT + PPO'])
axes[1,1].set_xlim(-.5,1.5)
fig.savefig(dest/'curves.png',dpi=145)
lines.extend(['','![Learning curves and fixed test outcomes](curves.png)',''])
(dest/'README.md').write_text('\n'.join(lines))
(dest/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
