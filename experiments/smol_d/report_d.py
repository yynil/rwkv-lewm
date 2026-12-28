"""Build a public report from committed summaries. Exclude all path and sample identifiers."""
import json, math, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(path):
    return json.loads(path.read_text())

def report(folder, dest):
    dest.mkdir(exist_ok=True,parents=True)
    def step(d,name):
        return read(d/(name+'.json'))['step'] if (d/(name+'.json')).exists() else 0
    summary={}
    lines=['# PushT · D · Full SmolVLA vision fine-tuning','',
           '[Protocol and code](../../experiments/smol_d/README.md) · [Aggregate metrics](summary.json)','',
           'Four adapter and policy seeds share the dynamics initialization and trajectory order. The entire visual tower trains with the world model and subsequently with the Flow actor. Training uses 64, 128 and 256 steps with full BPTT. Per-seed means below use up to ten recent committed updates in the current stage.','',
           '| Seed | World /264 | Epoch | Length | Loss | MSE | AR64 | Clip | s/update | MiB | SFT /20000 | PPO /96 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    fig,axes=plt.subplots(4,2,figsize=(12,13),layout='constrained')
    for seed in [1000,2000,3000,4000]:
        d=folder/str(seed)
        recs=[]
        n=step(d,'world')
        if n:
            recs=read(d/'world.json')['rows']
            assert n==len(recs) and [v['step'] for v in recs]==list(range(1,n+1))
        s,r=step(d,'sft'),step(d,'rl')
        record=summary[str(seed)]=dict(world=n,sft=s,ppo=r,complete=(d/'complete.json').exists(),
                                        validation=[],closed_loop={})
        if not n:
            lines.append(f'| {seed} | 0 | — | — | — | — | — | — | — | — | 0 | 0 |')
            continue
        last=recs[-1]
        group=[v for v in recs[-10:] if v['length']==last['length']]
        keys=['loss','pred','persistence','ar4','ar8','ar16','ar32','ar64','grad','seconds','H_energy','Z_energy','boundary_grad','active_visual','visual_grad','patch_grad','top_grad']
        a=record['recent']={k:statistics.mean(v[k] for v in group) for k in keys}
        a.update(clip=statistics.mean(v['grad']>1 for v in group),peak=max(v['peak_MiB'] for v in group))
        record['epoch']=last['epoch']
        record['length']=last['length']
        lines.append(f"| {seed} | {n} | {last['epoch']} | {last['length']} | {a['loss']:.5f} | {a['pred']:.5f} | {a['ar64']:.5f} | {a['clip']:.0%} | {a['seconds']:.2f} | {a['peak']:.0f} | {s} | {r} |")
        for ax,k in zip(axes.flat,['loss','pred','ar64','grad','visual_grad','persistence']):
            ax.plot([v['step'] for v in recs],[v[k] for v in recs],'.-',ms=3,label=str(seed))
        for epoch in range(1,11):
            if not (d/f'val-{epoch:02}-cal.json').exists():
                break
            for bn in ('raw','cal'):
                val=read(d/f'val-{epoch:02}-{bn}.json')
                assert val['n']==56832
                for key in ('H','Z'):
                    val[key].pop('eigenvalues',None)
                record['validation'].append(val)
        record['first_update_changed_visual']=recs[0]['changed_visual']
        if s:
            rows=read(d/'sft.json')['rows']
            axes[3,0].plot([q['step'] for q in rows],[q['loss'] for q in rows],'.-')
        if r:
            rows=read(d/'rl.json')['rows']
            axes[3,1].plot([q['iter'] for q in rows],[100*q['rate'] for q in rows],'.-')
        for stage in ('sft','rl'):
            for condition in ('clean','dark','shadow','noise'):
                path=d/f'test-{stage}-{condition}.json'
                if path.exists():
                    res=read(path)
                    assert [q['seed'] for q in res['rows']]==list(range(1000,1100))
                    record['closed_loop'][stage+'_'+condition]=res['summary']
    for i,(ax,label) in enumerate(zip(axes.flat,['World loss','One-step train MSE','64-step train MSE','Gradient before clipping','Vision gradient before clipping','Persistence MSE','Flow SFT loss','PPO training success (%)'])):
        ax.set_title(label)
        ax.grid(alpha=.2)
        ax.set_xlabel('World update' if i<6 else ('SFT step' if i==6 else 'PPO iteration'))
        if i<6:
            for x in (144,216):
                if x<ax.get_xlim()[1]:
                    ax.axvline(x,ls='--',color='gray')
    if axes[0,0].lines:
        axes[0,0].legend()
    fig.suptitle('PushT   /   D · full visual fine-tuning + Hybrid 3∶1',weight='bold')
    fig.savefig(dest/'curves.png',dpi=135)
    plt.close(fig)
    lines+=['','![Training curves](curves.png)','',
            'Each completed validation compares raw and train-only recalibrated BN over 111 disjoint 512-step paths. Summary JSON includes H/Z spectra summaries, wrong-action controls, static and persistence errors, phase 257–512 and the final step. Fixed-goal policy tests use separate simulator starts. Empty panels indicate pending stages.','']
    if any(r['validation'] for r in summary.values()):
        lines+=['| Seed | Epoch | BN | Observed | Persistence | Shuffled | Free | Static | H rank | Z rank |',
                '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
        for seed,r in summary.items():
            for v in r['validation'][-2:]:
                vals=[v['errors'][k]['mean'] for k in ('observed','persistence','shuffled','free','static')]
                vals.extend([v['H']['erank_cov'],v['Z']['erank_cov']])
                lines.append(f"| {seed} | {v['epoch']} | {v['bn']} | "+' | '.join(f'{x:.5f}' for x in vals)+' |')
        lines.append('')
    if any(r['closed_loop'] for r in summary.values()):
        lines+=['| Seed | Stage | Clean | Dark | Shadow | Noise |','|---|---|---:|---:|---:|---:|']
        for k,r in summary.items():
            for phase in ('sft','rl'):
                cols=[r['closed_loop'].get(phase+'_'+c,{}).get('hits','—') for c in ('clean','dark','shadow','noise')]
                lines.append('| '+' | '.join(map(str,[k,phase,*cols]))+' |')
    (dest/'README.md').write_text('\n'.join(lines).rstrip()+'\n')
    (dest/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
