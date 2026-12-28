"""On-policy PPO in the latent action space of a frozen flow policy."""
import math,sys
from pathlib import Path
import numpy as np
import torch
from common import spec,clock,save,start,checkpoint,digest
from features import Backbone,geometry,K
from policy import ActorCritic,Flow
from simulator import Pool

TEST=np.arange(1000,1100)
DEV=np.arange(81000,81032)
ITERS=96
BATCH=32
WORKERS=4

@torch.no_grad()
def rollout(pool,core,flow,ac,seeds,rng,film=False,horizon=300):
    device=core.device
    n=len(seeds)
    assert len(set(seeds))==n
    gen=torch.Generator(device=device).manual_seed(rng)
    obs,frames=pool.call('reset',seeds,film)
    total=np.zeros(n,dtype=int)
    best=np.zeros(n)
    last=np.zeros(n)
    hits=np.zeros(n,dtype=bool)
    alive=np.ones(n,dtype=bool)
    previous=None
    core.mem=None
    mem=torch.zeros(n,192,device=device)
    records=[]
    for time in range(0,horizon,K):
        imgs,p,b,p0,b0,_,_=obs
        p,b,p0,b0=[torch.as_tensor(a,dtype=torch.float32,device=device) for a in (p,b,p0,b0)]
        geo=geometry(p,b,p0,b0,p if previous is None else previous)
        z=core.encode(torch.from_numpy(imgs))
        x=core.combine(geo,z,mem)
        dist,value=ac(x)
        noise=dist.mean+dist.stddev*torch.randn(dist.mean.shape,generator=gen,device=device)
        lp=dist.log_prob(noise).sum(-1)
        acts=flow.sample(x,noise,p)
        assert torch.isfinite(acts).all()
        obs,more=pool.call('step',acts.cpu().numpy(),film)
        if film:
            for old,new in zip(frames,more):old.extend(new)
        previous=acts[:,-1]
        mem=core.transition(z,torch.tensor(obs[5],device=device))
        steps,hit,peak,cov,done=obs[6].T
        assert np.array_equal(steps>0,alive)
        if time==0:
            # The initial coverage is not supplied to the policy or used as a feature.
            last=cov.copy()
        inc=np.maximum(peak-best,0)
        reward=2*(cov-last)+inc+3*hit-.003*steps
        records.append((x,noise,lp,value,*[torch.as_tensor(v,dtype=torch.float32,device=device)
                                         for v in (reward,alive.copy(),1.-done)]))
        total+=steps.astype(int)
        best=np.maximum(best,peak)
        last=cov
        hits|=hit.astype(bool)
        alive=~done.astype(bool)
        if not alive.any():break
    if horizon==300:
        assert not alive.any() and np.all(hits | (total==300)) and np.all(total<=300)
    rows=[dict(seed=int(seed),success=bool(ok),steps=int(t),coverage=float(c)) for seed,ok,t,c in zip(seeds,hits,total,best)]
    x,a,lp,v,reward,mask,cont=[torch.stack(col) for col in zip(*records)]
    adv=torch.zeros_like(reward)
    gv=ga=0.
    for t in reversed(range(len(adv))):
        delta=reward[t]+.99*cont[t]*gv-v[t]
        ga=(delta+.99*.95*cont[t]*ga)*mask[t]
        adv[t]=ga
        gv=v[t]
    data=tuple(q[mask.bool()] for q in (x,a,lp,adv+v,adv))
    return rows,data,frames

def ppo(ac,opt,buf):
    x,a,old,ret,adv=buf
    adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-6)
    metrics=[]
    with torch.no_grad():
        lp=ac(x)[0].log_prob(a).sum(-1)
        torch.testing.assert_close(lp,old,atol=1e-4,rtol=1e-4)
    for _ in range(4):
        for i in torch.randperm(len(x),device=x.device).split(256):
            d,v=ac(x[i])
            lograt=d.log_prob(a[i]).sum(-1)-old[i]
            r=lograt.exp()
            actor=-torch.minimum(r*adv[i],r.clamp(.8,1.2)*adv[i]).mean()
            critic=(v-ret[i]).square().mean()
            kl=.5*(d.mean.square()+d.variance-1-2*d.scale.log()).sum(-1).mean()
            loss=actor+.5*critic+.01*kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(ac.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            metrics.append(torch.stack([actor.detach(),critic.detach(),kl.detach(),grad,((r-1).abs()>.2).float().mean()]))
    return dict(zip(['actor','value_loss','kl_prior','grad','ppo_clip'],torch.stack(metrics).mean(0).tolist()))

def stats(rows):
    n=len(rows)
    s=sum(r['success'] for r in rows)
    k=sum(r['steps'] for r in rows)
    return dict(n=n,hits=s,rate=s/n,steps=k,mean_coverage=sum(r['coverage'] for r in rows)/n)

def evaluate(pool,core,flow,ac,seeds,save_to):
    if save_to.exists():return
    rows=[]
    for i in range(0,len(seeds),25 if len(seeds)==100 else 32):
        part,data,frames=rollout(pool,core,flow,ac,seeds[i:i+25] if len(seeds)==100 else seeds,87005+i,
                                 i==0 and len(seeds)==100)
        rows.extend(part)
        if i==0 and len(seeds)==100:
            films={str(r['seed']):np.stack(f) for r,f in zip(part,frames) if len(f)}
            np.savez_compressed(save_to.with_suffix('.npz'),**films)
    assert [r['seed'] for r in rows]==seeds.tolist()
    summary=stats(rows)
    print(save_to,summary)
    save(save_to,dict(summary=summary,rows=rows),False)

def train(seed):
    out=Path('runs')/str(seed)
    src=out/'sft-final.pt'
    cfg=dict(**spec(seed,['features','policy','vision','simulator','learn','common']),parent=digest(src),
             iters=ITERS,batch=BATCH,workers=WORKERS)
    core=Backbone('cuda')
    torch.manual_seed(seed+54321)
    flow=Flow().cuda().eval().requires_grad_(False)
    ck=torch.load(src,map_location='cpu',weights_only=True)
    assert ck['spec']['steps']==20000 and ck['spec']['seed']==seed
    flow.load_state_dict(ck['policy'])
    ac=ActorCritic().cuda()
    opt=torch.optim.Adam([dict(params=ac.actor.parameters(),lr=.00025),
                          dict(params=ac.critic.parameters(),lr=.001)],eps=1e-5)
    pool=Pool(WORKERS)
    try:
        evaluate(pool,core,flow,ac,TEST,out/'test-sft.json')
        ck=start(out,'rl',ac,opt,cfg)
        rows=ck.get('rows',[])
        total=rows[-1]['total'] if rows else 0
        for j in range(ck.get('step',0)+1,ITERS+1):
            t=clock()
            seeds=200000+np.arange((j-1)*BATCH,j*BATCH)
            assert not np.intersect1d(seeds,np.r_[DEV,TEST]).size
            sample,buf,_=rollout(pool,core,flow,ac,seeds,seed*100000+j)
            update=ppo(ac,opt,buf)
            summary=stats(sample)
            total+=summary['steps']
            row=dict(iter=j,total=total,seconds=clock()-t,**summary,**update,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            print('PPO',row)
            rows.append(row)
            checkpoint(out,'rl',j,ac,opt,cfg,rows)
            if j%16==0:
                evaluate(pool,core,flow,ac,DEV,out/f'dev-{j}.json')
        evaluate(pool,core,flow,ac,TEST,out/'test-rl.json')
        save(out/'complete.json',dict(interactions=total,**cfg),False)
    finally:
        pool.close()

if __name__=='__main__':
    train(int(sys.argv[1]))
