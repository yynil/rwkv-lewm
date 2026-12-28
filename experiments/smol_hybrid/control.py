"""Flow policy conditioned on frozen SmolVLA tokens, JEPA state and past controls."""
import copy, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tower import ROOT, DATA, RGB, tower, encode, load, read, sha, atomic
from world import SEEDS, model, config, MU, STD
from v3model import Gated, Policy, draws
from features import SCALE, K, G, DIM
from common import checkpoint, start, clock
from direct import Value, update, SIGMA, logp
from learn import stats
from simulator import Pool

STRIDE = 5
STEPS = 20000
ITERS = 96
assert K == 8 and G == 32 and DIM == 416

class Actor(Policy):
    def __init__(self,seed):
        nn.Module.__init__(self)
        torch.manual_seed(seed)
        self.arm='C'
        self.flow=Gated('C')
        self.flow.spatial=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64),nn.GELU(),
                                        nn.Flatten(),nn.Linear(1024,256),nn.GELU(),
                                        nn.Linear(256,G-6),nn.LayerNorm(G-6))
        self.tail=None

    def inputs(self,x):
        spatial=self.flow.spatial(x[:,DIM:].reshape(-1,16,768))
        return torch.cat([x[:,:6],spatial,x[:,G:DIM]],1)

def observation(p,p0,prev,z,mem,grid):
    # No block coordinates, masks, coverage or future information.
    return torch.cat(((p-256)/140,(p-p0)/20,(prev-p)/25,p.new_zeros(len(p),G-6),
                      F.layer_norm(z,(192,)),mem,grid.flatten(1).float()),1)

class Core:
    def __init__(self,m):
        self.m = m.requires_grad_(False).eval()
        self.visual=tower('cuda')
        self.mu=MU.cuda()
        self.std=STD.cuda()
        self.state=None

    def transition(self,z,delta):
        a=(delta[:,:STRIDE].reshape(len(z),10)/100-self.mu)/self.std
        out,self.state=self.m.dynamics.step(z,self.state,self.m.action_encoder(a))
        return out

    def latent(self,g):
        return self.m.projector(self.m.encoder(g))

@torch.no_grad()
def demos(core):
    assert sha(ROOT/'data/train.npz')==DATA and sha(ROOT/'data/rgb.bin')==RGB
    d=np.load(ROOT/'data/train.npz')
    ep,frame=d['ep'],d['frame']
    assert len(ep)==25650 and np.array_equal(np.unique(ep),np.arange(206))
    assert np.array_equal(np.flatnonzero(frame==0),np.r_[0,1+np.flatnonzero(np.diff(ep))])
    p,a=[torch.from_numpy(d[k]).cuda() for k in ('pos','act')]
    g=torch.cat([load('demo',j)['grid'] for j in range(101)]).cuda()
    assert g.shape==(25650,16,768) and g.isfinite().all()
    z=torch.cat([core.latent(q) for q in g.split(512)])
    ends=np.flatnonzero(np.r_[np.diff(ep)!=0,True])
    prev=np.arange(len(ep))-(frame>0)
    prevact=torch.where(torch.tensor(frame==0,device='cuda')[:,None],p,a[prev])
    mem=torch.zeros_like(z)
    core.state=None
    first=np.flatnonzero(frame<STRIDE)
    last=ends[ep[first]]
    count=0
    for t in range(0,int(frame.max()),STRIDE):
        valid=first+t+STRIDE<=last
        if not valid.any():
            break
        j=np.where(valid,first+t,0)
        seq=j[:,None]+np.arange(STRIDE)
        h=core.transition(z[j],a[seq]-p[seq])
        mem[j[valid]+STRIDE]=h[valid]
        count+=valid.sum()
    assert count==int((frame>=STRIDE).sum()) and not mem[frame<STRIDE].count_nonzero()
    core.state=None
    idx=np.minimum(np.arange(len(ep))[:,None]+np.arange(K),ends[ep,None])
    assert np.all(ep[idx]==ep[:,None])
    targets=((a[idx]-p[:,None])/SCALE.cuda()[None,:,None]).flatten(1)
    x=observation(p,p[prev],prevact,z,mem,g)
    assert x.isfinite().all() and targets.isfinite().all()
    return x,targets

def fit(actor,ema,opt,demo,i):
    lr=3e-4*min(1,i/500)*(.55+.45*np.cos(np.pi*i/STEPS))
    opt.param_groups[0]['lr']=float(lr)
    ids=torch.randint(len(demo[0]),(32,),device='cuda')
    loss=actor.regression(demo[0][ids],demo[1][ids],draws(len(ids),'cuda'))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad=nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
    if i==1:
        assert actor.flow.spatial[1].weight.grad.norm()>0 and actor.flow.gate.weight.grad.norm()>0
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(actor.parameters()),max(.003,2/(i+1)))
    return torch.stack((loss.detach(),grad))

def sft(out,cfg,demo):
    actor=Actor(cfg['seed']).cuda()
    ema=copy.deepcopy(actor).requires_grad_(False)
    opt=torch.optim.AdamW(actor.parameters(),lr=.0003,weight_decay=.001,fused=True)
    ck=start(out,'sft',actor,opt,cfg)
    if ck:
        ema.load_state_dict(ck['ema'])
    else:
        torch.cuda.manual_seed(cfg['seed'])
    rows=ck.get('rows',[])
    values=[]
    tic=clock()
    for i in range(ck.get('step',0)+1,STEPS+1):
        values.append(fit(actor,ema,opt,demo,i))
        if i in (1,100) or i%500==0:
            loss,grad=torch.stack(values).mean(0).tolist()
            rows.append(dict(step=i,loss=loss,grad=grad,steps_s=len(values)/(clock()-tic),
                             peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            checkpoint(out,'sft',i,actor,opt,cfg,rows,ema=ema.state_dict())
            print('SFT',rows[-1],flush=True)
            values=[]
            tic=clock()
    atomic(out/'sft-final.pt',dict(policy=ema.state_dict(),spec=cfg),True)

def perturb(x,condition,t):
    if condition=='clean':
        return x
    if condition=='dark':
        return (x.astype(np.float32)*.6).astype(np.uint8)
    if condition=='shadow':
        xx=np.arange(x.shape[2])[None,None,:,None]
        return (x*(.5+.5*np.clip(.5+(xx-48)/10,0,1))).astype(np.uint8)
    assert condition=='noise'
    return np.clip(x+np.random.default_rng(561000+t).normal(0,25,x.shape),0,255).astype(np.uint8)

@torch.no_grad()
def rollout(pool,core,actor,seeds,rng,critic=None,condition='clean',horizon=300,film=False):
    n=len(seeds)
    gen=torch.Generator(device='cuda').manual_seed(rng)
    obs,frames=pool.call('reset',np.asarray(seeds),film)
    total=np.zeros(n,dtype=int)
    best,last=np.zeros(n),np.zeros(n)
    hits=np.zeros(n,dtype=bool)
    alive=~hits
    core.state=None
    mem=torch.zeros(n,192,device='cuda')
    previous=None
    records=[]
    for t in range(0,horizon,STRIDE):
        # Discard both legacy pose estimates unconditionally.
        imgs,pos,_,oldpos,_,_,_=obs
        p,p0=[torch.as_tensor(q,dtype=torch.float32,device='cuda') for q in (pos,oldpos)]
        grid=encode(core.visual,torch.from_numpy(perturb(imgs,condition,t)))
        z=core.latent(grid)
        x=observation(p,p0,p if previous is None else previous,z,mem,grid)
        noise=torch.randn(n,2*K,generator=gen,device='cuda')
        mean=actor.predict(x,noise)
        sample=mean if critic is None else mean+SIGMA*torch.randn(n,2*K,generator=gen,device='cuda')
        assert torch.isfinite(sample).all()
        act=actor.actions(sample,p)[:,:STRIDE]
        obs,more=pool.call('step',act.cpu().numpy(),film)
        if film:
            for dst,src in zip(frames,more):
                dst.extend(src)
        previous=act[:,-1]
        mem=core.transition(z,torch.as_tensor(obs[5],device='cuda'))
        steps,hit,peak,cov,done=obs[6].T
        assert np.array_equal(steps>0,alive)
        if t==0:
            last=cov.copy()
        if critic is not None:
            reward=2*(cov-last)+np.maximum(peak-best,0)+3*hit-.003*steps
            records.append((x,noise,sample,logp(sample,mean),critic(x),
                            *[torch.as_tensor(q,dtype=torch.float32,device='cuda') for q in
                              (reward,alive.copy(),1.-done)]))
        total+=steps.astype(int)
        best=np.maximum(best,peak)
        hits|=hit.astype(bool)
        last=cov
        alive=~done.astype(bool)
        if not alive.any():
            break
    if horizon==300:
        assert not alive.any() and np.all(hits|(total==300)) and np.all(total<=300)
    rows=[dict(seed=int(s),success=bool(ok),steps=int(l),coverage=float(c))
          for s,ok,l,c in zip(seeds,hits,total,best)]
    if critic is None:
        return rows,frames
    x,noise,a,old,v,r,mask,go=[torch.stack(q) for q in zip(*records)]
    adv=torch.zeros_like(r)
    nv=ga=0.
    for t in reversed(range(len(r))):
        ga=(r[t]+.99*go[t]*nv-v[t]+.99*.95*go[t]*ga)*mask[t]
        adv[t]=ga
        nv=v[t]
    return stats(rows),tuple(q[mask.bool()] for q in (x,noise,a,old,v+adv,adv))

def evaluate(out,pool,core,actor,stage):
    for condition in ['clean','dark','shadow','noise']:
        path=out/f'test-{stage}-{condition}.json'
        if path.exists():
            assert [r['seed'] for r in read(path)['rows']]==list(range(1000,1100))
            continue
        rows=[]
        for i in range(0,100,25):
            film=i==0 and condition=='clean'
            batch,frames=rollout(pool,core,actor,np.arange(1000+i,1025+i),87005+i,
                                 condition=condition,film=film)
            rows.extend(batch)
            if film:
                np.savez_compressed(path.with_suffix('.npz'),frames=np.stack(frames[0]))
        assert [r['seed'] for r in rows]==list(range(1000,1100))
        atomic(path,dict(summary=stats(rows),rows=rows))
        print(stage,condition,stats(rows),flush=True)

def ppo(out,cfg,core,actor,demo,pool):
    anchor=copy.deepcopy(actor).requires_grad_(False)
    torch.manual_seed(cfg['seed']+54321)
    net=nn.ModuleDict(dict(actor=actor,critic=Value().cuda()))
    opt=torch.optim.Adam([dict(params=actor.flow.parameters(),lr=2e-6),
                          dict(params=net['critic'].parameters(),lr=.001)],eps=1e-5)
    ck=start(out,'rl',net,opt,cfg)
    rows=ck.get('rows',[])
    for j in range(ck.get('step',0)+1,ITERS+1):
        tic=clock()
        seeds=200000+np.arange((j-1)*32,j*32)
        summary,buf=rollout(pool,core,actor,seeds,cfg['seed']*100000+j,critic=net['critic'])
        metrics=update(net,anchor,opt,buf,demo)
        rows.append(dict(iter=j,**summary,**metrics,seconds=clock()-tic,
                         peak_MiB=torch.cuda.max_memory_allocated()/2**20))
        checkpoint(out,'rl',j,net,opt,cfg,rows)
        print('PPO',rows[-1],flush=True)
    assert sha(out/'sft-final.pt')==cfg['parent']
    atomic(out/'rl-final.pt',dict(policy=actor.state_dict(),spec=cfg),True)

def main(rank):
    torch.set_num_threads(1)
    seed=SEEDS[rank]
    out=ROOT/'runs'/str(seed)
    receipt=read(out/'world-done.json')
    assert receipt['config']==config(seed) and receipt['cal']==sha(out/'cal-10.pt')
    m=model(seed)
    m.load_state_dict(torch.load(out/'cal-10.pt',map_location='cpu',weights_only=True),strict=True)
    core=Core(m)
    demo=demos(core)
    cfg=dict(seed=seed,world=receipt['cal'],source=DATA,code=sha(__file__),
             steps=STEPS,batch=32,execute=STRIDE,predict=K)
    if not (out/'sft-final.pt').exists():
        sft(out,cfg,demo)
    actor=Actor(seed).cuda().eval()
    ck=torch.load(out/'sft-final.pt',map_location='cpu',weights_only=True)
    assert ck['spec']==cfg and read(out/'sft.json')['step']==STEPS
    actor.load_state_dict(ck['policy'])
    pool=Pool(4)
    try:
        evaluate(out,pool,core,actor,'sft')
        cfg=dict(**cfg,parent=sha(out/'sft-final.pt'),iters=ITERS)
        ppo(out,cfg,core,actor,demo,pool)
        evaluate(out,pool,core,actor,'rl')
    finally:
        pool.close()
    atomic(out/'complete.json',dict(**cfg,final=sha(out/'rl-final.pt')))

if __name__=='__main__':
    main(int(sys.argv[1]))
