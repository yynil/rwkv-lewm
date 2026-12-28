"""D policy stage. Train the complete vision tower and Flow actor from RGB."""
import copy, math, sys
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as remat
import control as flow
from common import checkpoint, start, clock
from tower import DATA, RGB, sha, atomic, read
from training import model, config, ROOT, SEEDS, CHUNK, VISION_LR, visual_grid, visual_stats

class Core(flow.Core):
    def __init__(self,m):
        self.m=m.eval().requires_grad_(False)
        self.visual=m.visual
        self.mu=flow.MU.cuda()
        self.std=flow.STD.cuda()
        self.state=None

class Demonstrations:
    def __init__(self):
        source=flow.ROOT/'data'
        assert sha(source/'train.npz')==DATA and sha(source/'rgb.bin')==RGB
        d=np.load(source/'train.npz')
        self.ep,self.frame=d['ep'],d['frame']
        assert len(self.ep)==25650 and np.array_equal(np.unique(self.ep),np.arange(206))
        self.p,self.a=[torch.from_numpy(d[k]).cuda() for k in ('pos','act')]
        self.rgb=torch.from_numpy(np.memmap(source/'rgb.bin',np.uint8,mode='c',shape=(25650,96,96,3)))
        self.ends=np.flatnonzero(np.r_[np.diff(self.ep)!=0,True])
        assert np.array_equal(np.flatnonzero(self.frame==0),np.r_[0,self.ends[:-1]+1])
        assert np.array_equal(self.frame,np.arange(len(self.ep))-np.r_[0,self.ends[:-1]+1][self.ep])

    def sample(self,core,ids):
        # Same random frame sampling as C. Each query has an independent stride-5
        # prefix beginning in its own episode. Encode the union once per update.
        stride=flow.STRIDE
        lengths=self.frame[ids]//stride
        steps=int(lengths.max())
        k=np.arange(steps+1)
        table=ids[:,None]-stride*np.maximum(lengths[:,None]-k,0)
        assert (self.ep[table]==self.ep[ids,None]).all() and (table<=ids[:,None]).all()
        unique,inverse=np.unique(table,return_inverse=True)
        def encode(x):
            return visual_grid(core.visual,x).float()
        grids=torch.cat([remat(encode,x,use_reentrant=False)
                         for x in self.rgb[unique].split(CHUNK)])
        z=core.latent(grids)
        lookup=torch.as_tensor(inverse.reshape(table.shape),device='cuda')
        current=lookup[:,-1]
        mem=torch.zeros_like(z[current])
        if steps:
            # After each last valid history step, all inputs are masked out.
            # Only the causal output immediately before the query is selected.
            valid=k[:-1]<lengths[:,None]
            ix=np.where(valid[:,:,None],table[:,:-1,None]+np.arange(stride),0)
            assert np.all(ix[valid]<np.broadcast_to(ids[:,None,None],ix.shape)[valid])
            controls=((self.a[ix]-self.p[ix])/100).flatten(2)
            controls=(controls-core.mu)/core.std
            mask=torch.as_tensor(valid,device='cuda')[:,:,None]
            cond=core.m.action_encoder(controls.masked_fill(~mask,0))
            y,_=core.m.dynamics(z[lookup[:,:-1]].masked_fill(~mask,0),cond=cond)
            take=torch.as_tensor(lengths,device='cuda')
            mem=torch.where(take[:,None]>0,y[torch.arange(len(ids),device='cuda'),(take-1).clamp_min(0)],mem)
        prev=ids-(self.frame[ids]>0)
        p=self.p[ids]
        cmd=torch.where(torch.as_tensor(self.frame[ids]==0,device='cuda')[:,None],p,self.a[prev])
        obs=flow.observation(p,self.p[prev],cmd,z[current],mem,grids[current])
        idx=np.minimum(ids[:,None]+np.arange(flow.K),self.ends[self.ep[ids],None])
        assert (self.ep[idx]==self.ep[ids,None]).all()
        y=((self.a[idx]-p[:,None])/flow.SCALE.cuda()[None,:,None]).flatten(1)
        return obs,y,len(unique)

def learner(core,seed):
    net=nn.ModuleDict(dict(actor=flow.Actor(seed).cuda(),visual=core.visual.requires_grad_(True).train()))
    ema=copy.deepcopy(net).requires_grad_(False).eval()
    opt=torch.optim.AdamW([dict(params=net['actor'].parameters(),lr=3e-4),
                           dict(params=net['visual'].parameters(),lr=VISION_LR)],
                          weight_decay=.001,fused=True)
    return net,ema,opt

def fit(core,source,net,ema,opt,i):
    factor=min(1,i/500)*(.55+.45*math.cos(math.pi*i/flow.STEPS))
    for g,lr in zip(opt.param_groups,[3e-4,VISION_LR],strict=True):
        g['lr']=lr*factor
    # Begin vision warmup at 10% of its peak to avoid losing small FP32 updates.
    opt.param_groups[1]['lr']=max(opt.param_groups[1]['lr'],1e-6)
    ids=torch.randint(len(source.ep),(32,),device='cuda').cpu().numpy()
    opt.zero_grad(set_to_none=True)
    x,y,n=source.sample(core,ids)
    loss=net['actor'].regression(x,y,flow.draws(len(ids),'cuda'))
    loss.backward()
    vis=visual_stats(net['visual'])
    assert vis['patch_grad']>0 and vis['top_grad']>0
    grad=nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
    if i==1:
        assert net['actor'].flow.spatial[1].weight.grad.norm()>0
        assert net['actor'].flow.gate.weight.grad.norm()>0
        before=[p.detach().clone() for p in net['visual'].parameters()]
    opt.step()
    if i==1:
        unchanged=[name for v,(name,p) in zip(before,net['visual'].named_parameters(),strict=True)
                   if torch.equal(v,p)]
        print('SFT visual tensors changed',197-len(unchanged),'unchanged',unchanged,flush=True)
        assert vis['active_visual']==197 and 'embeddings.patch_embedding.weight' not in unchanged
        assert 'post_layernorm.weight' not in unchanged
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.003,2/(i+1)))
    return dict(loss=float(loss.detach()),grad=float(grad),frames=n,**{k:float(v) for k,v in vis.items()})

def sft(out,cfg,core,source):
    net,ema,opt=learner(core,cfg['seed'])
    ck=start(out,'sft',net,opt,cfg)
    if ck:
        ema.load_state_dict(ck['ema'])
    else:
        torch.cuda.manual_seed(cfg['seed'])
    rows=ck.get('rows',[])
    begin=ck.get('step',0)
    del ck
    values=[]
    tic=clock()
    for i in range(begin+1,flow.STEPS+1):
        values.append(fit(core,source,net,ema,opt,i))
        if i in (1,10) or i%100==0 or i==flow.STEPS:
            metrics={k:sum(v[k] for v in values)/len(values) for k in values[0]}
            rows.append(dict(step=i,**metrics,steps_s=len(values)/(clock()-tic),
                             peak_MiB=torch.cuda.max_memory_allocated()/2**20))
            checkpoint(out,'sft',i,net,opt,cfg,rows,ema=ema.state_dict())
            print('SFT',rows[-1],flush=True)
            values=[]
            tic=clock()
    atomic(out/'sft-final.pt',dict(policy=ema.state_dict(),spec=cfg),True)

@torch.no_grad()
def final_demos(core,source):
    # After the joint EMA is fixed, form the PPO anchor from its own visual weights.
    assert not any(p.requires_grad for p in core.visual.parameters())
    def fresh(split,j):
        assert split=='demo'
        x=source.rgb[j*256:(j+1)*256]
        return {'grid':torch.cat([visual_grid(core.visual,raw) for raw in x.split(32)])}
    with patch.object(flow,'load',fresh):
        return flow.demos(core)

def main(rank):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed=SEEDS[rank]
    out=ROOT/'runs'/str(seed)
    receipt=read(out/'world-done.json')
    assert receipt['config']==config(seed) and receipt['cal']==sha(out/'cal-10.pt')
    m=model(seed)
    m.load_state_dict(torch.load(out/'cal-10.pt',map_location='cpu',weights_only=True),strict=True)
    core=Core(m)
    source=Demonstrations()
    cfg=dict(seed=seed,world=receipt['cal'],source=DATA,code=sha(__file__),
             steps=flow.STEPS,batch=32,execute=flow.STRIDE,predict=flow.K,
             vision_lr=VISION_LR,visual_parameters=86433024,mode='D')
    if not (out/'sft-final.pt').exists():
        sft(out,cfg,core,source)
    actor=flow.Actor(seed).cuda().eval()
    ck=torch.load(out/'sft-final.pt',map_location='cpu',weights_only=True)
    assert ck['spec']==cfg and read(out/'sft.json')['step']==flow.STEPS
    net=nn.ModuleDict(dict(actor=actor,visual=core.visual))
    net.load_state_dict(ck['policy'],strict=True)
    del net,ck
    core.visual.eval().requires_grad_(False)
    pool=flow.Pool(4)
    try:
        with patch.object(flow,'encode',visual_grid):
            flow.evaluate(out,pool,core,actor,'sft')
            cfg=dict(**cfg,parent=sha(out/'sft-final.pt'),iters=flow.ITERS)
            demo=final_demos(core,source)
            flow.ppo(out,cfg,core,actor,demo,pool)
            flow.evaluate(out,pool,core,actor,'rl')
    finally:
        pool.close()
    atomic(out/'complete.json',dict(**cfg,final=sha(out/'rl-final.pt')))

if __name__=='__main__':
    main(int(sys.argv[1]))
