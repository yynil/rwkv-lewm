"""Hybrid full-BPTT world model on frozen SmolVLA visual grids."""
import sys, time, copy, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
import curriculum as cur
from engine import optimizer
from regularize import PackedBridge
from metrics import moments, spectrum
from validation import bnfit
from tower import ROOT, BANK, CACHE, identity, sha, load, atomic, read, manifests
from common import checkpoint, start

SEEDS = (1000,2000,3000,4000)
cur.ROLLOUT = 64
cur.TEACHER = 16
spec = read(BANK/'spec.json')
assert sha(BANK/'spec.json')==read(BANK/'complete.json')['spec']
MU, STD = [torch.tensor(spec['data'][k],dtype=torch.float32).repeat(5)
           for k in ('action_mean','action_std')]
assert cur.hm.SIG_WEIGHT==0.015 and cur.hm.SADL==0.01

class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Sequential(nn.LayerNorm(768),nn.Linear(768,192),nn.GELU())
        self.pool = nn.Sequential(nn.Flatten(),nn.Linear(16*192,192),nn.LayerNorm(192))

    def forward(self, grid):
        return self.pool(self.token(grid.float()))

class Update(cur.Update):
    def encode(self, raw):
        return self.m.encoder(raw.to(self.device))

def model(seed, device='cuda'):
    m = cur.hm.Model('Hybrid',device)
    torch.manual_seed(seed)
    m.encoder = Spatial().to(device)
    assert m.dynamics.layout=='RRRLRRRL' and m.intent_actor.core.dynamics is m.dynamics
    return m

def normalized(a):
    return (a.float()-MU)/STD

def batch(ids, length, anchor, rows):
    grids, actions = [], []
    for code in ids:
        i,lo = divmod(int(code),256)
        obj = load('train',i)
        assert obj['source']==rows[i]['sha'] and lo+length<=256 and lo%length==0
        grids.append(obj['grid'][lo:lo+length+1].clone())
        actions.append(obj['actions'][lo:lo+length])
    x = torch.stack(grids,1).flatten(0,1)
    a = normalized(torch.stack(actions,1).flatten(0,1))
    assert a.isfinite().all() and len(set(ids))==len(ids)
    b = cur.Batch(ids,(len(ids),)*(length+1),x,a)
    b.anchor = anchor
    return b

def make(seed):
    torch.use_deterministic_algorithms(True)
    m = model(seed)
    opt = optimizer(m)
    bridge = PackedBridge(cur.TimeSIG(17,1024)).cuda()
    bridge.output_weight = cur.hm.SIG_WEIGHT
    gen = torch.Generator(device='cuda').manual_seed(49317)
    torch.manual_seed(seed+37)
    return m,opt,bridge,gen

def update(state,b,check):
    m,opt,reg,gen = state
    u = Update(m,opt,reg,gen,b,(-MU/STD).cuda(),check)
    u.chunk = 1024
    row = u.run()
    assert abs(row['sadl']-0.01*row['sadl_raw'])<1e-5
    row['adapter_grad'] = row.pop('encoder_grad')
    return row

def config(seed):
    return dict(seed=seed,visual=identity(),code=sha(__file__),curriculum=sha(cur.__file__),
                model=sha(cur.hm.__file__),layout='RRRLRRRL',steps=264,stages=list(cur.LENGTHS),
                batch=128,sig=0.015,sadl=0.01,local=0.1,goal=0.05,rollout_tile=cur.ROLLOUT,
                teacher_tile=cur.TEACHER,lr=5e-5,clip=1,shared_base_seed=3072,
                adapter_seed=seed,projection_seed=49317,torch=str(torch.__version__))

def restore(out, state, cfg):
    m,opt,_,gen = state
    ck = start(out,'world',m,opt,cfg)
    if ck:
        gen.set_state(ck['sig_rng'])
    return ck.get('rows',[])

def commit(out,state,cfg,rows):
    m,opt,_,gen = state
    checkpoint(out,'world',len(rows),m,opt,cfg,rows,sig_rng=gen.get_state())

@torch.no_grad()
def hidden(m,grid):
    return torch.cat([m.encoder(x.cuda()) for x in grid.flatten(0,1).split(512)]).view(*grid.shape[:2],192)

@torch.no_grad()
def calibrate(m,rows):
    rng=np.random.default_rng(9943)
    ids=rng.choice(len(rows),128,replace=False)*256+rng.integers(0,4,128)*64
    b=batch(ids,64,0,rows)
    h=hidden(m,b.pixels.view(65,128,16,768)).transpose(0,1)
    bnfit(m.projector,h.reshape(-1,192))
    z=m.projector(h.reshape(-1,192)).view(128,65,192)
    u=b.actions.cuda().view(64,128,10).transpose(0,1)
    y=torch.cat([m.dynamics(v[:,:-1],cond=m.action_encoder(a))[0]
                 for v,a in zip(z.split(16),u.split(16),strict=True)])
    bnfit(m.pred_proj,y.flatten(0,1))

@torch.no_grad()
def validate(m, rows, epoch, out):
    """Use every transition from all 111 held-out paths. Keep calibration off test."""
    m = copy.deepcopy(m).eval()
    grids, actions, families = [], [], []
    for i,row in enumerate(rows['test']):
        obj=load('test',i)
        assert row['sha']==obj['source'] and len(obj['grid'])==513
        grids.append(obj['grid'])
        actions.append(obj['actions'])
        families.append(row['family'])
    h=hidden(m,torch.stack(grids))
    del grids
    a=normalized(torch.stack(actions)).cuda()
    donor=torch.arange(111,device='cuda').roll(3)
    assert all(families[i]!=families[j] for i,j in enumerate(donor.tolist()))
    for label in ['raw','cal']:
        if label=='cal':
            calibrate(m,rows['train'])
        z=m.projector(h.flatten(0,1)).reshape_as(h)
        errs={}
        for name,u in [('observed',a),('shuffled',a[donor])]:
            chunks=[]
            for x,v in zip(z.split(8),u.split(8),strict=True):
                y=m.dynamics(x[:,:-1],cond=m.action_encoder(v))[0]
                chunks.append(m.pred_proj(y.flatten(0,1)).view_as(x[:,:-1]))
            errs[name]=(torch.cat(chunks)-z[:,1:]).square().mean(-1)
        errs['persistence']=(z[:,:-1]-z[:,1:]).square().mean(-1)
        for name,u in [('free',a),('free_shuffled',a[donor])]:
            x,mem=z[:,0],None
            seq=[]
            for t in range(512):
                x,mem=cur.predict(m,x,mem,u[:,t])
                seq.append((x-z[:,t+1]).square().mean(-1))
            errs[name]=torch.stack(seq,1)
        errs['static']=(z[:,:1]-z[:,1:]).square().mean(-1)
        summary={}
        for key,v in errs.items():
            assert v.shape==(111,512) and torch.isfinite(v).all()
            summary[key]=dict(mean=float(v.mean()),late=float(v[:,256:].mean()),
                              **{f't{j}':float(v[:,j-1].mean()) for j in (1,4,8,16,32,64,128,256,512)})
        record=dict(epoch=epoch,n=56832,bn=label,H=spectrum(moments(h)),Z=spectrum(moments(z)),errors=summary)
        atomic(out/f'errors-{epoch:02}-{label}.pt',{k:v.cpu() for k,v in errs.items()},True)
        if label=='cal':
            atomic(out/f'cal-{epoch:02}.pt',m.state_dict(),True)
        atomic(out/f'val-{epoch:02}-{label}.json',record)
        print('validation',epoch,label,summary['observed']['mean'],summary['persistence']['mean'],flush=True)

def train(rank):
    seed=SEEDS[rank]
    out=ROOT/'runs'/str(seed)
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    rows=manifests()
    for i in range(4):
        assert read(CACHE/f'done-{i}.json')['spec']==identity()
    cfg=config(seed)
    state=make(seed)
    records=restore(out,state,cfg)
    print('world',seed,len(records),'parameters',sum(p.numel() for p in state[0].parameters()),flush=True)
    step=0
    for epoch,t in enumerate(cur.LENGTHS,1):
        for j,(ids,anchor) in enumerate(cur.schedule(epoch),1):
            step+=1
            if step<=len(records):
                assert records[step-1]['step']==step and records[step-1]['ids']==ids.tolist()
                continue
            tic=time.monotonic()
            b=batch(ids,t,anchor,rows['train'])
            metrics=update(state,b,j==1)
            del b
            rec=dict(step=step,epoch=epoch,batch=j,length=t,anchor=anchor,ids=ids.tolist(),
                     seconds=time.monotonic()-tic,**metrics)
            records.append(rec)
            commit(out,state,cfg,records)
            print(time.ctime(),step,epoch,j,t,metrics['loss'],metrics['pred'],rec['seconds'],flush=True)
        if not (out/f'val-{epoch:02}-cal.json').exists():
            with torch.random.fork_rng(devices=[0]):
                validate(state[0],rows,epoch,out)
    assert len(records)==step==264
    atomic(out/'world-done.json',dict(steps=step,config=cfg,cal=sha(out/'cal-10.pt')))

if __name__=='__main__':
    train(int(sys.argv[1]))
