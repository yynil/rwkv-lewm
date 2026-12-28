"""D: fully trainable SmolVLA visual tower and Hybrid JEPA, with RGB replay."""
import time,sys,copy
import numpy as np
from metrics import moments,spectrum
from validation import bnfit
from tower import BANK
from pathlib import Path
from types import SimpleNamespace
import torch
from torch.nn import functional as F
import world as base
from world import cur, MU, STD, SEEDS, manifests, read, sha, atomic
from tower import tower

ROOT=Path(__file__).resolve().parent
CHUNK=16
VISION_LR=1e-5

def visual_grid(visual,rgb):
    assert rgb.dtype==torch.uint8 and rgb.shape[1]==rgb.shape[2] and rgb.shape[-1]==3
    x=rgb.to(visual.device).permute(0,3,1,2).float()/255
    x=F.interpolate(x,(512,512),mode='bilinear',align_corners=False)*2-1
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=visual(x.bfloat16()).last_hidden_state
    assert y.shape==(len(rgb),1024,768)
    return y.view(len(rgb),4,8,4,8,768).float().mean((2,4)).reshape(len(rgb),16,768).bfloat16()

def model(seed):
    m=base.model(seed)
    with torch.random.fork_rng(devices=[0]):
        m.visual=tower('cuda').float().requires_grad_(True)
    assert sum(p.numel() for p in m.visual.parameters() if p.requires_grad)==86433024
    return m

def visual_stats(visual):
    ps=list(visual.parameters())
    assert len(ps)==197 and all(p.requires_grad and p.grad is not None for p in ps)
    norms=torch.stack([p.grad.norm() for p in ps])
    assert torch.isfinite(norms).all()
    return dict(visual_grad=norms.norm(),patch_grad=visual.embeddings.patch_embedding.weight.grad.norm(),
                top_grad=visual.post_layernorm.weight.grad.norm(),active_visual=(norms>0).sum().float())

class FullUpdate(cur.Update):
    def encode(self,raw):
        return self.m.encoder(visual_grid(self.m.visual,raw))

    def finish(self):
        self.stats.update(visual_stats(self.m.visual))
        assert self.stats['patch_grad']>0 and self.stats['top_grad']>0
        return super().finish()

def make(seed):
    torch.use_deterministic_algorithms(True)
    m=model(seed)
    opt=base.optimizer(m)
    for group in list(opt.param_groups):
        is_visual={id(p) for p in m.visual.parameters()}
        trainable=[p for p in group['params'] if id(p) in is_visual]
        group['params']=[p for p in group['params'] if id(p) not in is_visual]
        opt.add_param_group(dict(params=trainable,lr=VISION_LR,weight_decay=group['weight_decay']))
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in m.parameters()}
    bridge=base.PackedBridge(cur.TimeSIG(17,1024)).cuda()
    bridge.output_weight=cur.hm.SIG_WEIGHT
    gen=torch.Generator(device='cuda').manual_seed(49317)
    torch.manual_seed(seed+37)
    return m,opt,bridge,gen

def batch(ids,length,anchor,rows):
    return cur.make_batch(SimpleNamespace(info=base.spec['data']),rows,ids,length,anchor)

def update(state,b,check):
    m,opt,reg,gen=state
    u=FullUpdate(m,opt,reg,gen,b,(-MU/STD).cuda(),check)
    u.chunk=CHUNK
    if check:
        before=[p.detach().clone() for p in m.visual.parameters()]
    row=u.run()
    if check:
        changed=sum(not torch.equal(q,p) for q,p in zip(before,m.visual.parameters(),strict=True))
        assert changed==197,changed
        row['changed_visual']=changed
    assert abs(row['sadl']-.01*row['sadl_raw'])<1e-5
    row['adapter_grad']=row.pop('encoder_grad')
    return row

def config(seed):
    cfg=base.config(seed)
    cfg.update(mode='D',input='rgb',trainable_vision=86433024,visual_lr=VISION_LR,
               visual_chunk=CHUNK,training_sha=sha(__file__))
    return cfg

commit=base.commit
restore=base.restore

@torch.no_grad()
def hidden(m,rgb):
    return torch.cat([m.encoder(visual_grid(m.visual,x)) for x in rgb.split(32)])

@torch.no_grad()
def calibrate(m,rows):
    rng=np.random.default_rng(9943)
    ids=rng.choice(len(rows),128,replace=False)*256+rng.integers(0,4,128)*64
    b=batch(ids,64,0,rows)
    h=hidden(m,b.pixels).view(65,128,192).transpose(0,1)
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

    vectors,actions,families=[],[],[]
    for row in rows['test']:
        path=BANK/'test'/row['file']
        assert sha(path)==row['sha']
        with np.load(path) as data:
            rgb=torch.from_numpy(data['pixels'])
            assert len(rgb)==513
            vectors.append(hidden(m,rgb))
            actions.append(torch.from_numpy(data['actions']))
            families.append(row['family'])
    h=torch.stack(vectors)
    a=base.normalized(torch.stack(actions)).cuda()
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
            print('vision',step,metrics['active_visual'],metrics['visual_grad'],metrics['patch_grad'],metrics['top_grad'],flush=True)
            print(time.ctime(),step,epoch,j,t,metrics['loss'],metrics['pred'],rec['seconds'],flush=True)
        if not (out/f'val-{epoch:02}-cal.json').exists():
            with torch.random.fork_rng(devices=[0]):
                validate(state[0],rows,epoch,out)
    assert len(records)==step==264
    atomic(out/'world-done.json',dict(steps=step,config=cfg,cal=sha(out/'cal-10.pt')))

if __name__=='__main__':
    train(int(sys.argv[1]))
