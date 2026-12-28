"""Shared causal features for offline demonstrations and closed-loop inference."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from frozen import load_model
from vision import pose, D

K = 8
SOURCE = "0aa52fdc33d04d863fe522a2b3ae3d91c48cbec8ced42f7d0ecbd77a66b00220"
DATA = Path("data")
SCALE = torch.tensor([28.,37.,46.,55.,65.,75.,85.,95.])
G = 32
DIM = G+384

def geometry(p, b, p0, b0, prev):
    # Positions in the simulator's 512-unit workspace, relative to the fixed goal.
    goal = p.new_tensor([256-D/2**.5, 256+D/2**.5])
    obj, direction = b[:,:2], b[:,2:]
    ortho = torch.stack([-direction[:,1],direction[:,0]],-1)
    rel = p-obj
    delta = goal-obj
    def body(z):
        return torch.stack([(z*direction).sum(-1),(z*ortho).sum(-1)],-1)
    theta = body(p.new_tensor([2**-.5,2**-.5]))
    r = rel.norm(dim=-1,keepdim=True)
    dist = delta.norm(dim=-1,keepdim=True)
    v = torch.cat([(p-256)/140,delta/100,direction,theta,rel/100,body(rel)/70,body(delta)/90,
                   rel/(r+1),delta/(dist+5),r/100,dist/100,(p-p0)/20,(obj-b0[:,:2])/10,
                   (direction-b0[:,2:])*5,(prev-p)/25,(delta/20).tanh(),(body(rel)/40).tanh()],-1)
    assert v.size(-1)==G
    return v.clamp(-4,4)

class Backbone:
    def __init__(self,device):
        path=DATA/'cal-10-B.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==SOURCE
        self.device=device
        self.m=load_model(path,'Hybrid','cpu').to(device)
        assert self.m.dynamics.layout=='RRRLRRRL'
        self.mem=None

    @torch.no_grad()
    def encode(self, img):
        x=img.to(self.device).permute(0,3,1,2).float()/255
        x=F.interpolate(x,(224,224),mode='bilinear',align_corners=False,antialias=True)
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
            h=self.m._encoder_forward(x)
        return self.m.projector(h.float())

    @torch.no_grad()
    def transition(self,z,offsets):
        # Map absolute targets to the original 5 relative actions in the dynamics interface.
        idx=[0,2,4,5,7]
        u=(offsets[:,idx]/100-offsets.new_tensor([-.00720089,.00606248]))/offsets.new_tensor([.21170561,.20787939])
        enc=self.m.action_encoder(u.flatten(1))
        y,self.mem=self.m.dynamics.step(z,self.mem,enc)
        return y

    def combine(self,geo,z,mem):
        return torch.cat((geo,F.layer_norm(z,(192,)),mem),-1)

@torch.no_grad()
def demos(core):
    path=DATA/'features.pt'
    if path.exists():
        return torch.load(path,weights_only=True,map_location=core.device)
    data=np.load(DATA/'train.npz')
    rgb=np.memmap(DATA/'rgb.bin',np.uint8,mode='c',shape=(25650,96,96,3))
    step,ep=data['frame'],data['ep']
    assert len(ep)==len(rgb) and len(set(ep))==206
    p,a=[torch.tensor(data[k],device=core.device) for k in ('pos','act')]
    b=torch.tensor(np.stack([pose(im) for im in rgb]),device=core.device)
    z=torch.cat([core.encode(chunk) for chunk in torch.from_numpy(rgb).split(128)])
    print('Encoded',len(z),'demonstration frames',flush=True)
    prev=np.arange(len(ep))-(step>0)
    prevact=torch.where(torch.tensor(step==0,device=p.device)[:,None],p,a[prev])
    geo=geometry(p,b,p[prev],b[prev],prevact)
    mem=torch.zeros_like(z)
    ends=np.flatnonzero(np.r_[np.diff(ep)!=0,True])
    starts=np.flatnonzero(step<K)
    last=ends[ep[starts]]
    core.mem=None
    count=0
    for t in range(0,int(step.max()),K):
        valid=starts+t+K<=last
        if not valid.any():break
        j=np.where(valid,starts+t,0)
        seq=j[:,None]+np.arange(K)
        h=core.transition(z[j],a[seq]-p[seq])
        mem[j[valid]+K]=h[valid]
        count+=valid.sum()
    assert count==int((step>=K).sum())
    # Replicate the final expert target in the final partial chunk, never another trajectory.
    idx=np.minimum(np.arange(len(ep))[:,None]+np.arange(K),ends[ep,None])
    assert np.all(ep[idx]==ep[:,None])
    targets=((a[idx]-p[:,None])/SCALE.to(p.device)[None,:,None]).flatten(1)
    obs=core.combine(geo,z,mem)
    assert obs.shape==(25650,DIM) and all(torch.isfinite(q).all() for q in (obs,targets))
    core.mem=None
    torch.save((obs.cpu(),targets.cpu()),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    return obs,targets
