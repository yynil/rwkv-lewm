"""No gradients, no changes to training BN buffers or RNG. Metrics use every legal held-out window."""
import time,copy
import numpy as np
import torch
from pair import atomic,writejson
from windows import prepare,digest
from push_data import RUN
from arms import ARMS
from metrics import moments,spectrum
from dynamics import map_state

def gpu(x):return torch.as_tensor(x,device='cuda')
def chunks(x,n=512):
    for j in range(0,len(x),n):yield x[j:j+n]
def images(m,x):
    pix=prepare((torch.as_tensor(x)[:,None],torch.zeros(1)))['pixels'][:,0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return m._encoder_forward(pix).float()
@torch.no_grad()
def encode(m,d,ii):
    # CLS may still be a view of the entire ViT sequence. Retain only its 192 values.
    result=torch.empty((len(ii),192),device='cuda',dtype=torch.float32)
    offset=0
    for i in chunks(ii,256):
        cls=images(m,np.stack([d.frames.get(j) for j in i]))
        dest=result[offset:offset+len(i)]
        assert cls.shape==dest.shape and cls.dtype==dest.dtype
        dest.copy_(cls)
        if offset==0:
            assert torch.equal(dest,cls)
            print(time.ctime(),'CLS batch storage bytes',cls.untyped_storage().nbytes(),
                  'retained bytes',cls.numel()*cls.element_size(),flush=True)
        del cls
        offset+=len(i)
        if offset%65536==0 or offset==len(ii):
            print(time.ctime(),'encoded',offset,'of',len(ii),'allocated MiB',
                  round(torch.cuda.memory_allocated()/2**20),flush=True)
    assert offset==len(ii)
    return result
def acts(d,i,n):
    return gpu(d.action[i[:,None]+np.arange(5*n)]).view(len(i),n,10)
def bnfit(head,x):
    fc,bn=head.net[:2]
    v,mu=torch.var_mean(fc(x),dim=0)
    bn.running_mean.copy_(mu)
    bn.running_var.copy_(v)

def calibrate(m,d,tr,h):
    bnfit(m.projector,h)
    z=m.projector(h).view(-1,4,192)
    hidden=[]
    for i,x in zip(chunks(tr),chunks(z)):
        hidden.append(m.dynamics(x[:,:3],cond=m.action_encoder(acts(d,i,3)))[0])
    bnfit(m.pred_proj,torch.cat(hidden).reshape(-1,192))

def features(d,i):
    p=gpu(d.phys[i]).float()
    return torch.cat((p[:,:4],p[:,4:5].sin(),p[:,4:5].cos(),p[:,5:]),1)

def ridge(x,y):
    x,y=x.double(),y.double()
    mx,my=x.mean(0),y.mean(0)
    x=x-mx
    g=x.T@x
    w=torch.linalg.solve(g+.001*g.diag().mean()*torch.eye(len(g),device=g.device),x.T@(y-my))
    return lambda a:(a-mx.float())@w.float()+my.float()

def error(pred,cur,tgt,read,phys):
    y=read(pred)
    theta=lambda v:torch.atan2(v[:,4],v[:,5])
    a=theta(y)-theta(phys)
    return torch.stack([(pred-tgt).square().mean(-1),(cur-tgt).square().mean(-1),
           (y[:,:2]-phys[:,:2]).norm(dim=1),(y[:,2:4]-phys[:,2:4]).norm(dim=1),
           torch.rad2deg(torch.atan2(a.sin(),a.cos()).abs()),(y[:,6:]-phys[:,6:]).norm(dim=1)],1)
def summary(x):
    r=dict(zip(['mse','persistence','agent_px','block_px','angle_deg','velocity'],x.double().mean(0).tolist()))
    r.update(n=len(x),relative=r['mse']/max(r['persistence'],1.e-24))
    return r

def shuffled_indices(val):
    # Same derangement of final action blocks, retaining true earlier history.
    rng=np.random.default_rng(5103)
    perm=rng.permutation(len(val))
    wrong=val.copy()
    wrong[perm]=val[np.roll(perm,1)]
    return wrong

def slide(m,d,z,val,read):
    out=[]
    for i,j in zip(chunks(val),chunks(shuffled_indices(val))):
        a=acts(d,i,3)
        wrong_a=a.clone()
        wrong_a[:,2]=acts(d,j+10,1)[:,0]
        ctx=z[gpu(i[:,None]+np.arange(0,15,5))]
        y=m.predict(ctx,m.action_encoder(a))[0][:,-1]
        v=m.predict(ctx,m.action_encoder(wrong_a))[0][:,-1]
        target=z[gpu(i+15)]
        err=error(y,ctx[:,-1],target,read,features(d,i+15))
        out.append(torch.cat([err,(v-target).square().mean(1,keepdim=True)],1))
    x=torch.cat(out)
    return dict(**summary(x[:,:6]),shuffled=float(x[:,6].mean()))

def streaming(m,d,z,val,read):
    # One independent live state per episode and sampling phase, in chronological order.
    begins=np.unique(val-d.steps[val]+d.steps[val]%5)
    count=(d.remain[begins]-20)//5+3
    assert int((count-2).sum())==len(val)
    rows=[]
    wrong=shuffled_indices(val)
    for group in chunks(np.argsort(-count),512):
        s=None
        for t in range(int(count[group[0]])):
            group=group[count[group]>t]
            i=begins[group]+t*5
            s=map_state(s,lambda x:x[:len(i)])
            before=s
            y,s=m.predict(z[gpu(i)][:,None],m.action_encoder(acts(d,i,1)),before)
            if t>=2:
                pos=np.searchsorted(val,i-10)
                assert np.array_equal(val[pos],i-10)
                shuffled=acts(d,wrong[pos]+10,1)
                other,_=m.predict(z[gpu(i)][:,None],m.action_encoder(shuffled),before)
                target=z[gpu(i+5)]
                err=error(y[:,0],z[gpu(i)],target,read,features(d,i+5))
                rows.append(torch.cat([err,(other[:,0]-target).square().mean(1,keepdim=True)],1))
    x=torch.cat(rows)
    return dict(**summary(x[:,:6]),shuffled=float(x[:,6].mean()))

def calibration(d):
    tr=np.random.default_rng(991).choice(d.splits['train'],8192,replace=False)
    return tr,(tr[:,None]+np.arange(0,20,5)).flatten()
def lookup(m,d,h,ii):
    z=torch.empty(len(d.ids),192,device='cuda')
    z[gpu(ii)]=torch.cat([m.projector(x) for x in chunks(h,4096)])
    return z

@torch.no_grad()
def validate(d,p,epoch):
    tr,ti=calibration(d)
    ii=np.flatnonzero(np.isin(d.ids,d.episodes['val']))
    val=d.splits['val']
    for name,model in zip(ARMS,p.models):
        if all((RUN/f'{stem}-{epoch:02}-{name}{suffix}').exists() for stem,suffix in
               [('val','-raw.json'),('val','-cal.json'),('cal','.pt')]):
            continue
        print(time.ctime(),'validation',epoch,name,flush=True)
        for mode in ['raw','cal']:
            path=RUN/f'val-{epoch:02}-{name}-{mode}.json'
            if mode=='raw':
                m=copy.deepcopy(model).eval()
                h=encode(m,d,ii)
                ht=encode(m,d,ti)
                hs=spectrum(moments(h))
            if mode=='cal':calibrate(m,d,tr,ht)
            if path.exists() and (mode=='raw' or (RUN/f'cal-{epoch:02}-{name}.pt').exists()):continue
            z=lookup(m,d,h,ii)
            read=ridge(m.projector(ht),features(d,ti))
            row=dict(epoch=epoch,arm=name,bn=mode,train_probe_hash=digest(tr),calibration_windows=len(tr),
                 H=hs,Z=spectrum(moments(z[gpu(ii)])),slide=slide(m,d,z,val,read))
            if m.dynamics.rwkv:row['carry']=streaming(m,d,z,val,read)
            writejson(path,row)
            print(time.ctime(),path.name,row['slide'],row.get('carry'))
            if mode=='cal':
                atomic(RUN/f'cal-{epoch:02}-{name}.pt',lambda f:torch.save(m.state_dict(),f))
            del z
        del m,h,ht
