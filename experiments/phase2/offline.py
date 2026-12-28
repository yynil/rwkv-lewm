"""Paired physical readouts and open-loop prediction, no teacher forcing after rollout begins."""
import json,time
import torch,numpy as np
from validation import gpu,chunks,acts,ridge,features,calibration,encode,lookup,summary,error
from arms import PushModel,ARMS
from dynamics import map_state,branch
from pair import writejson,atomic
from push_data import RUN,Push

def load(name):
    m=PushModel(name.startswith('R'))
    m.load_state_dict(torch.load(RUN/f'cal-10-{name}.pt',map_location='cpu',weights_only=True))
    return m.cuda().eval()

def modes(m):
    return ('slide','carry','reset') if m.dynamics.rwkv else ('slide',)

def advance(m,mode,past,z,a):
    if mode=='carry':
        y,s=m.predict(z[:,None],m.action_encoder(a[:,None]),past)
        return y[:,0],s
    zs,ac=z[:,None],a[:,None]
    if mode=='slide' and past is not None:
        zs,ac=[torch.cat([v,w],1) for v,w in zip(past,(zs,ac))]
    y=m.predict(zs,m.action_encoder(ac))[0][:,-1]
    return y,(zs[:,-2:],ac[:,-2:]) if mode=='slide' else None

def fork(mode,past,n):
    if past is None:return None
    if mode=='carry':return branch(past,n)
    return tuple(t.repeat_interleave(n,0) for t in past)

def project_state(state):
    # Fixed, label-free readout of the last value-by-key matrix. Previous shift tokens excluded.
    s=state[-1][0]
    v=torch.ones(64,device=s.device)
    v[1::2]=-1
    return (s@v).flatten(1)

def probe_fit(m,d,tr,zt):
    # State after transitions 0,1, before seeing z_2. Probe width is the same in both arms.
    memory=[]
    for i,x in zip(chunks(tr),chunks(zt)):
        _,s=m.dynamics(x[:,:2],cond=m.action_encoder(acts(d,i,2)))
        memory.append(project_state(s))
    mem=torch.cat(memory)
    mean,std=mem.mean(0),mem.std(0).clamp_min(1.e-6)
    x=zt[:,2]
    scale=x.std(0).mean()
    design=lambda cur,v:torch.cat([cur,(v-mean)/std*scale],1)
    target=features(d,tr+10)
    combined=ridge(design(x,mem),target)
    base=ridge(x,target)
    def measure(cur,s,gt):
        v=project_state(s)
        def distances(y):
            delta=torch.atan2(y[:,4],y[:,5])-torch.atan2(gt[:,4],gt[:,5])
            return torch.stack([(y[:,2:4]-gt[:,2:4]).norm(dim=1),
              torch.rad2deg(torch.atan2(delta.sin(),delta.cos()).abs()),(y[:,6:]-gt[:,6:]).norm(dim=1)],1)
        return torch.stack([distances(base(cur)),distances(combined(design(cur,v))),
                            distances(combined(design(cur,v.roll(1,0))))],1)
    return measure

def rollout(m,d,z,val,mode,read,probe=None):
    # Independently stream five phases per trajectory. Branch from state BEFORE consuming current frame.
    starts=np.unique(val-d.steps[val]+d.steps[val]%5)
    lengths=(d.remain[starts]-20)//5+3
    assert int((lengths-2).sum())==len(val)
    metrics={h:[] for h in (1,3,5,10)}
    probe_out=[]
    for group in chunks(np.argsort(-d.remain[starts]),384):
        past=None
        for t in range(int(lengths[group[0]])):
            group=group[lengths[group]>t]
            if past is not None:
                past=map_state(past,lambda x:x[:len(group)]) if mode=='carry' else tuple(x[:len(group)] for x in past)
            i=starts[group]+t*5
            cur=z[gpu(i)]
            if t>=2 and probe is not None:probe_out.append(probe(cur,past,features(d,i)))
            pred,past=advance(m,mode,past,cur,acts(d,i,1)[:,0])
            if t<2:continue
            sim=past
            # Each future branch uses only predicted Z and the recorded controls.
            for h in range(1,11):
                n=int(np.sum(d.remain[i]>5*h))
                if not n:break
                j=i[:n]
                if h>1:
                    if sim is not None:
                        sim=map_state(sim,lambda x:x[:n]) if mode=='carry' else tuple(x[:n] for x in sim)
                    pred,sim=advance(m,mode,sim,pred[:n],acts(d,j+5*(h-1),1)[:,0])
                if h in metrics:
                    e=error(pred[:n],cur[:n],z[gpu(j+5*h)],read,features(d,j+5*h))
                    metrics[h].append((j,e))
    result={}
    for h,rows in metrics.items():
        ix=np.concatenate([i for i,_ in rows])
        assert np.array_equal(np.sort(ix),val[d.remain[val]>10+5*h]+10)
        err=torch.cat([x for _,x in rows])
        result[str(h)]=summary(err)
        families=d.family[d.ids[ix]]
        a=err.cpu().numpy()
        result[str(h)]['by_family']={str(k):a[families==k].mean(0).tolist() for k in np.unique(families)}
    if probe_out:
        result['probe']=dict(zip(['z','z_plus_matrix','permuted_matrix'],torch.cat(probe_out).mean(0).tolist()))
    return result

@torch.no_grad()
def main():
    assert (RUN/'train_complete.json').exists()
    d=Push()
    tr,ti=calibration(d)
    vi=np.flatnonzero(np.isin(d.ids,d.episodes['val']))
    for name in ARMS:
        m=load(name)
        if all((RUN/f'offline-{name}-{mode}.json').exists() for mode in modes(m)):continue
        z=lookup(m,d,encode(m,d,vi),vi)
        zt=m.projector(encode(m,d,ti))
        read=ridge(zt,features(d,ti))
        for mode in modes(m):
            dest=RUN/f'offline-{name}-{mode}.json'
            if dest.exists():continue
            probe=probe_fit(m,d,tr,zt.view(-1,4,192)) if mode=='carry' else None
            row=rollout(m,d,z,d.splits['val'],mode,read,probe)
            print(time.ctime(),name,mode,row['5']['relative'],row.get('probe'))
            writejson(dest,row)
        del m,z
if __name__=='__main__':main()
