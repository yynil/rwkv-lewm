"""Paired simulator study. Only executed actions and real observations modify the live history."""
from types import SimpleNamespace
import time,json
import numpy as np
import torch
from simulation import PushT,CEMSolver
from gymnasium.spaces import Box
from offline import ARMS,Push,RUN,advance,fork,load,modes
from validation import images,gpu,digest
from pair import writejson,atomic

def setup(d,i):
    # A deterministic, reachable simulator task derived from a held-out expert fragment.
    e=PushT(with_target=True)
    p=d.phys[i-10]
    e.reset(seed=int(i),options=dict(variation=[],state=p,goal_state=p))
    frames=[]
    for j in range(i-10,i):
        if (j-i)%5==0:frames.append(e.render().copy())
        e.step(d.raw[j])
    return e,frames

def make_tasks(d,per_family=3):
    rng=np.random.default_rng(6219)
    val=d.splits['val']
    choices=val[(d.steps[val]>=10)&(d.remain[val]>=26)]
    tasks=[]
    count={int(k):0 for k in np.unique(d.family[d.episodes['val']])}
    seen=set()
    for i in rng.permutation(choices):
        f=int(d.family[d.ids[i]])
        if count[f]>=per_family or d.ids[i] in seen or not np.isfinite(d.raw[i-10:i+25]).all():continue
        if np.linalg.norm(d.phys[i+25,2:4]-d.phys[i,2:4])<25:continue
        e,_=setup(d,i)
        start=e._get_obs()
        for a in d.raw[i:i+25].clip(-1,1):e.step(a)
        goal=e._get_obs()
        if np.linalg.norm(goal[2:4]-start[2:4])<25:continue
        tasks.append(dict(index=int(i),family=f,start=start.tolist(),goal=goal.tolist()))
        seen.add(d.ids[i])
        count[f]+=1
        if min(count.values())==per_family:break
    assert min(count.values())==per_family,count
    return tasks

def distance(s,g):
    delta=s[4]-g[4]
    angle=abs(np.arctan2(np.sin(delta),np.cos(delta)))
    return float(np.linalg.norm(s[:4]-g[:4])/20+angle/(np.pi/9))

def rank(x):
    x=np.asarray(x)
    return (x[:,None]>x[None]).sum(1)+.5*(x[:,None]==x[None]).sum(1)

def quality(y,true):
    a,b=rank(y),rank(true)
    rho=float(np.corrcoef(a,b)[0,1]) if a.std() and b.std() else None
    return dict(spearman=rho,regret=float(true[np.argmin(y)]-np.min(true)))

def stats(d):
    return tuple(gpu(d.info['action_'+s]).float().repeat(5) for s in ['mean','std'])

def diagnostic(d,tasks,ns=32):
    rng=np.random.default_rng(1871)
    u=rng.normal(size=(len(tasks),ns,5,10)).astype('f')
    mu,sd=stats(d)
    actions=(gpu(u)*sd+mu).clamp(-1,1).cpu().numpy()
    costs=[]
    for task,plans in zip(tasks,actions):
        row=[]
        for plan in plans:
            e,_=setup(d,task['index'])
            for a in plan.reshape(-1,2):e.step(a)
            row.append(distance(e._get_obs(),np.array(task['goal'])))
        costs.append(row)
    return u,np.array(costs)

class Cost:
    def __init__(self,m,mode,past,z,goal,d):
        self.m,self.mode,self.past,self.z,self.goal=m,mode,past,z,goal
        self.mu,self.std=stats(d)
        self.first=None
    def raw(self,x):return (x*self.std+self.mu).clamp(-1,1)
    def get_cost(self,info,u):
        if self.first is None:self.first=digest(u.cpu().numpy())
        b,n,h,c=u.shape
        acts=((self.raw(u)-self.mu)/self.std).view(b*n,h,c)
        x=self.z.repeat_interleave(n,0)
        s=fork(self.mode,self.past,n)
        for j in range(h):x,s=advance(self.m,self.mode,s,x,acts[:,j])
        return (x.view(b,n,-1)-self.goal[:,None]).square().mean(-1)

@torch.inference_mode()
def evaluate(m,mode,d,tasks,u,true,seed,ns=300,iters=30,elite=30):
    b=len(tasks)
    envs,history,goals=[],[],[]
    ii=np.array([task['index'] for task in tasks])
    for task,i in zip(tasks,ii):
        e,frames=setup(d,i)
        np.testing.assert_allclose(e._get_obs(),task['start'],atol=1e-6)
        e._set_goal_state(np.asarray(task['goal']))
        ref,_=setup(d,i)
        for a in d.raw[i:i+25].clip(-1,1):ref.step(a)
        np.testing.assert_allclose(ref._get_obs(),task['goal'],atol=1e-6)
        goals.append(ref.render().copy())
        history.append(frames)
        envs.append(e)
    def obs(frames):return m.projector(images(m,np.stack(frames)))
    def current():return obs([e.render().copy() for e in envs])
    goal=obs(goals)
    s=None
    for j in range(2):
        x=obs([f[j] for f in history])
        a=gpu(d.action[ii[:,None]-10+5*j+np.arange(5)]).reshape(b,10)
        _,s=advance(m,mode,s,x,a)
    x=current()
    model=Cost(m,mode,s,x,goal,d)
    scores=model.get_cost({},gpu(u)).cpu().numpy()
    rows=[dict(**quality(sc,gt),success=False,first_hit=None,min_distance=distance(e._get_obs(),e.goal_state))
           for sc,gt,e in zip(scores,true,envs)]
    hashes=[]
    for r in range(2):
        model=Cost(m,mode,s,x,goal,d)
        solver=CEMSolver(model,batch_size=b,num_samples=ns,var_scale=1.,n_steps=iters,topk=elite,device='cuda',seed=seed+r)
        solver.configure(action_space=Box(-1.,1.,shape=(b,2),dtype=np.float32),n_envs=b,config=SimpleNamespace(horizon=5,action_block=5))
        plan=model.raw(solver.solve({})['actions'].cuda())
        hashes.append(model.first)
        for j in range(5):
            a=plan[:,j]
            _,s=advance(m,mode,s,x,(a-model.mu)/model.std)
            for e,block,row in zip(envs,a.cpu().numpy(),rows):
                for l,act in enumerate(block.reshape(-1,2)):
                    state,_,hit,_,_=e.step(act)
                    dist=distance(state['state'],e.goal_state)
                    row['min_distance']=min(row['min_distance'],dist)
                    if hit and not row['success']:
                        row['success']=True
                        row['first_hit']=25*r+5*j+l+1
            x=current()
    return dict(rows=rows,noise=hashes)

def paired(results,tasks):
    rng=np.random.default_rng(1894)
    contrasts=[('TS-slide','T-slide'),('R-slide','T-slide'),('RS-slide','R-slide'),
               ('RS-carry','T-slide'),('RS6-carry','RS-carry'),('RS6-carry','T-slide')]
    for a in ['R','RS','RS6']:
        contrasts.extend([(a+'-carry',a+'-slide'),(a+'-carry',a+'-reset')])
    report={}
    for a,b in contrasts:
        report[a+' minus '+b]={}
        for key in ['success','spearman','regret','min_distance']:
            by_family={}
            for task,x,y in zip(tasks,results[a],results[b]):
                if x[key] is not None and y[key] is not None:
                    by_family.setdefault(task['family'],[]).append(float(x[key])-float(y[key]))
            delta=np.array([np.mean(v) for v in by_family.values()])
            if len(delta):
                boot=rng.choice(delta,size=(5000,len(delta))).mean(1)
                report[a+' minus '+b][key]=dict(n=len(delta),difference=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
    return report

def main():
    assert (RUN/'train_complete.json').exists()
    d=Push()
    root=RUN/'cem'
    root.mkdir(exist_ok=True)
    path=root/'tasks.json'
    if not path.exists():writejson(path,make_tasks(d))
    tasks=json.loads(path.read_text())
    path=root/'ranking.npz'
    if not path.exists():
        u,true=diagnostic(d,tasks)
        atomic(path,lambda f:np.savez(f,u=u,true=true))
    data=np.load(path)
    u,true=data['u'],data['true']
    results={}
    shared={}
    for name in ARMS:
        m=load(name)
        for mode in modes(m):
            key=name+'-'+mode
            results[key]=[]
            for j in range(0,len(tasks),4):
                path=root/f'{key}-{j:03}.json'
                if not path.exists():
                    out=evaluate(m,mode,d,tasks[j:j+4],u[j:j+4],true[j:j+4],4001+j)
                    writejson(path,out)
                out=json.loads(path.read_text())
                assert shared.setdefault(j,out['noise'])==out['noise']
                results[key]+=out['rows']
            print(time.ctime(),key,sum(t['success'] for t in results[key]),len(tasks))
    means={name:{k:float(np.mean(vals)) if (vals:=[r[k] for r in rows if r[k] is not None]) else None
           for k in ['success','spearman','regret','min_distance']} for name,rows in results.items()}
    writejson(RUN/'complete.json',dict(n=len(tasks),means=means,paired=paired(results,tasks),wall=time.time()))

if __name__=='__main__':main()
