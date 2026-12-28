"""The stock 300-step gym-pusht environment. Workers never receive model objects."""
import multiprocessing as mp
import numpy as np

def worker(pipe):
    import gymnasium as gym
    import gym_pusht
    from vision import pose
    envs=[]
    while True:
        msg=pipe.recv()
        if msg is None:break
        op,items,film=msg
        if op=='reset':
            while len(envs)<len(items):
                envs.append(gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos'))
                assert envs[-1].spec.max_episode_steps==300
            obs=[env.reset(seed=int(i))[0] for env,i in zip(envs,items)]
            prev=obs.copy()
            finished=[False]*len(obs)
        rows=[]
        for i,item in enumerate(items):
            frames=[]
            offset=np.zeros((8,2),np.float32)
            peak=coverage=0.
            hit=done=False
            steps=0
            if op=='step' and not finished[i]:
                for j,a in enumerate(item):
                    prev[i]=obs[i]
                    offset[j]=a-prev[i]['agent_pos']
                    obs[i],_,hit,trunc,info=envs[i].step(a)
                    coverage=info['coverage']
                    assert hit==(coverage>.95)
                    peak=max(peak,coverage)
                    steps+=1
                    if film and i==0:frames.append(obs[i]['pixels'])
                    if hit or trunc:
                        finished[i]=True
                        break
            if op=='reset' and film and i==0:frames.append(obs[i]['pixels'])
            # Only these five observation fields and previous commands enter the policy.
            rows.append((obs[i]['pixels'],obs[i]['agent_pos'],pose(obs[i]['pixels']),
                         prev[i]['agent_pos'],pose(prev[i]['pixels']),offset,
                         [steps,float(hit),peak,coverage,float(finished[i])],frames))
        pipe.send(rows)
    for env in envs:env.close()

class Pool:
    def __init__(self,n):
        self.pipes=[]
        self.processes=[]
        ctx=mp.get_context('spawn')
        for _ in range(n):
            p,c=ctx.Pipe()
            sub=ctx.Process(target=worker,args=(c,),daemon=True)
            sub.start()
            c.close()
            self.pipes.append(p)
            self.processes.append(sub)

    def call(self,op,items,film=False):
        for p,part in zip(self.pipes,np.array_split(items,len(self.pipes))):
            p.send((op,part,film))
        rows=[r for p in self.pipes for r in p.recv()]
        return [np.stack(col) for col in list(zip(*rows))[:-1]], [r[-1] for r in rows]

    def close(self):
        for p in self.pipes:
            try:p.send(None)
            except BrokenPipeError:pass
        for proc in self.processes:proc.join(5)
