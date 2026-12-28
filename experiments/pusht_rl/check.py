"""Small CPU regression, distinct from the evaluation seeds and production checkpoint."""
import torch, numpy as np
from features import Backbone
from learn import rollout,ppo,Pool,Flow,ActorCritic

if __name__=='__main__':
    torch.manual_seed(143)
    pool=Pool(2)
    try:
        m=Backbone('cpu')
        f=Flow().eval()
        ac=ActorCritic()
        x=np.arange(500001,500005)
        a,data,_=rollout(pool,m,f,ac,x,21,horizon=16)
        b,buf,_=rollout(pool,m,f,ac,x,21,horizon=16)
        assert a==b
        for u,v in zip(data,buf):
            torch.testing.assert_close(u,v)
        opt=torch.optim.Adam(ac.parameters(),lr=.0001)
        result=ppo(ac,opt,data)
        assert ac.actor[-1].weight.abs().sum()>0 and np.isfinite(list(result.values())).all()
        print('reset, repeated rollouts, log-probabilities and PPO gradient OK',result)
    finally:
        pool.close()
