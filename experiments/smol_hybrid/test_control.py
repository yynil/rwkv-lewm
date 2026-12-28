"""Temporary test of feature extraction, SFT, simulator stepping and PPO."""
from control import *
import tempfile

def check():
    torch.set_num_threads(1)
    core=Core(model(1000))
    demo=demos(core)
    print('demo',demo[0].shape,demo[1].shape)
    actor=Actor(1000).cuda()
    ema=copy.deepcopy(actor).requires_grad_(False)
    opt=torch.optim.AdamW(actor.parameters(),lr=.0003,weight_decay=.001,fused=True)
    print('SFT',fit(actor,ema,opt,demo,1))
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        checkpoint(out,'sft',1,actor,opt,{},[],ema=ema.state_dict())
        v=fit(actor,ema,opt,demo,2)
        expected=copy.deepcopy(ema.state_dict())
        ema.load_state_dict(start(out,'sft',actor,opt,{})['ema'])
        assert torch.equal(v,fit(actor,ema,opt,demo,2))
        assert all(torch.equal(t,expected[k]) for k,t in ema.state_dict().items())
    anchor=copy.deepcopy(actor).requires_grad_(False)
    net=nn.ModuleDict(dict(actor=actor,critic=Value().cuda()))
    opt=torch.optim.Adam(net.parameters(),lr=2e-6)
    pool=Pool(2)
    try:
        for label in ('clean','dark','shadow','noise'):
            rows,frames=rollout(pool,core,actor,[600000,600001],123,condition=label,horizon=10,film=True)
            print(label,len(rows),len(frames[0]))
        info,buf=rollout(pool,core,actor,[600002,600003],124,critic=net['critic'],horizon=15)
        print('ppo',update(net,anchor,opt,buf,demo,rounds=1))
    finally:
        pool.close()
    print('PASS',sum(p.numel() for p in core.m.parameters()),sum(p.numel() for p in actor.parameters()))
if __name__=='__main__':
    from pathlib import Path
    check()
