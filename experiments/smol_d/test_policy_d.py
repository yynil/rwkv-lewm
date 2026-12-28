"""Disposable SFT test. No production weights or fixed test start is used."""
import tempfile
from pathlib import Path
import policy_d as d
import torch

def check():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    core=d.Core(d.model(1000))
    source=d.Demonstrations()
    net,ema,opt=d.learner(core,1000)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)
        r=d.fit(core,source,net,ema,opt,1)
        print('SFT step',r,'peak MiB',torch.cuda.max_memory_allocated()/2**20,flush=True)
        d.checkpoint(out,'sft',1,net,opt,{},[r],ema=ema.state_dict())
        ref=d.fit(core,source,net,ema,opt,2)
        expected={k:v.cpu() for k,v in ema.state_dict().items()}
        ema.load_state_dict(d.start(out,'sft',net,opt,{})['ema'])
        trial=d.fit(core,source,net,ema,opt,2)
        assert ref==trial and all(torch.equal(v.cpu(),expected[k]) for k,v in ema.state_dict().items())
        print('SFT exact replay passed',trial,flush=True)
    core.visual.requires_grad_(False).eval()
    pool=d.flow.Pool(2)
    try:
        with d.patch.object(d.flow,'encode',d.visual_grid):
            rows,frames=d.flow.rollout(pool,core,net['actor'],[600000,600001],123,horizon=10,film=True)
            assert len(rows)==2 and len(frames[0])==11
            print('online pass')
    finally:
        pool.close()

if __name__=='__main__':
    check()
