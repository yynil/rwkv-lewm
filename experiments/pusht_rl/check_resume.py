"""Read a committed SFT checkpoint and replay the same optimizer update twice."""
import sys
from pathlib import Path
import torch
from policy import Flow

def replay(ck,x,y):
    f=Flow().cuda()
    f.load_state_dict(ck['model'])
    opt=torch.optim.AdamW(f.parameters(),fused=True)
    opt.load_state_dict(ck['opt'])
    torch.set_rng_state(ck['rng'])
    torch.cuda.set_rng_state(ck['gpu'])
    step=ck['step']+1
    import math
    opt.param_groups[0]['lr']=.0003*min(1,step/500)*(.55+.45*math.cos(math.pi*step/20000))
    ids=torch.randint(len(x),(64,),device='cuda')
    loss=f.loss(x[ids],y[ids])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(f.parameters(),5.,error_if_nonfinite=True)
    opt.step()
    return [p.detach().clone() for p in f.parameters()]

if __name__=='__main__':
    torch.set_float32_matmul_precision('high')
    x,y=torch.load('data/features.pt',map_location='cuda',weights_only=True)
    p=Path(sys.argv[1])
    a,b=[replay(torch.load(p,weights_only=True,map_location='cpu'),x,y) for _ in range(2)]
    assert all(torch.equal(u,v) for u,v in zip(a,b))
    print('Independent checkpoint reloads agree on one optimizer update')
