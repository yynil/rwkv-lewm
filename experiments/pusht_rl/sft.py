"""Train the chunk policy by flow matching on fixed Hybrid representations."""
import copy,math,sys
from pathlib import Path
import torch
from common import checkpoint,start,clock,spec,digest,save
from policy import Flow
from features import DATA

def train(seed,steps=20000,batch=64):
    out=Path('runs')/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    cache=DATA/'features.pt'
    cfg=dict(**spec(seed,['policy','sft','features','vision','common']),features=digest(cache),steps=steps,batch=batch)
    x,y=torch.load(cache,map_location='cuda',weights_only=True)
    assert len(x)==len(y)==25650 and x.isfinite().all() and y.isfinite().all()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    model=Flow().cuda()
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.001,fused=True)
    ck=start(out,'sft',model,opt,cfg)
    if ck: ema.load_state_dict(ck['ema'])
    rows=ck.get('rows',[])
    print('SFT',seed, 'steps',steps,'trainable',sum(p.numel() for p in model.parameters()))
    t=clock()
    metrics=[]
    for i in range(ck.get('step',0)+1,steps+1):
        lr=.0003*min(1,i/500)*(.55+.45*math.cos(math.pi*i/steps))
        opt.param_groups[0]['lr']=lr
        ids=torch.randint(len(x),(batch,),device='cuda')
        opt.zero_grad(set_to_none=True)
        loss=model.loss(x[ids],y[ids])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        torch._foreach_lerp_(list(ema.parameters()),[p.detach() for p in model.parameters()],max(.003,2/(i+1)))
        metrics.append(torch.stack([loss.detach(),norm]))
        if i in (1,100) or i%500==0 or i==steps:
            stats=torch.stack(metrics).mean(0).tolist()
            elapsed=clock()-t
            row=dict(step=i,loss=stats[0],grad=stats[1],lr=lr,seconds=elapsed,steps_s=len(metrics)/elapsed,
                     peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            print(row)
            rows.append(row)
            checkpoint(out,'sft',i,model,opt,cfg,rows,ema=ema.state_dict())
            t=clock()
            metrics=[]
    if not (out/'sft-final.pt').exists():
        save(out/'sft-final.pt',dict(policy=ema.state_dict(),spec=cfg))

if __name__=='__main__':
    train(int(sys.argv[1]))
