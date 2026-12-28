"""Strictly paired PushT training. Same sample order, update count and train-only stats."""
import copy,math,time
import torch
from torch import nn
from torch.nn import functional as F
from pair import Pair,SEED,SIG_SEED,rwkv_lewm_loss,SIGReg,CanonicalCapacityMatching
from metrics import scalar_metrics
from rwkv_lewm.encoders import build_vit_encoder
from rwkv_lewm.model import RWKVLeWorldModel
from rwkv_lewm.modules import MLP,SequenceMLP,LeWMActionEncoder
from dynamics import Dynamics,reset_rows
from push_data import REV

ARMS=('T','TS','R','RS','RS6')
SADL=('TS','RS','RS6')
class PushModel(RWKVLeWorldModel):
    def __init__(self,is_r):
        # Construct shared modules first so every matching component has the same initial values.
        encoder=build_vit_encoder()
        projector=MLP(192,2048,192,nn.BatchNorm1d)
        projection=SequenceMLP(192,2048,192,nn.BatchNorm1d)
        actions=LeWMActionEncoder(10,192)
        super().__init__(encoder=encoder,action_encoder=actions,projector=projector,pred_proj=projection,
          dynamics=Dynamics(is_r),token_fusion='latent_identity',action_modulation='adaln',
          residual_prediction=False,normalize_embeddings=False,rollout_history_size=3)
        self.encoder_amp=True
        self.encoder_chunk=0

    @torch.no_grad()
    def warm(self,batch):
        # One preceding three-block segment, never a state belonging to another random example.
        # Detached TBPTT boundary. Do not update training BN buffers with prefix frames.
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=self._encoder_forward(batch['prior'].flatten(0,1)).float()
        fc,bn,act,last=self.projector.net
        x=fc(h)
        mask=batch['valid'].repeat_interleave(3).float()[:,None]
        n=mask.sum().clamp_min(1.)
        mu=(x*mask).sum(0)/n
        var=((x-mu).square()*mask).sum(0)/n
        x=F.batch_norm(x,mu,var,bn.weight,bn.bias,training=False,eps=bn.eps)
        z=last(act(x)).view(-1,3,192)
        _,s=self.dynamics(z,cond=self.action_encoder(batch['pa']))
        return reset_rows(s,~batch['valid'])

class Context:
    # Adapt the original lewm_context objective without implicit mutable state on the model.
    def __init__(self,model,state):
        self.encode=model.encode
        self.predict=lambda z,a:model.predict(z,a,state)

def make_models():
    torch.manual_seed(SEED)
    t=PushModel(False)
    torch.manual_seed(SEED)
    r=PushModel(True)
    for name in ('encoder','projector','pred_proj','action_encoder'):
        assert all(torch.equal(v,getattr(r,name).state_dict()[k]) for k,v in getattr(t,name).state_dict().items())
    return [t,copy.deepcopy(t),r,copy.deepcopy(r),copy.deepcopy(r)]

class Experiment(Pair):
    def __init__(self,info,chunk=0):
        torch.use_deterministic_algorithms(True)
        self.models=[m.cuda() for m in make_models()]
        self.opts=[]
        for m in self.models:
            m.encoder_chunk=chunk
            params=list(m.named_parameters())
            groups=[dict(params=[p for n,p in params if (n.endswith('.weight') and p.ndim>=2)==decay],
                         weight_decay=.001 if decay else 0.) for decay in (True,False)]
            self.opts.append(torch.optim.AdamW(groups,lr=5e-5,betas=(.9,.95),foreach=False))
        self.sig=[SIGReg(knots=17,num_proj=1024).cuda() for _ in ARMS]
        self.stream=[torch.Generator(device='cuda').manual_seed(SIG_SEED) for _ in ARMS]
        self.bridge=CanonicalCapacityMatching(self.sig[1],output_weight=.09,bridge_weight=.01,
            ridge=.001,snr=9.,mode='reference_excitation_free_energy',demand_alpha=.5).cuda()
        self.spec=dict(data=REV,windows=info,seed=SEED,sig_seed=SIG_SEED,batch=128,history=3,frameskip=5,
            epochs=10,chunk=chunk,arms=ARMS,sadl=SADL,sadl_weight=.01,sig_weight=.09,lr=5e-5,
            lr_schedule='constant',betas=(.9,.95),weight_decay=.001,detach_target=False,clip=1.,
            prec='BF16 AMP for encoder and dynamics, FP32 state and master weights',
            parameters={k:sum(p.numel() for p in m.parameters()) for k,m in zip(ARMS,self.models)},
            torch=str(torch.__version__))
        self.h=3
        torch.manual_seed(SEED)

    def update(self,i,batch,check=False):
        name=ARMS[i]
        m,opt=self.models[i],self.opts[i]
        m.train()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        start=None
        if name=="RS6":
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.cuda.manual_seed(79001+int(m.projector.net[1].num_batches_tracked))
                start=m.warm(batch)
        info=dict(pixels=batch['pixels'],action=batch['action'])
        metrics=rwkv_lewm_loss(Context(m,start),info,self.sig[i],.09,mode='lewm_context',
            history_size=3,detach_target=False,generator=self.stream[i],return_graph=True)
        h,z=info['cls'],info['emb']
        assert h.shape==z.shape==(128,4,192)
        stats=dict(pred=metrics['pred_loss'],sig=metrics['sigreg_loss'],persistence=metrics['temporal_mse'])
        if check:
            g=torch.autograd.grad(metrics['pred_graph'],z,retain_graph=True)[0][:,-1]
            expected=2*(z[:,-1].detach()-metrics['pred_emb'][:,-1])/metrics['pred_emb'].numel()
            torch.testing.assert_close(g,expected,atol=1e-9,rtol=1e-5)
            assert g.isfinite().all() and g.norm()>0
            stats['target_grad']=g.norm()
        h.retain_grad()
        z.retain_grad()
        loss=metrics['loss']
        if name in SADL:
            extra=self.bridge(h,z.transpose(0,1),output_loss=metrics['sigreg_loss'])
            loss=loss+.01*extra['rvp_loss']
            stats.update(sadl=extra['rvp_loss'],supply=extra['mincut_capacity'],demand=extra['target_capacity'])
        loss.backward()
        stats.update(loss=loss.detach(),H_grad=h.grad.norm(),Z_grad=z.grad.norm(),**scalar_metrics(h,z))
        if name.startswith('R'):
            stats['decay_grad']=torch.stack([l.att.w0.grad.norm() for l in m.dynamics.layers]).norm()
        stats['grad']=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        row=dict(zip(stats,torch.stack(list(stats.values())).detach().tolist()))
        if not all(map(math.isfinite,row.values())):raise FloatingPointError((name,row))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        row.update(ms=1000*(time.perf_counter()-t),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        return row

    def step(self,batch,check=False):
        gpu,cpu=torch.cuda.get_rng_state(),torch.get_rng_state()
        result={}
        for i,k in enumerate(ARMS):
            torch.cuda.set_rng_state(gpu)
            torch.set_rng_state(cpu)
            result[k]=self.update(i,batch,check)
        assert all(torch.equal(s.get_state(),self.stream[0].get_state()) for s in self.stream)
        return result
