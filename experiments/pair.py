"""Matched A/B updates using train.py and the repository's lewm_context loss."""
import copy, time, math, json, os
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf as O
from train import build_model,build_optimizer,rwkv_lewm_loss,SIGReg
from sadl_reference import CanonicalCapacityMatching
from metrics import scalar_metrics,moments,spectrum
from windows import prepare,Windows,digest
from constants import ROOT
SEED=3072
SIG_SEED=49317
BASE=ROOT.parent/'config/train'
def config(h):
    cfg=O.merge(O.load(BASE/'rwkv_lewm.yaml'),O.load(BASE/'tworoom_stage1.yaml'))
    del cfg.defaults
    cfg.loss.history_size=h
    cfg.loss.mode='lewm_context'
    cfg.data.num_steps=h+1
    cfg.loader.batch_size=128
    cfg.loader.num_workers=3
    cfg.loader.persistent_workers=False
    cfg.data.keys_to_load=["pixels","action"]
    cfg.data.keys_to_cache=["action"]
    cfg.output_dir="experiments/runs/tworoom-h1-seed3072"
    cfg.trainer.max_epochs=10
    cfg.model.rollout_history_size=h
    return cfg

def atomic(path,writer):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def writejson(path,obj):
    atomic(path,lambda f:f.write(json.dumps(obj,allow_nan=False,indent=2).encode()))

class Pair:
    def __init__(self,h,chunk):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(SEED)
        self.h=h
        self.cfg=cfg=config(h)
        a=build_model(cfg).cuda()
        a.encoder_chunk=chunk
        a.encoder_amp=True
        self.models=[a,copy.deepcopy(a)]
        self.opts=[build_optimizer(model,cfg) for model in self.models]
        self.sig=[SIGReg(**cfg.loss.sigreg.kwargs).cuda() for _ in range(2)]
        self.stream=[torch.Generator(device='cuda').manual_seed(SIG_SEED) for _ in range(2)]
        self.bridge=CanonicalCapacityMatching(self.sig[1],output_weight=cfg.loss.sigreg.weight,bridge_weight=.01,ridge=.001,snr=9.,mode='reference_excitation_free_energy',demand_alpha=.5).cuda()
        self.chunk=chunk
        self.spec=dict(config=O.to_container(cfg),chunk=chunk,seed=SEED,sig_seed=SIG_SEED,sadl=[0,.01],attention=a.encoder.config._attn_implementation,deterministic=True,detach_target=False,lr_schedule='constant',torch=str(torch.__version__),data='6903a2de048b13819d812da0b4dd661290bc01e4')
        print('model',self.spec,'parameters',sum(p.numel() for p in a.parameters()))

    def update(self,i,batch,check=False,probe=False):
        model,opt=self.models[i],self.opts[i]
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        info=batch.copy()
        m=rwkv_lewm_loss(model,info,self.sig[i],self.cfg.loss.sigreg.weight,
            mode='lewm_context',history_size=self.h,detach_target=False,
            generator=self.stream[i],return_graph=True)
        z=info['emb']
        h=info['cls']
        assert z.shape==h.shape==(128,self.h+1,192)
        stats=dict(pred=m['pred_loss'],sig=m['sigreg_loss'],persistence=m['temporal_mse'])
        if check:
            g=torch.autograd.grad(m['pred_graph'],z,retain_graph=True)[0][:,-1]
            expected=2*(z[:,-1].detach()-m['pred_emb'][:,-1])/m['pred_emb'].numel()
            torch.testing.assert_close(g,expected,atol=1e-10,rtol=1e-5)
            assert g.isfinite().all() and g.norm()>0
            stats['target_grad']=g.norm()
            print('target check',i,float(g.norm()),'tokens',model.dynamics.observed_lengths)
            assert model.dynamics.observed_lengths==(self.h,16)
        z.retain_grad()
        h.retain_grad()
        loss=m['loss']
        if i:
            extra=self.bridge(h,z.transpose(0,1),output_loss=m['sigreg_loss'])
            loss=loss+extra['rvp_loss']
            stats.update(sadl=extra['rvp_loss'],supply=extra['mincut_capacity'],demand=extra['target_capacity'])
        loss.backward()
        stats.update(loss=loss.detach(),H_grad=h.grad.norm(),Z_grad=z.grad.norm(),**scalar_metrics(h,z))
        stats['grad']=torch.nn.utils.clip_grad_norm_(model.parameters(),self.cfg.trainer.gradient_clip_val,error_if_nonfinite=True)
        vals=torch.stack(list(stats.values())).detach().tolist()
        if not all(map(math.isfinite,vals)):raise FloatingPointError(str(stats))
        row=dict(zip(stats,vals))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        row.update(ms=1000*(time.perf_counter()-t),peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        if probe:
            for name,x in [('H',h),('Z',z)]:row[name]=spectrum(moments(x))
        return row

    def step(self,batch,check=False,probe=False):
        # Replay model RNG for the paired update. The SIGReg draws are independent.
        gpu,cpu=torch.cuda.get_rng_state(),torch.get_rng_state()
        a=self.update(0,batch,check,probe)
        torch.cuda.set_rng_state(gpu)
        torch.set_rng_state(cpu)
        b=self.update(1,batch,check,probe)
        assert torch.equal(self.stream[0].get_state(),self.stream[1].get_state())
        return {'A':a,'B':b}

    def save(self,path,progress):
        payload=dict(spec=self.spec,progress=progress,models=[x.state_dict() for x in self.models],
                     opts=[x.state_dict() for x in self.opts],streams=[x.get_state() for x in self.stream],
                     cuda=torch.cuda.get_rng_state(),cpu=torch.get_rng_state())
        atomic(path,lambda f:torch.save(payload,f))

    def restore(self,path):
        d=torch.load(path,map_location='cpu',weights_only=True)
        assert self.spec==d['spec']
        for key,items in [('models',self.models),('opts',self.opts),('streams',self.stream)]:
            for obj,state in zip(items,d[key]):
                if key=='streams':obj.set_state(state)
                else:obj.load_state_dict(state)
        torch.cuda.set_rng_state(d['cuda'])
        torch.set_rng_state(d['cpu'])
        return d['progress']
