from pathlib import Path
import os,json
from concurrent.futures import ProcessPoolExecutor
import h5py,hdf5plugin,lz4.block
import torch
import numpy as np
import cache as previous_cache
from windows import digest,make_episode_split,prepare

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
RUN=ROOT/'runs/pusht-h3-3072'
H5=DATA/'pusht_expert_train.h5'
REV='655cd446b9929369d7d406001da85c15d1457850'
N=2336736

def shard(bounds):
    previous_cache.DATA=DATA
    previous_cache.H5=H5
    previous_cache.shard(bounds)

def cache_frames():
    with h5py.File(H5,'r') as f:
        assert f['pixels'].shape==(N,224,224,3) and f['pixels'].dtype==np.uint8
        assert len(f['ep_len'])==18685 and f['ep_len'][:].sum()==N
    spans=[(s,min(s+50000,N)) for s in range(0,N,50000)]
    with ProcessPoolExecutor(10) as pool:list(pool.map(shard,spans))
    tmp=DATA/'pixels.json.tmp'
    tmp.write_text(json.dumps(spans))
    os.replace(tmp,DATA/'pixels.json')

class Frames:
    def __init__(self):
        self.cache={}
    def get(self,i):
        start=int(i)//50000*50000
        if start not in self.cache:
            p=DATA/f'pixels-{start}.lz4'
            self.cache[start]=(np.memmap(p,dtype='uint8',mode='r'),np.load(str(p)+'.npy'))
        data,idx=self.cache[start]
        a,b=idx[i-start:i-start+2]
        return np.frombuffer(lz4.block.decompress(memoryview(data)[a:b]),dtype='u1').reshape(224,224,3)

class Push:
    def __init__(self):
        self.frames=Frames()
        with h5py.File(H5,'r') as f:
            self.starts,self.lengths,self.ep,self.steps,self.raw,self.phys=(f[k][:] for k in ('ep_offset','ep_len','episode_idx','step_idx','action','state'))
        assert len(self.ep)==N and np.array_equal(self.starts,self.lengths.cumsum()-self.lengths)
        self.ids=np.repeat(np.arange(len(self.starts)),self.lengths)
        assert np.all(self.steps==np.arange(N)-self.starts[self.ids])
        assert np.all(self.ep==self.ep[self.starts][self.ids])
        assert np.unique(self.ep).size==len(self.starts)
        # Augmented expert rollouts often share precisely the same initial state.
        _,self.family=np.unique(self.phys[self.starts,:5],axis=0,return_inverse=True)
        n=int(self.family.max())+1
        assert n>=40
        tr,va=make_episode_split(n,.2,42)
        train,val=[np.flatnonzero(np.isin(self.family,f)) for f in (tr,va)]
        assert not np.intersect1d(self.family[train],self.family[val]).size
        self.episodes={'train':train,'val':val}
        assert not np.intersect1d(train,val).size
        good=np.isfinite(self.raw).all(1)
        std,mu=torch.std_mean(torch.from_numpy(self.raw[good & np.isin(self.ids,train)]),dim=0)
        self.action=torch.nan_to_num((torch.from_numpy(self.raw)-mu)/std).numpy()
        self.info=dict(source=REV,frames=N,train_families=len(tr),val_families=len(va),train_episodes=len(train),val_episodes=len(val),
          train_hash=digest(train),val_hash=digest(val),action_mean=mu.tolist(),action_std=std.tolist(),
          invalid_actions=int((~good).sum()),action_max_abs=float(abs(self.raw[good]).max()))
        self.splits={}
        missing=np.r_[0,np.cumsum(~good)]
        self.remain=self.lengths[self.ids]-self.steps
        for k,ids in self.episodes.items():
            idx=np.flatnonzero((self.remain>=20)&np.isin(self.ids,ids))
            valid=(missing[idx+15]==missing[idx])
            idx=idx[valid]
            assert np.all(self.ids[idx]==self.ids[idx+19])
            self.splits[k]=idx
            self.info[k]=dict(windows=len(idx),hash=digest(idx),invalid=int((~valid).sum()),
                        batches=len(idx)//128 if k=='train' else (len(idx)+127)//128,remainder=len(idx)%128)
        assert np.isfinite(self.phys).all()
    def __getitem__(self,idx):
        # Three preceding blocks only for the extra TBPTT arm. Never cross an episode.
        valid=self.steps[idx]>=15
        first=idx-15*valid
        pix=np.empty((len(idx),7,224,224,3),np.uint8)
        for j,i in enumerate(idx):
            for t in range(4):
                pix[j,t+3]=self.frames.get(i+t*5)
            if valid[j]:
                for t in range(3):pix[j,t]=self.frames.get(first[j]+t*5)
            else:pix[j,:3]=pix[j,3]
        prior=first[:,None]+np.arange(15)
        assert np.isfinite(self.raw[prior]).all()
        acts=self.action[np.c_[prior,idx[:,None]+np.arange(20)]].reshape(len(idx),7,10)
        return torch.from_numpy(pix),torch.from_numpy(acts),torch.from_numpy(valid)
    def loader(self,order,skip=0):
        batches=[order[j:j+128] for j in range(skip*128,len(order),128)]
        return torch.utils.data.DataLoader(self,batch_size=None,sampler=batches,num_workers=3,prefetch_factor=2,
             pin_memory=True,generator=torch.Generator().manual_seed(42))

def training_batch(raw):
    pixels,actions,valid=raw
    both=prepare((pixels,actions))
    return dict(pixels=both['pixels'][:,3:],action=both['action'][:,3:],
         prior=both['pixels'][:,:3],pa=both['action'][:,:3],valid=valid.cuda())

if __name__=='__main__':
    print(Push().info,flush=True)
    cache_frames()
