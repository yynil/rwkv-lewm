import json,hashlib
import numpy as np,h5py,hdf5plugin,lz4.block
import torch
from constants import DATA,H5
from scripts.split_tworoom_h5 import make_episode_split

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

class Frames:
    def __init__(self):
        self.cache={}
    def get(self,i):
        start=i//50000*50000
        if start not in self.cache:
            p=DATA/f'pixels-{start}.lz4'
            self.cache[start]=(np.memmap(p,dtype='uint8',mode='r'),np.load(str(p)+'.npy'))
        data,offset=self.cache[start]
        a,b=offset[i-start:i-start+2]
        return np.frombuffer(lz4.block.decompress(memoryview(data)[a:b]),dtype='u1').reshape(224,224,3)

class Windows:
    def __init__(self,h=1):
        self.h=h
        self.frames=Frames()
        with h5py.File(H5,'r') as f:
            lengths,starts,actions,ep=(f[k][:] for k in ('ep_len','ep_offset','action','ep_idx'))
        assert np.array_equal(starts,np.cumsum(lengths)-lengths)
        assert np.array_equal(ep,np.repeat(np.arange(len(lengths)),lengths))
        train,val=make_episode_split(len(lengths),.2,42)
        assert len(train)==8000 and len(val)==2000 and not np.intersect1d(train,val).size
        usable=np.isin(ep,train)&np.isfinite(actions).all(1)
        std,mean=torch.std_mean(torch.from_numpy(actions[usable]),dim=0)
        self.action=torch.nan_to_num((torch.from_numpy(actions)-mean)/std).numpy()
        self.info=dict(history=h,frameskip=5,train_eps=len(train),val_eps=len(val),train_hash=digest(train),val_hash=digest(val),action_mean=mean.tolist(),action_std=std.tolist(),raw_nonfinite=int((~np.isfinite(actions)).sum()))
        self.splits={}
        span=(h+1)*5
        for split,ids in [('train',train),('val',val)]:
            windows=np.concatenate([np.arange(starts[i],starts[i]+lengths[i]-span+1,dtype=np.int64) for i in ids])
            assert np.array_equal(ep[windows],ep[windows+span-1])
            for a in range(h*5):assert np.isfinite(actions[windows+a]).all()
            self.splits[split]=windows
            self.info[split]=dict(rows=int(lengths[ids].sum()),windows=len(windows),hash=digest(windows),batches=len(windows)//128 if split=='train' else (len(windows)+127)//128,remainder=len(windows)%128)
    def __getitem__(self,indices):
        pix=np.empty((len(indices),self.h+1,224,224,3),np.uint8)
        for j,i in enumerate(indices):
            for t in range(self.h+1):pix[j,t]=self.frames.get(int(i)+t*5)
        actions=self.action[indices[:,None]+np.arange((self.h+1)*5)].reshape(len(indices),self.h+1,10)
        return torch.from_numpy(pix),torch.from_numpy(actions)
    def loader(self,order,skip=0,workers=3):
        batches=[order[i:i+128] for i in range(128*skip,len(order),128)]
        return torch.utils.data.DataLoader(self,batch_size=None,sampler=batches,num_workers=workers,pin_memory=True,generator=torch.Generator().manual_seed(42))

def prepare(batch):
    pixels,actions=batch
    pixels=pixels.cuda(non_blocking=True).permute(0,1,4,2,3).float().div_(255)
    mean=pixels.new_tensor([.485,.456,.406]).view(3,1,1)
    std=pixels.new_tensor([.229,.224,.225]).view(3,1,1)
    return dict(pixels=pixels.sub_(mean).div_(std),action=actions.cuda(non_blocking=True))

if __name__=='__main__':
    for h in (1,3):
        ds=Windows(h)
        print(json.dumps(ds.info))
        with h5py.File(H5,'r') as f:
            for i in [0,49999,50000,920808]:
                assert np.array_equal(ds.frames.get(i),f['pixels'][i])
