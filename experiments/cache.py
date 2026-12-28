"""Lossless per-frame LZ4 for random reads, with byte-for-byte round trip."""
import os, json, hashlib, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import h5py,hdf5plugin,numpy as np,lz4.block as codec
from constants import ROOT,DATA,H5

def shard(bounds):
    start,end=bounds
    dest=DATA/f'pixels-{start}.lz4'
    if dest.exists():return
    offsets=[0]
    with h5py.File(H5,'r') as f,open(str(dest)+'.tmp','wb') as out:
        pixels=f['pixels']
        for idx in range(start,end,100):
            for frame in pixels[idx:min(idx+100,end)]:
                raw=frame.tobytes()
                packed=codec.compress(raw)
                assert codec.decompress(packed)==raw
                out.write(packed)
                offsets.append(out.tell())
        out.flush()
        os.fsync(out.fileno())
    assert len(offsets)==end-start+1
    np.save(str(dest)+'.npy',np.asarray(offsets,np.int64))
    os.replace(str(dest)+'.tmp',dest)
    print(time.ctime(),start,end,offsets[-1],flush=True)

if __name__=='__main__':
    with h5py.File(H5,'r') as f:
        print([(k,v.shape,str(v.dtype),v.chunks) for k,v in f.items()])
        n=len(f['pixels'])
        assert f['pixels'].shape==(920809,224,224,3) and f['pixels'].dtype==np.uint8
        assert len(f['ep_len'])==10000 and f['ep_len'][:].sum()==n
        print('actions',np.isnan(f['action'][:]).sum(), f['action'][:10])
        print('episode lengths',f['ep_len'][:].min(),f['ep_len'][:].max(),f['ep_offset'][:6])
    spans=[(s,min(s+50000,n)) for s in range(0,n,50000)]
    with ProcessPoolExecutor(8) as pool:list(pool.map(shard,spans))
    (DATA/'pixels.json').write_text(json.dumps(spans))
