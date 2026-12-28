"""Disposable exact-resume check, no production checkpoints."""
import tempfile
from pathlib import Path
import torch, numpy as np
import training as w

def verify():
    torch.set_num_threads(1)
    state=w.make(1000)
    ids=np.array([16,21,33,34])*256
    b=w.batch(ids,64,0,w.manifests()['train'])
    cfg=w.config(1000)
    with tempfile.TemporaryDirectory() as td:
        out=Path(td)
        r=w.update(state,b,True)
        print('preflight',r)
        w.commit(out,state,cfg,[r])
        ref=w.update(state,b,True)
        expected={k:v.cpu() for k,v in state[0].state_dict().items()}
        assert w.restore(out,state,cfg)==[r]
        trial=w.update(state,b,True)
        assert all(torch.equal(v.cpu(),expected[k]) for k,v in state[0].state_dict().items())
        for k,v in ref.items():
            if k not in ['wall_s','peak_MiB','reserved_MiB']:
                assert v==trial[k],k
        print('exact replay passed',trial)
if __name__=='__main__':
    verify()
