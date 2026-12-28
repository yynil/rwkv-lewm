"""Disposable, distinct trajectories at full size. Never writes production weights."""
from world import *
torch.set_num_threads(1)
s=make(1000)
ids=np.array([int(p.stem)*256 for p in sorted((CACHE/'train').glob('*.pt'))[:128]])
assert len(ids)==128
for t in (64,256):
    b=batch(ids,t,t-64,manifests()['train'])
    print('testing',t,flush=True)
    print(update(s,b,True),flush=True)
    del b
