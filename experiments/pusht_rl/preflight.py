import sys, torch, gym_pusht, gymnasium as gym, numpy as np
from features import Backbone,geometry,pose,demos
device=sys.argv[1]
if device=='cuda':
    assert torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
core=Backbone(device)
env=gym.make('gym_pusht/PushT-v0',obs_type='pixels_agent_pos')
o,_=env.reset(seed=90101)
b=torch.tensor(pose(o['pixels']))[None].to(device)
p=torch.tensor(o['agent_pos'],dtype=torch.float32)[None].to(device)
z=core.encode(torch.tensor(o['pixels'])[None])
off=torch.ones(1,8,2,device=device)
h=core.transition(z,off)
h2=core.transition(z,off)
core.mem=None
torch.testing.assert_close(h,core.transition(z,off))
assert not torch.equal(h,h2)
print('reset OK',geometry(p,b,p,b,p).shape, z.shape,device)
env.close()
if device=='cuda':
    x,y=demos(core)
    print('cache OK', x.shape,y.shape,float(x.std()),float(y.std()))
