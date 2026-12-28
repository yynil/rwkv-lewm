import hashlib, json, os, time
from pathlib import Path
import torch
from features import SOURCE

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(path, obj, binary=True):
    tmp=path.with_suffix('.incomplete')
    with tmp.open('wb') as f:
        if binary:
            torch.save(obj, f)
        else:
            f.write(json.dumps(obj,indent=2,allow_nan=False).encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd=os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def checkpoint(out,stage,step,model,opt,spec,rows,**extra):
    obj=dict(spec=spec, step=step,model=model.state_dict(),opt=opt.state_dict(),
             rows=rows,rng=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),**extra)
    save(out/(stage+'-last.pt'),obj)
    save(out/(stage+'.json'),dict(spec=spec, step=step,rows=rows),False)

def start(out,stage,model,opt,spec):
    p=out/(stage+'-last.pt')
    if not p.exists():return {}
    ck=torch.load(p,weights_only=True,map_location='cpu')
    assert ck['spec']==spec
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    torch.set_rng_state(ck['rng'])
    torch.cuda.set_rng_state(ck['gpu'])
    save(out/(stage+'.json'),dict(spec=spec,step=ck['step'],rows=ck['rows']),False)
    print('restored',stage,ck['step'])
    return ck

def spec(seed,files):
    return dict(seed=seed,backbone=SOURCE,source={f:digest(Path(__file__).with_name(f+'.py')) for f in files})

def clock():
    torch.cuda.synchronize()
    return time.monotonic()
