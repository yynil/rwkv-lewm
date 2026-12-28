"""Read only the visual tensors in lerobot/smolvla_base at 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer, SmolVLMVisionConfig

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
BANK = ROOT / 'bank'
VISION = 'd7b2bb1b956c8db75fc08b7b1556f4d7afac2e472c2c0d988792695bc73f3b14'
DATA = '06b72ca9e13e4110f35ff923b60032d071fc3f5d8900f75d064426f60f687623'
RGB = '86f61bbf68bfd45848a8556535f00a2e891a5922281e08915b4291a362f7ed54'
BANK_ID = '157090703d3e290e6f557d8b41f24e64a5f30e775d78dae1320ae103995a5455'

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def atomic(path, obj, binary=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        if binary:
            torch.save(obj, f)
        else:
            f.write(json.dumps(obj, allow_nan=False, indent=2).encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    os.fsync(fd)
    os.close(fd)

def tower(device):
    assets = ROOT/'assets'
    assert sha(assets/'vision.bin') == VISION
    assert sha(assets/'vlm.json') == 'ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17'
    assert sha(assets/'lerobot.header') == '44655284e6823474b07f9d99f7a36528f4c289a637d91df00dbb3f158c141f0b'
    cfg = SmolVLMVisionConfig(**read(assets/'vlm.json')['vision_config'])
    cfg._attn_implementation = 'sdpa'
    h = (assets/'lerobot.header').read_bytes()
    h = json.loads(h[8:8+int.from_bytes(h[:8],'little')])
    weights = {}
    buf = bytearray((assets/'vision.bin').read_bytes())
    for name,v in h.items():
        if '.vision_model.' not in name:
            continue
        a,b = v['data_offsets']
        assert v['dtype']=='BF16' and 733773408<=a<b<=906639456
        weights[name.split('.vision_model.')[1]] = torch.frombuffer(
            buf,dtype=torch.bfloat16,offset=a-733773408,count=(b-a)//2).view(v['shape'])
    assert len(weights)==197 and sum(p.numel() for p in weights.values())==86433024
    model = SmolVLMVisionTransformer(cfg)
    model.load_state_dict(weights,strict=True)
    return model.requires_grad_(False).eval().to(device,dtype=torch.bfloat16 if device=='cuda' else torch.float32)

@torch.no_grad()
def encode(model, rgb):
    assert not model.training and rgb.dtype==torch.uint8 and rgb.shape[-1]==3
    x = rgb.to(model.device).permute(0,3,1,2).float()/255
    assert x.shape[-1]==x.shape[-2]
    x = F.interpolate(x, (512,512),mode='bilinear',align_corners=False)*2-1
    y = model(x.to(model.dtype)).last_hidden_state
    assert y.shape==(len(x),1024,768)
    return y.reshape(len(x),4,8,4,8,768).float().mean((2,4)).reshape(len(x),16,768).bfloat16()

def manifests():
    assert sha(BANK/'complete.json')==BANK_ID
    receipt = read(BANK/'complete.json')
    result = {}
    for split,n in [('train',1536),('test',111)]:
        path = BANK/split/'manifest.json'
        assert sha(path)==receipt[split]
        result[split]=read(path)
        assert len(result[split])==n
    assert not {r['family'] for r in result['train']} & {r['family'] for r in result['test']}
    return result

def cache_path(split,i):
    return CACHE/split/f'{i:04}.pt'

def identity():
    return dict(tower=VISION,bank=BANK_ID,rgb=RGB,code=sha(__file__),layout=[16,768],dtype='bf16')

def load(split,i):
    obj = torch.load(cache_path(split,i),weights_only=True,map_location='cpu')
    assert obj['spec']==identity() and (obj['split'],obj['index'])==(split,i)
    return obj

def extract(rank):
    import shutil
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(8,9)
    assert rank in range(4) and shutil.disk_usage(ROOT).free>35*1024**3
    torch.set_num_threads(1)
    m = tower('cuda')
    rows = manifests()
    assert sha(ROOT/'data/rgb.bin')==RGB and sha(ROOT/'data/train.npz')==DATA
    raw = np.memmap(ROOT/'data/rgb.bin',np.uint8,mode='c',shape=(25650,96,96,3))
    jobs = [('demo',i) for i in range(rank,101,4)]
    # Prioritize paths in the order in which the first epoch requests them.
    order = list(dict.fromkeys(map(int, np.random.default_rng(3073).permutation(6144)//4)))
    jobs += [('train',i) for i in order[rank::4]] + [('test',i) for i in range(rank,111,4)]
    tested = False
    start = time.monotonic()
    count = 0
    for j,(split,i) in enumerate(jobs,1):
        path = cache_path(split,i)
        if path.exists():
            obj = load(split,i)
            assert obj['grid'].isfinite().all()
            continue
        extra = {}
        if split=='demo':
            rgb = raw[i*256:(i+1)*256]
        else:
            row = rows[split][i]
            f = BANK/split/row['file']
            assert sha(f)==row['sha']
            with np.load(f) as p:
                rgb = p['pixels']
                extra = dict(actions=torch.from_numpy(p['actions']),family=row['family'],source=row['sha'])
            assert len(rgb)==row['steps']+1
        images = torch.from_numpy(rgb)
        grid = torch.cat([encode(m,x) for x in images.split(32)])
        assert torch.isfinite(grid).all() and grid.std()>0
        if not tested:
            check = encode(m,images[:2])
            error = (check.float()-grid[:2].float()).norm()/grid[:2].float().norm()
            assert error<0.02 and not grid.requires_grad
            print('vision check',float(error),grid.shape,flush=True)
            tested = True
        obj = dict(spec=identity(),split=split,index=i,grid=grid.cpu(),**extra)
        atomic(path,obj,True)
        count += len(images)
        if j==1 or j%5==0 or j==len(jobs):
            status = dict(rank=rank,completed=j,total=len(jobs),split=split,index=i,
                          fps=count/(time.monotonic()-start),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            atomic(CACHE/f'status-{rank}.json',status)
            print(status,flush=True)
    atomic(CACHE/f'done-{rank}.json',dict(jobs=len(jobs),spec=identity()))

if __name__=='__main__':
    import sys
    extract(int(sys.argv[1]))
