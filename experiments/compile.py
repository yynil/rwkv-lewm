import time, torch, json, os
from pathlib import Path
import torch.utils.cpp_extension as cpp
from rwkv_lewm.rwkv_v7_cuda_dynamics import load_official_rwkv_v7
import pytorch_lightning
raw=cpp.load
times={}
def load(*args,**kw):
    t=time.perf_counter()
    out=raw(*args,**kw)
    times[kw['name']]=time.perf_counter()-t
    print(kw['name'],times[kw['name']])
    return out
cpp.load=load
assert not list(Path(os.environ['TORCH_EXTENSIONS_DIR']).glob('*/*.so'))
assert torch.cuda.get_device_capability() in ((8,6), (8,9)) and torch.cuda.is_bf16_supported()
print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)
load_official_rwkv_v7()
assert len(times)==7
Path('experiments/logs/compile.json').write_text(json.dumps(dict(seconds=sum(times.values()),extensions=times),indent=2))
