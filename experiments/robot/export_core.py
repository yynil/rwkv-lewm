"""Export the actual calibrated PushT module with its state transitions for CPU inference."""

import hashlib
import json
import os
from pathlib import Path

import torch
from frozen import load_model

ROOT = Path(__file__).resolve().parent
src = ROOT.parent / "ablation/runs/pusht-intent-s3072/cal-10-B.pt"
dest = ROOT / "checkpoints"
dest.mkdir(exist_ok=True)
torch.manual_seed(1703)
m = load_model(src, "Hybrid", "cpu")


class Core(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = m.dynamics

    def first(self, x, u):
        return self.net.step(x, None, u)

    def second(self, x, u, s):
        return self.net.step(x, s, u)

    def later(self, x, u, s):
        return self.net.step(x, s, u)


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m._encoder_forward(x)


with torch.no_grad():
    core = Core().eval()
    x, u = torch.randn(2, 192), torch.randn(2, 192)
    _, s = core.first(x, u)
    _, s2 = core.second(x, u, s)
    ts = torch.jit.trace_module(
        core, dict(first=(x, u), second=(x, u, s), later=(x, u, s2)), check_trace=False
    )
    worst = 0.0
    for n in (1, 3, 12):
        a = b = None
        for t in range(8):
            x, u = torch.randn(n, 192), torch.randn(n, 192)
            y, a = core.net.step(x, a, u)
            z, b = (
                ts.first(x, u) if t == 0 else (ts.second(x, u, b) if t == 1 else ts.later(x, u, b))
            )
            torch.testing.assert_close(y, z, atol=1e-6, rtol=1e-6)
            worst = max(worst, float((y - z).abs().max()))
    ts.save(str(dest / "core.tmp"))
    os.replace(dest / "core.tmp", dest / "core.ts")
    print("replay OK", worst)
    v = Vision().eval()
    img = torch.randn(1, 3, 224, 224)
    enc = torch.jit.trace(v, (img,), check_trace=False)
    enc = torch.jit.freeze(enc)
    img = torch.randn(3, 3, 224, 224)
    torch.testing.assert_close(v(img), enc(img), atol=1e-4, rtol=1e-4)
    enc.save(str(dest / "encoder.tmp"))
    os.replace(dest / "encoder.tmp", dest / "encoder.ts")
    (dest / "source.json").write_text(
        json.dumps(
            dict(
                source=src.name,
                sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                max_error=worst,
                layout=m.dynamics.layout,
                torch=str(torch.__version__),
            ),
            indent=2,
        )
    )
    print("vision OK")
