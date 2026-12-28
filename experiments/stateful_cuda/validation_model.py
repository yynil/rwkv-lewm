"""Six-layer integration on frozen phase2 RS6 weights and real, in-order PushT inputs."""

from unittest.mock import patch

import numpy as np
import torch
from adapter import fused_dynamics
from validation_scan import ROOT, write


def cached_op(name, sources, is_python_module, **kw):
    if is_python_module or not name.startswith("rwkv7_") or not name.isidentifier():
        raise ValueError(name)
    torch.ops.load_library(str(ROOT.parent / "build" / name / (name + ".so")))


@torch.no_grad()
def prepare():
    import torch.utils.cpp_extension
    from arms import PushModel
    from push_data import RUN, Push

    torch.manual_seed(482)
    # Isolated process. Load the prebuilt vendor .so files read-only; no ninja writes.
    with patch.object(torch.utils.cpp_extension, "load", cached_op):
        m = PushModel(True)
        alt = fused_dynamics()
    state = torch.load(RUN / "cal-02-RS6.pt", weights_only=True, map_location="cpu", mmap=True)
    m.load_state_dict(state, strict=True)
    m.eval()
    alt.load_state_dict(m.dynamics.state_dict(), strict=True)
    d = Push()
    start = d.starts[d.episodes["val"]]
    start = start[d.remain[start] >= 130][::101][:4]
    assert len(start) == 4
    ts = start[:, None] + np.arange(0, 125, 5)
    pix = torch.from_numpy(np.stack([d.frames.get(i) for i in ts.flatten()]))
    pix = pix.permute(0, 3, 1, 2).float() / 255
    pix = (pix - pix.new_tensor([0.485, 0.456, 0.406])[:, None, None]) / pix.new_tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]
    z = m.projector(torch.cat([m._encoder_forward(p) for p in pix.split(16)])).view(4, 25, 192)
    c = m.action_encoder(
        torch.from_numpy(d.action[start[:, None] + np.arange(125)]).reshape(4, 25, 10)
    )
    return m.dynamics, alt.eval(), z.contiguous(), c.contiguous(), start.tolist()


def run(m, z, c, parts):
    z = z.detach().requires_grad_()
    c = c.detach().requires_grad_()
    ys = []
    state = None
    i = 0
    for length in parts:
        y, state = m(z[:, i : i + length], state, c[:, i : i + length])
        ys.append(y)
        i += length
    y = torch.cat(ys, 1)
    # Only the final segment contributes to the scalar objective.
    loss = (y[:, 16:] * z[:, 16:].detach()).mean() + sum(
        layer[0].square().mean() for layer in state
    ) * 0.001
    w = [layer.att.w0 for layer in m.layers]
    g = torch.autograd.grad(loss, [z, c, *w])
    return dict(
        y=y.detach(),
        state=torch.stack([layer[0].detach() for layer in state]),
        shifts=torch.stack([x.detach() for layer in state for x in layer[1:]]),
        dz=g[0],
        dc=g[1],
        dw0=torch.stack(g[2:]),
    )


def compare(a, b):
    res = {}
    for k in a:
        x = a[k].float().cpu()
        y = b[k].float().cpu()
        delta = x - y
        res[k] = dict(
            rel=float(delta.norm() / y.norm().clamp_min(1.0e-12)), max_abs=float(delta.abs().max())
        )
    return res


def report(outputs, starts):
    a, b, c = outputs
    result = dict(
        data_starts=starts,
        checkpoint="cal-02-RS6.pt",
        lengths=[8, 8, 9],
        fused_vs_reference=compare(b, a),
        fused_split_vs_full=compare(c, b),
        prefix_grad=float(c["dz"][:, :8].norm()),
    )
    write("integration.json", result)
    for k in ["fused_vs_reference", "fused_split_vs_full"]:
        for name, d in result[k].items():
            assert d["rel"] < (0.015 if name in ("state", "shifts", "y") else 0.08), (k, name, d)
    assert result["prefix_grad"] > 0
    return result


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    a, b, z, c, starts = prepare()
    z, c = z.cuda(), c.cuda()
    print(
        report([run(m.cuda(), z, c, p) for m, p in [(a, [25]), (b, [25]), (b, [8, 8, 9])]], starts)
    )
