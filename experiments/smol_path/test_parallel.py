"""Run via torch.distributed.run --standalone --nproc-per-node=4.

Numerical checks deliberately keep a full reference model alongside each stage.
This measures correctness, not steady-state GPU memory or throughput.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.utils.cpp_extension
from sequence import EpisodeDynamics
from parallel_hybrid import Stage, pipeline, split_mesh


def build(cuda):
    # The vendor initializer registers the operator schemas even for the CPU scan.
    def loader(name, sources, is_python_module, **kw):
        if is_python_module or not name.startswith("rwkv7_") or not name.isidentifier():
            raise ValueError(name)
        path = Path(os.environ["TORCH_EXTENSIONS_DIR"]) / name / (name + ".so")
        torch.ops.load_library(str(path))

    with patch.object(torch.utils.cpp_extension, "load", loader):
        model = EpisodeDynamics("Hybrid", fused=cuda).eval()
    torch.manual_seed(701)
    with torch.no_grad():
        for layer in model.layers:
            mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
            mod[-1].weight.normal_(0, 0.01)
            mod[-1].bias.fill_(0.25)
    return model


def compare(label, pairs, errors):
    a, b = zip(*pairs, strict=True)
    x, y = [torch.cat([t.detach().float().flatten() for t in z]) for z in (a, b)]
    assert x.shape == y.shape and y.norm() > 0
    diff = x - y
    errors[label] = dict(rel=float(diff.norm() / y.norm()), max_abs=float(diff.abs().max()))
    assert torch.isfinite(diff).all()


def exercise(cuda, single, length, segment):
    cuda = cuda or single
    torch.set_num_threads(1)
    dev = (
        torch.device("cuda", 0 if single else int(os.environ["LOCAL_RANK"]))
        if cuda
        else torch.device("cpu")
    )
    if cuda:
        torch.cuda.set_device(dev)
    dist.init_process_group(
        "nccl" if cuda and not single else "gloo", timeout=timedelta(seconds=120)
    )
    rank = dist.get_rank()
    idx, tp = split_mesh()
    full = build(cuda)
    stage = Stage(full, idx, tp).to(dev)
    full.to(dev)
    rng = torch.Generator().manual_seed(1097)
    x, c = [torch.randn(5, length, 192, generator=rng).to(dev).requires_grad_() for _ in range(2)]
    target = torch.randn(5, 192, generator=rng).to(dev)

    def objective(out):
        return (out[:, -1] * target).sum() / target.numel()

    xx, cc = [u.detach().clone().requires_grad_() for u in (x, c)]
    # Compare against one unpartitioned sequence and one global scalar loss.
    y, expected = full(xx, None, cc)
    ref_loss = objective(y)
    ref_loss.backward()
    assert xx.grad[:, 0].norm() > 0 and cc.grad[:, 0].norm() > 0
    out, states, loss = pipeline(stage, x, c, objective, 2, segment)
    errors = {}
    if idx:
        compare("output", [(out, y)], errors)
        errors["loss_abs"] = float((loss - ref_loss).detach().abs())
    else:
        compare("input_grad", [(x.grad, xx.grad)], errors)
        compare("action_grad", [(c.grad, cc.grad)], errors)
        assert x.grad[:, 0].norm() > 0 and c.grad[:, 0].norm() > 0
    pairs = []
    for j in range(4):
        for pos, t in enumerate(expected[idx * 4 + j]):
            if j == 3:
                t = t.chunk(2, 1)[rank % 2]
            pairs.append((torch.cat([s[j][pos] for s in states]), t))
    compare("state", pairs, errors)
    refs = dict(full.named_parameters())
    grads = []
    for name, p in stage.named_parameters():
        ref = refs[name]
        assert (p.grad is None) == (ref.grad is None), name
        if p.grad is not None:
            grads.append((p.grad, stage.shard_like(name, ref.grad)))
    compare("parameter_grad", grads, errors)
    for net in (stage, full):
        torch.optim.SGD(net.parameters(), lr=0.003).step()
    compare(
        "post_step",
        [(p, stage.shard_like(n, refs[n])) for n, p in stage.named_parameters()],
        errors,
    )
    record = dict(
        rank=rank,
        stage=idx,
        length=length,
        segment=segment,
        shard_parameters=sum(p.numel() for p in stage.parameters()),
        reference_parameters=sum(p.numel() for p in full.parameters()),
        errors=errors,
    )
    reports = [None] * 4
    dist.all_gather_object(reports, record)
    dist.destroy_process_group()
    if rank == 0:
        print(json.dumps(reports), flush=True)
    for r in reports:
        e = r["errors"]
        assert r["shard_parameters"] < 0.4 * r["reference_parameters"]
        for name, stats in e.items():
            if name == "loss_abs":
                assert stats < (5e-4 if cuda else 5e-6)
            else:
                bound = {"output": 0.002, "state": 0.005, "post_step": 1e-6}.get(name, 0.01)
                assert stats["rel"] < (bound if cuda else 5e-5), (name, stats)
    if rank == 0:
        print("PASS 2 stages x 2 shards, unequal microbatches, terminal-only loss, SGD", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--shared-device",
        action="store_true",
        help="Run four Gloo processes on one CUDA device for functional checks only",
    )
    parser.add_argument("--length", type=int, default=9)
    parser.add_argument("--segment", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.segment < args.length:
        parser.error("Need two or more connected temporal segments")
    exercise(args.cuda, args.shared_device, args.length, args.segment)
