"""Compare dropout-enabled 2x2 teacher gradients against four dense replicas."""

import argparse
import datetime
import os
import torch
import torch.distributed as dist
from parallel_hybrid import _sum_
from train_parallel import Teacher, _get, _set
from test_parallel import build


def rel(a, b):
    a, b = a.detach().float(), b.detach().float()
    assert b.norm() > 0 and torch.isfinite(a).all()
    return float((a - b).norm() / b.norm())


def run(shared, cuda, lengths):
    use_cuda = cuda or shared
    rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", 0 if shared else rank) if use_cuda else torch.device("cpu")
    torch.set_num_threads(1)
    if use_cuda:
        torch.cuda.set_device(dev)
    dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(seconds=150))
    assert rank == dist.get_rank()
    model = build(use_cuda).to(dev).train()
    pipe = Teacher(model)
    torch.manual_seed(2200 + rank)
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    for index, t in enumerate(lengths):
        x, cond = [torch.randn(2, t, 192, device=dev).requires_grad_() for _ in range(2)]
        rng = _get(dev)
        left, s = model(x[:, : t // 2], cond=cond[:, : t // 2])
        right, _ = model(x[:, t // 2 :], s, cond[:, t // 2 :])
        ref = torch.cat((left, right), 1)
        flat = [a for row in s for a in row]
        target = torch.zeros_like(ref)
        target[:, -1, 0] = 1.0

        def inputs(y):
            return torch.autograd.grad(y, (x, cond), target, retain_graph=True)

        gx, gc = inputs(ref)
        for a in flat:
            a.retain_grad()
        ref.backward(target)

        def vector():
            g = torch.cat(
                [
                    p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                    for p in model.parameters()
                ]
            )
            _sum_(g, None)
            return g / 4

        grad = vector()
        bn = torch.stack([s.grad.norm() for s in flat]).norm()
        _sum_(bn, None)
        bn /= 4
        after = _get(dev)
        opt.zero_grad(set_to_none=True)
        x.grad = cond.grad = None
        _set(rng)
        y, _ = pipe(x, cond)
        assert torch.equal(after, _get(dev)), "RNG mismatch"
        dx, dc = inputs(y)
        assert dx[:, 0].norm() > 0 and dc[:, 0].norm() > 0
        if rank == 0:
            print("probe", index, rel(y, ref), rel(dx, gx), rel(dc, gc), flush=True)
        y.backward(target)
        assert torch.equal(after, _get(dev)), "replay consumed RNG"
        actual = vector()
        errors = dict(
            output=rel(y, ref),
            x=rel(dx, gx),
            u=rel(dc, gc),
            grad=rel(actual, grad),
            boundary=rel(pipe.boundary_norm(), bn),
        )
        assert torch.equal(x.grad, dx) and torch.equal(cond.grad, dc)
        before = torch.cat([p.detach().flatten() for p in model.parameters()])
        for p, g in zip(
            model.parameters(), actual.split([p.numel() for p in model.parameters()]), strict=True
        ):
            p.grad = g.view_as(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
        errors["weights"] = rel(
            torch.cat([p.detach().flatten() for p in model.parameters()]), before - 0.001 * grad
        )
        print(rank, index, t, errors, flush=True)
        assert errors["output"] < (0.002 if use_cuda else 1.0e-5)
        assert max(errors.values()) < (0.02 if use_cuda else 1.0e-4), errors
        assert errors["weights"] < 2.0e-6
    dist.destroy_process_group()
    if not rank:
        print("TRAIN PASS", lengths, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--cuda", action="store_true")
    modes.add_argument("--shared-device", action="store_true")
    ap.add_argument("--lengths", nargs="+", type=int, default=[8, 4, 8])
    args = ap.parse_args()
    run(args.shared_device, args.cuda, args.lengths)
