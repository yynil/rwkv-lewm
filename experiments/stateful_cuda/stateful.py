"""Opt-in autograd binding for the x070 recurrent matrix operation on SM86."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

P = ct.c_void_p


class Six(ct.Structure):
    _fields_ = [(k, P) for k in "rwkvab"]


@lru_cache(None)
def library():
    dll = ct.CDLL(str(Path(__file__).parent / "build/x070.so"))
    common = [ct.c_int] * 3 + [P, Six, P, P]
    dll.x070_fwd.argtypes = common + [P] * 4
    dll.x070_bwd.argtypes = common + [P] * 4 + [Six, P]
    dll.x070_fwd.restype = dll.x070_bwd.restype = ct.c_int
    return dll


def ptr(t):
    return None if t is None else t.data_ptr()


def pack(args):
    return Six(*(q.data_ptr() for q in args))


def check(code):
    if code:
        raise RuntimeError(f"x070 CUDA launch failed with status {code}")


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, w, k, v, a, b, s, lengths, save):
        B, T, C = r.shape
        H = C // 64
        args = (r, w, k, v, a, b)
        ctx.set_materialize_grads(False)
        with torch.cuda.device(r.device):
            stream = torch.cuda.current_stream().cuda_stream
            y = torch.empty_like(r, dtype=torch.float32)
            last = y.new_empty(B, H, 64, 64)
            cp = y.new_empty(((T - 1) // 4, B, H, 64, 64)) if save and T > 4 else None
            aux = torch.empty_like(y) if save else None
            check(
                library().x070_fwd(
                    B,
                    T,
                    H,
                    stream,
                    pack(args),
                    ptr(s),
                    ptr(lengths),
                    ptr(y),
                    ptr(last),
                    ptr(cp),
                    ptr(aux),
                )
            )
            if save:
                ctx.save_for_backward(*args, s, lengths, cp, aux)
        return y, last

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dlast):
        *args, s, lengths, cp, aux = ctx.saved_tensors
        B, T, C = args[0].shape
        with torch.cuda.device(args[0].device):
            stream = torch.cuda.current_stream().cuda_stream
            if dy is not None:
                dy = dy.contiguous()
            if dlast is not None:
                dlast = dlast.contiguous()
            grads = tuple(torch.empty_like(t) for t in args)
            ds = torch.empty_like(s) if ctx.needs_input_grad[6] else None
            check(
                library().x070_bwd(
                    B,
                    T,
                    C // 64,
                    stream,
                    pack(args),
                    ptr(s),
                    ptr(lengths),
                    ptr(dy),
                    ptr(dlast),
                    ptr(cp),
                    ptr(aux),
                    pack(grads),
                    ptr(ds),
                )
            )
        return *grads, ds, None, None


def scan(r, w, k, v, neg, write, s=None, *, lengths=None):
    """Six [B,T,64*H] CUDA BF16 tensors -> FP32 y and [B,H,64,64] state.

    Optional per-row int32 lengths are clamped to [0,T]. Padded outputs and
    their input gradients are zero. Zero-length rows preserve the input state.
    Pass the returned state directly for BPTT or detach it at TBPTT boundaries.
    """
    args = (r, w, k, v, neg, write)
    B, T, C = r.shape
    if (
        not r.is_cuda
        or min(B, T, C) < 1
        or C % 64
        or B > 65535
        or B * T * C >= 2**31
        or B * C * 64 * max(1, (T - 1) // 4) >= 2**31
    ):
        raise ValueError("expected nonempty CUDA [B,T,64*H] within index limits")
    if any(x.shape != r.shape or x.dtype != torch.bfloat16 or x.device != r.device for x in args):
        raise ValueError("six matching BF16 CUDA inputs required")
    if s is not None:
        if s.shape != (B, C // 64, 64, 64) or s.dtype != torch.float32 or s.device != r.device:
            raise ValueError("expected FP32 state [B,H,64,64] on the input device")
        s = s.contiguous()
    if lengths is not None:
        if lengths.shape != (B,) or lengths.dtype != torch.int32 or lengths.device != r.device:
            raise ValueError("expected CUDA int32 lengths [B] on the input device")
        lengths = lengths.contiguous()
    save = torch.is_grad_enabled() and (
        any(x.requires_grad for x in args) or (s is not None and s.requires_grad)
    )
    return _Scan.apply(*(x.contiguous() for x in args), s, lengths, save)
