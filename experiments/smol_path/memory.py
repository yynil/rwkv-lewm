"""Two serial CUDA graph replays use one private pool. Global statistics stay intact."""

import torch
from torch.utils.checkpoint import checkpoint
from rwkv_lewm.modules import SIGReg


SIG_TIME = 2


class BoundedSIG(SIGReg):
    """Keep the original projection GEMM and reduction order. Tile only the frequency expansion."""

    def forward(self, z, generator):
        d = torch.randn(
            z.size(-1), self.num_proj, device=z.device, dtype=z.dtype, generator=generator
        )
        d = d / d.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

        def moments(x):
            phase = x.unsqueeze(-1) * self.t.to(dtype=x.dtype)
            err = (phase.cos().mean(-3) - self.phi.to(dtype=x.dtype)).square()
            return err + phase.sin().mean(-3).square()

        def block(x):
            q = x @ d
            err = torch.cat(
                [
                    checkpoint(moments, p, use_reentrant=False, preserve_rng_state=False)
                    for p in q.split(SIG_TIME)
                ],
                0,
            )
            return ((err @ self.weights.to(dtype=x.dtype)) * x.size(-2)).mean()

        return sum(len(x) * block(x) for x in z.split(8)) / len(z)


class SerialGraphs:
    """One stream, independent fixed shapes, cloned outputs before the next replay.

    The caller supplies the inputs before replay. Each capture must use distinct
    static input buffers, must not consume outputs of earlier captures and must
    allocate all reusable gradient buffers during capture.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        with torch.cuda.device(self.device):
            self.pool = torch.cuda.graph_pool_handle()
            self.side = torch.cuda.Stream(device=self.device)
            self.owner = torch.cuda.current_stream(self.device)
        self.graphs = {}

    def _check(self):
        if torch.cuda.current_stream(self.device) != self.owner:
            raise RuntimeError("All operations must run on the pool's owner stream")

    def capture(self, key, fn, clear):
        self._check()
        if key in self.graphs:
            raise ValueError("Duplicate graph")
        with torch.cuda.device(self.device):
            rng = torch.cuda.get_rng_state(self.device)
            try:
                self.side.wait_stream(self.owner)
                with torch.cuda.stream(self.side):
                    clear()
                    fn()
                    clear()
                self.owner.wait_stream(self.side)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.side, pool=self.pool):
                    out = fn()
                if not isinstance(out, tuple) or not all(torch.is_tensor(t) for t in out):
                    raise ValueError("Return the result and gradients as a tensor tuple")
                self.graphs[key] = (graph, tuple(t.detach() for t in out))
            finally:
                torch.cuda.set_rng_state(rng, self.device)

    def replay(self, key):
        self._check()
        graph, out = self.graphs[key]
        graph.replay()
        return tuple(t.detach().clone() for t in out)
