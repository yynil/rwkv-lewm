"""A single full-episode optimizer step with compact statistics and chunked ViT VJPs."""

import math
import time
import torch
from metrics import scalar_metrics
from episodes import antecedents, edges
from recurrence import Tape
from regularize import SIG, SADL


def immediate(label, budget, fn, *args):
    return fn(*args)


def pixels(raw, device):
    x = raw.to(device).permute(0, 3, 1, 2).float().div_(255)
    mu = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return x.sub_(mu).div_(std)


def optimizer(m):
    parameters = list(m.named_parameters())
    groups = [
        dict(
            params=[p for n, p in parameters if (n.endswith(".weight") and p.ndim >= 2) == decay],
            weight_decay=0.001 if decay else 0.0,
        )
        for decay in [True, False]
    ]
    return torch.optim.AdamW(groups, lr=5e-5, betas=(0.9, 0.95), foreach=False)


class Update:
    def __init__(self, m, opt, bridge, stream, raw, cut, chunk, check=False):
        self.m = m
        self.opt = opt
        self.bridge = bridge
        self.stream = stream
        self.raw = raw
        self.counts = raw.counts
        self.cut = cut
        self.chunk = chunk
        self.check = check
        self.device = next(m.parameters()).device
        self.gpu = self.device.type == "cuda"
        self.cls = []
        self.rng = []
        self.stats = {}

    def start(self):
        if self.gpu:
            torch.cuda.reset_peak_memory_stats()
        self.m.train()
        self.opt.zero_grad(set_to_none=True)
        self.bn = [q for q in self.m.modules() if isinstance(q, torch.nn.BatchNorm1d)]
        assert len(self.bn) == 2
        self.seen = torch.stack([q.num_batches_tracked for q in self.bn]).clone()
        assert sum(self.counts) == len(self.raw.pixels) and self.counts[0] == len(self.raw.ids)
        assert sum(self.counts[1:]) == len(self.raw.actions)
        self.actions = self.raw.actions.to(self.device)

    def encode(self, raw):
        x = pixels(raw, self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.gpu):
            return self.m._encoder_forward(x).float()

    @torch.no_grad()
    def first(self, raw):
        self.rng.append((torch.get_rng_state(), torch.cuda.get_rng_state() if self.gpu else None))
        self.cls.append(self.encode(raw).clone())

    def project(self):
        self.h = torch.cat(self.cls).requires_grad_()
        self.cls.clear()
        self.z_graph = self.m.projector(self.h)
        self.z = self.z_graph.detach().requires_grad_()
        self.sources = antecedents(self.z, self.counts)
        self.src = self.sources.detach().requires_grad_()
        self.tape = Tape(self.m, self.src, self.actions, self.counts, self.cut)

    def heads(self):
        self.y = self.tape.readout()
        self.pred = self.m.pred_proj(self.y)
        tgt = self.z[self.counts[0] :]
        self.mse = (self.pred - tgt).square().mean()
        self.stats.update(
            pred=self.mse.detach(), persistence=(self.src.detach() - tgt.detach()).square().mean()
        )
        if self.check:
            # Only target edges are connected at this point. The last state of
            # each episode has no outgoing edge once the source VJP is added.
            g = torch.autograd.grad(self.mse, self.z, retain_graph=True)[0]
            expected = 2 * (tgt.detach() - self.pred.detach()) / tgt.numel()
            torch.testing.assert_close(g[self.counts[0] :], expected, rtol=1.0e-5, atol=1.0e-10)
            last = []
            i = self.counts[0]
            for n, nxt in zip(self.counts[1:], self.counts[2:] + (0,)):
                if n > nxt:
                    last.append(g[i + nxt : i + n])
                i += n
            terminal = torch.cat(last)
            assert len(terminal) == self.counts[0] and terminal.norm(dim=1).min() > 0
            self.stats["target_grad"] = terminal.norm()

    def penalty(self):
        sig, info = self.bridge.evaluate(self.h, self.z, self.counts, self.stream)
        loss = self.mse + SIG * sig + info["rvp_loss"]
        torch.testing.assert_close(info["rvp_loss"].detach(), SADL * info["spectral_penalty"])
        self.stats.update(
            sig=sig.detach(),
            sadl_raw=info["spectral_penalty"],
            sadl=info["rvp_loss"].detach(),
            supply=info["mincut_capacity"],
            demand=info["target_capacity"],
            collapse=info["output_energy_scale"],
            loss=loss.detach(),
        )
        loss.backward()

    def project_backward(self):
        assert not self.tape.history and not self.tape.carry_grad
        self.sources.backward(self.src.grad)
        self.z_graph.backward(self.z.grad)
        self.stats.update(
            H_grad=self.h.grad.norm(),
            Z_grad=self.z.grad.norm(),
            boundary_grad=torch.stack(self.tape.links).norm()
            if self.tape.links
            else self.h.new_zeros(()),
            **scalar_metrics(self.h[None], self.z[None]),
        )
        self.stats["decay_grad"] = torch.stack(
            [layer.att.w0.grad.norm() for layer in self.m.dynamics.layers]
        ).norm()

    def replay(self, i, raw):
        start = i * self.chunk
        sl = slice(start, start + len(raw))
        cpu, gpu = self.rng[i]
        with torch.random.fork_rng(devices=[self.device.index] if self.gpu else []):
            torch.set_rng_state(cpu)
            if self.gpu:
                torch.cuda.set_rng_state(gpu)
            cls = self.encode(raw)
            if self.check:
                torch.testing.assert_close(cls.detach(), self.h[sl].detach(), rtol=0, atol=0)
            cls.backward(self.h.grad[sl])

    def finish(self):
        self.stats["encoder_grad"] = next(self.m.encoder.parameters()).grad.norm()
        self.stats["grad"] = torch.nn.utils.clip_grad_norm_(
            self.m.parameters(), 1.0, error_if_nonfinite=True
        )
        now = torch.stack([q.num_batches_tracked for q in self.bn])
        assert torch.equal(now, self.seen + 1)
        row = dict(zip(self.stats, torch.stack(list(self.stats.values())).detach().tolist()))
        if not all(math.isfinite(x) for x in row.values()):
            raise FloatingPointError(row)
        if self.check:
            assert row["encoder_grad"] > 0
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.gpu:
            torch.cuda.synchronize()
            row.update(
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
            )
        return row

    def run(self, call=immediate, warm=False):
        t = time.monotonic()
        call("start", 0.012, self.start)
        chunks = self.raw.pixels.split(self.chunk)
        for i, x in enumerate(chunks):
            call("vit_read", 0.31 if warm and i == 0 else 0.036, self.first, x)
        call("project", 0.065, self.project)
        for j, sizes in edges(self.counts):
            call("dynamics", 0.18 if warm and not j else 0.047, self.tape.forward, j, sizes)
        call("heads", 0.042, self.heads)
        call("loss", 0.225 if warm else 0.078, self.penalty)
        while self.tape.history:
            call("vjp", 0.044, self.tape.reverse, self.y.grad)
        call("project_vjp", 0.025, self.project_backward)
        for i, x in enumerate(chunks):
            call("vit_back", 0.094 if warm and i == 0 else 0.060, self.replay, i, x)
        result = call("step", 0.09, self.finish)
        result["wall_s"] = time.monotonic() - t
        return result
