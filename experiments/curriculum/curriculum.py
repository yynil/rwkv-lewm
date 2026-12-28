"""Paired staged world-model trainer. Full gradients across each 64/128/256-step segment."""

from unittest.mock import patch
import json
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import hybrid_models as hm
from recurrence import flat
from regularize import SIGReg
from pair import SEED
from episodes import Batch, BATCH
from bank import BANK, ROOT, sha

LENGTHS = (64,) * 3 + (128,) * 3 + (256,) * 4
HORIZONS = (4, 8, 16, 32, 64)
WEIGHT = 0.05
TEACHER = 8
ROLLOUT = 16
TOTAL = 1536
RUN = ROOT / "runs/paired"
STEPS = sum(TOTAL * 256 // t // BATCH for t in LENGTHS)
assert STEPS == 264


def read(p):
    return json.loads(p.read_text())


def schedule(epoch):
    size = LENGTHS[epoch - 1]
    rng = np.random.default_rng(SEED + epoch)
    # Packed IDs are unique for each trajectory and non-overlapping window.
    starts = np.arange(0, 256, size)
    ids = (np.arange(TOTAL)[:, None] * 256 + starts).flatten()
    batches = rng.permutation(ids).reshape(-1, BATCH)
    for batch in batches:
        yield batch, int(rng.integers(0, size - 64 + 1))


def make_batch(d, manifest, ids, length, anchor):
    n = len(ids)
    assert length in LENGTHS and 0 <= anchor <= length - 64
    assert len(set(ids)) == n and np.all(ids >= 0) and np.all(ids % length == 0)
    images = np.empty((length + 1, n, 224, 224, 3), dtype=np.uint8)
    actions = np.empty((length, n, 5, 2), np.float32)
    for col, key in enumerate(ids):
        i, lo = divmod(int(key), 256)
        row = manifest[i]
        assert row["steps"] == 256 and lo + length <= 256
        file = BANK / "train" / row["file"]
        assert sha(file) == row["sha"]
        with np.load(file) as data:
            images[:, col] = data["pixels"][lo : lo + length + 1]
            actions[:, col] = data["actions"][lo : lo + length].reshape(length, 5, 2)
    actions -= np.array(d.info["action_mean"], np.float32)
    actions /= np.array(d.info["action_std"], np.float32)
    assert np.isfinite(actions).all()
    raw = Batch(
        ids,
        (n,) * (length + 1),
        torch.from_numpy(images.reshape(-1, 224, 224, 3)),
        torch.from_numpy(actions.reshape(-1, 10)),
    )
    raw.anchor = anchor
    return raw


class TimeSIG(SIGReg):
    """Identical projection stream and all 128 examples at each time, bounded scratch."""

    def forward(self, z, generator):
        init = generator.get_state()

        def f(x):
            g = torch.Generator(device=x.device)
            g.set_state(init)
            return SIGReg.forward(self, x, g)

        # Consume exactly one direction matrix in the persistent stream.
        torch.randn(z.size(-1), self.num_proj, device=z.device, dtype=z.dtype, generator=generator)
        return sum(len(q) * checkpoint(f, q, use_reentrant=False) for q in z.split(8)) / len(z)


def predict(m, x, s, u):
    y, s = m.dynamics.step(x, s, m.action_encoder(u))
    return m.pred_proj(y), s


def multiscale(m, z, u, anchor, remat=True):
    """Batch first. Teacher prefix is live, then one initial Z and only future actions."""
    assert not m.pred_proj.training and z.shape[1] == u.shape[1] + 1
    state = None
    if anchor:
        _, state = m.dynamics(z[:, :anchor], cond=m.action_encoder(u[:, :anchor]))
    x = z[:, anchor]

    def segment(x, state, controls):
        seq = []
        for action in controls.unbind(1):
            x, state = predict(m, x, state, action)
            seq.append(x)
        return torch.stack(seq, dim=1), state

    parts = []
    for block in u[:, anchor : anchor + 64].split(8, dim=1):
        args = (x, state, block)
        if remat:
            part, state = checkpoint(segment, *args, use_reentrant=False)
        else:
            part, state = segment(*args)
        x = part[:, -1]
        parts.append(part)
    pred = torch.cat(parts, 1)
    ix = torch.tensor(HORIZONS, device=z.device)
    return (pred[:, ix - 1] - z[:, anchor + ix]).square().mean((0, 2))


def forced(m, x, u, retain=False):
    half = x.shape[1] // 2
    enc = m.action_encoder(u)
    left, s = m.dynamics(x[:, :half], cond=enc[:, :half])
    if retain:
        for t in flat(s):
            t.retain_grad()
    right, _ = m.dynamics(x[:, half:], s, enc[:, half:])
    return torch.cat((left, right), 1), s


class Replay:
    """Evaluate all rows before BN. Rebuild each complete trajectory graph with matching RNG."""

    def __init__(self, update):
        self.u = update
        self.history = []
        self.links = []
        self.carry_grad = []
        self.n = update.counts[0]
        self.t = len(update.counts) - 1
        assert update.counts == (self.n,) * (self.t + 1)

    def forward(self, t, sizes):
        # The parent trainer iterates short tape blocks. Here readout evaluates whole windows.
        pass

    def inputs(self, sl):
        return tuple(
            v.view(self.t, self.n, -1).transpose(0, 1)[sl] for v in (self.u.src, self.u.actions)
        )

    @torch.no_grad()
    def readout(self):
        rows = []
        for i in range(0, self.n, TEACHER):
            sl = slice(i, i + TEACHER)
            self.history.append(
                (sl, torch.get_rng_state(), torch.cuda.get_rng_state() if self.u.gpu else None)
            )
            rows.append(forced(self.u.m, *self.inputs(sl))[0])
        return torch.cat(rows).transpose(0, 1).reshape(-1, 192).detach().requires_grad_()

    def reverse(self, grad):
        u = self.u
        sl, cpu, gpu = self.history.pop()
        with torch.random.fork_rng(devices=[u.device.index] if u.gpu else []):
            torch.set_rng_state(cpu)
            if u.gpu:
                torch.cuda.set_rng_state(gpu)
            y, state = forced(u.m, *self.inputs(sl), retain=True)
            if u.check:
                expected = u.y.detach().view(self.t, self.n, -1).transpose(0, 1)[sl]
                torch.testing.assert_close(y.detach(), expected, atol=0, rtol=0)
            y.backward(grad.view(self.t, self.n, -1).transpose(0, 1)[sl])
            self.links.append(torch.stack([q.grad.norm() for q in flat(state)]).norm())
        if not self.history:
            del self.u


class Update(hm.Update):
    def project(self):
        super().project()
        self.tape = Replay(self)

    def heads(self):
        # Freeze prediction BN using the previous running buffers, before teacher updates.
        # No future target feeds the rollout. Target gradients still reach the encoder.
        b = self.counts[0]
        z = self.z.view(-1, b, 192).transpose(0, 1)
        u = self.actions.view(-1, b, 10).transpose(0, 1)
        scores = []
        self.m.pred_proj.eval()
        try:
            for s in range(0, b, ROLLOUT):
                sl = slice(s, s + ROLLOUT)
                loss = multiscale(self.m, z[sl], u[sl], self.raw.anchor) * len(z[sl]) / b
                scores.append(loss.detach())
                (WEIGHT * loss.sum()).backward()
        finally:
            self.m.pred_proj.train()
        aux = torch.stack(scores).sum(0)
        self.stats.update({f"ar{k}": v for k, v in zip(HORIZONS, aux)})
        self.stats["aux"] = WEIGHT * aux.sum()
        super().heads()

    def penalty(self):
        super().penalty()
        self.stats["loss"] = self.stats["loss"] + self.stats["aux"]

    def finish(self):
        if self.check:
            assert self.stats["target_grad"] > 0
            # At initialization all eight AdaLN residual gates are closed.
            if self.opt.state:
                assert self.stats["boundary_grad"] > 0
        return super().finish()


class Three(hm.Three):
    def __init__(self, d, device, bank_hash):
        super().__init__(d, device)
        for bridge in self.reg:
            bridge.output_regularizer = TimeSIG(17, 1024).to(device)
        self.spec.update(
            stages=list(LENGTHS),
            train_paths=TOTAL,
            history="full stage window",
            segment="two connected halves, no gradient cut",
            bank=bank_hash,
            horizons=[1, *HORIZONS],
            weights=[1.0] + [WEIGHT] * len(HORIZONS),
            batch=BATCH,
            teacher_tile=TEACHER,
            rollout_tile=ROLLOUT,
            updates=STEPS,
            implementation={p.name: sha(p) for p in sorted(ROOT.glob("*.py"))},
        )
        assert self.spec["epochs"] == len(LENGTHS)

    def step(self, raw, check=False, initial=False):
        with patch.object(hm, "Update", Update):
            return super().step(raw, check, initial)
