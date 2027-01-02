"""Shared causal world adaptation on the demonstration prefix. Evaluation uses the original five-phase cadence."""

import hashlib
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from front import Front, check, tower
from policy_inputs import World, demo_arrays
from vision_data import past_indices, grid
from stem import group
import prefix_jepa, robot
from study20 import sample_order, seed_current
from j_heads import Head, Parallel, policy_loss, configure

COUNT = 40000
SEEDS = (1000, 2000)
ARMS = ("J1", "J2", "J3", "J4")
HORIZONS = (2, 4, 8, 10)


def digest(items):
    h = hashlib.sha256()
    for name, w in sorted(items.items()):
        h.update(str((name, w.shape, w.dtype)).encode())
        h.update(w.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


class Track:
    """Adapt cadence to also retain the output preceding the current observation."""

    def __init__(self, source):
        self.source = source
        self.m, self.mu, self.std = source.m, source.mu, source.std

    def encode(self, v):
        self.h, z = self.source.encode(v)
        return self.h, z

    def step(self, z, state, delta):
        y, s = self.source.step(z, None if state is None else state[0], delta)
        return y, (s, y)


class Net(nn.Module):
    hybrid = True

    def __init__(self, actor, arm, seed):
        super().__init__()
        self.front = actor.front
        self.m = actor.world.m
        self.low_rank = arm in ("J1", "J3")
        self.kind = "mlp" if arm in ("J1", "J2") else "transformer"
        seed_current(seed + 145)
        self.groups = {}
        for name, m in [
            ("tower", self.front.tower),
            ("connector", self.front.connector),
            ("world", self.m),
        ]:
            self.groups[name] = configure(m, self.low_rank)
        if not self.low_rank:
            # The very first RWKV layer creates V rather than mixing with an earlier layer.
            for key in ("v0", "v1", "v2"):
                getattr(self.m.dynamics.layers[0].att, key).requires_grad_(False)
            self.groups["world"] = [p for p in self.groups["world"] if p.requires_grad]
        seed_current(seed)
        self.head = (Head() if self.kind == "mlp" else Parallel()).cuda()
        self.groups["head"] = list(self.head.parameters())
        self.learn = {k: v for k, v in self.named_parameters() if v.requires_grad}
        assert all(t.dtype == torch.float32 for t in self.learn.values())
        assert len(self.learn) == sum(len(x) for x in self.groups.values())
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.front.eval()
        self.m.eval()
        return self

    def plan(self, v, w, p, noise):
        return self.head(v, w, p) * 100.0 + p[:, None]

    def current(self, rgb):
        v = grid(self.front, rgb)
        h = self.m.encoder(group(v))
        return v, h, self.m.projector(h)

    def past(self, rgb):
        return self.current(rgb)[2]


class Joint:
    def __init__(self, arm, seed):
        assert arm in ARMS and seed in SEEDS
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("high")
        torch.cuda.set_device(0)
        check()
        self.world = Track(World())
        self.front = Front()
        self.initial_tower = digest(self.front.tower.state_dict())
        self.net = Net(self, arm, seed)
        self.pm = self.am = torch.zeros(2, device="cuda")
        self.ps = self.ad = torch.ones(2, device="cuda")
        self.reg = robot.w.PackedBridge(robot.C.TimeSIG(17, 1024)).cuda()
        self.reg.output_weight = 0.015
        self.reg.bridge_weight = 0.01
        self.sig = torch.Generator(device="cuda").manual_seed(49317 + seed)
        self.order = sample_order(seed, COUNT)
        self.ep, self.frame, ends, p, a = demo_arrays()
        self.ends = torch.tensor(ends[self.ep], device="cuda")
        self.p, self.a = p.cuda(), a.cuda()
        self.delta = self.a - self.p
        path = tower.ROOT / "data/rgb.bin"
        assert tower.sha(path) == tower.RGB
        self.rgb = torch.from_numpy(np.memmap(path, np.uint8, mode="c", shape=(25650, 96, 96, 3)))
        self.initial = digest(self.net.head.state_dict())
        seed_current(seed + 811)

    def reset(self, *a):
        pass

    def query(self, z, state):
        prev = torch.zeros_like(z) if state is None else state[1]
        return torch.stack((self.world.h, z, prev), 1)

    def inputs(self, index):
        depth, row, col, past = past_indices(index, self.frame)
        assert len(index) == 32 and np.all(self.ep[index[col]] == self.ep[past])
        assert np.all(self.frame[past] + 5 <= self.frame[index[col]])
        v, h, cur = checkpoint(self.net.current, self.rgb[index], use_reentrant=False)
        hist = torch.cat(
            [checkpoint(self.net.past, x, use_reentrant=False) for x in self.rgb[past].split(24)]
        )
        b = len(index)
        d = int(max(depth))
        dev = cur.device
        last = torch.as_tensor(depth, device=dev)
        ids = torch.arange(b, device=dev)
        z = cur.new_zeros((b, d + 1, 192))
        ctrl = cur.new_zeros((b, d, 5, 2))
        z[col, row] = hist
        z[ids, last] = cur
        ctrl[col, row] = self.delta[past[:, None] + np.arange(5)]
        u = (ctrl.flatten(2) / 100 - self.world.mu) / self.world.std
        k = torch.as_tensor(index, device=dev)
        ix = k[:, None] + torch.arange(50, device=dev)
        end = self.ends[k, None]
        return v, h, cur, z, u, last, ids, self.p[k], self.a[ix.minimum(end)], ix <= end

    def loss(self, index, verify=False):
        # The policy only sees observations through t and controls strictly before t.
        v, h, cur, z, u, last, ids, p, label, mask = self.inputs(index)
        m = self.net.m
        d = u.shape[1]
        valid = torch.arange(d, device=z.device)[None, :] < last[:, None]
        y = m.dynamics(z[:, :-1], cond=m.action_encoder(u))[0]
        prev = torch.where(
            last[:, None] > 0, y[ids, (last - 1).clamp_min(0)], torch.zeros_like(cur)
        )
        w = torch.stack((h, cur, prev), 1)
        plan = self.net.head(v, w, p)
        policy = policy_loss(plan, p, label, mask)
        # All latent losses are on completed transitions. The positions after 'last'
        # are padding and make no contribution. Targets remain differentiable.
        target = z[:, 1:]

        def err(x, vld):
            return ((x - target).square().mean(-1) * vld).sum() / vld.sum().clamp_min(1)

        jepa = err(m.pred_proj(y.flatten(0, 1)).view_as(y), valid)
        direct0 = prefix_jepa.query(m, z[:, 0], torch.zeros_like(cur), u)
        mid = last // 2
        ix = (mid[:, None] + torch.arange(d, device=z.device)).clamp_max(d - 1)
        mem = torch.where(mid[:, None] > 0, y[ids, (mid - 1).clamp_min(0)], torch.zeros_like(cur))
        post = prefix_jepa.query(m, z[ids, mid], mem, u[ids[:, None], ix])
        vm = torch.arange(d, device=z.device)[None, :] < (last - mid)[:, None]
        direct1 = ((post - target[ids[:, None], ix]).square().mean(-1) * vm).sum() / vm.sum()
        direct = (err(direct0, valid) + direct1) * 0.5
        x = z[:, 0]
        state = None
        ar = []
        for j in range(max(HORIZONS)):
            o, state = m.dynamics.step(x, state, m.action_encoder(u[:, j]))
            x = m.pred_proj(o)
            if j + 1 in HORIZONS:
                keep = valid[:, j]
                ar.append(
                    ((x - target[:, j]).square().mean(-1) * keep).sum() / keep.sum().clamp_min(1)
                )
        recur = torch.stack(ar).mean()
        sig, info = self.reg.evaluate(h, cur, [len(cur)], self.sig)
        sadl = info["rvp_loss"]
        raw = info["spectral_penalty"]
        total = policy + jepa + 0.25 * direct + 0.05 * recur + 0.015 * sig + sadl
        stats = dict(
            loss=total,
            action=policy,
            jepa=jepa,
            direct=direct,
            recursive=recur,
            sig=sig,
            sadl=sadl,
            sadl_raw=raw,
        )
        if verify:
            grad = torch.autograd.grad(jepa, cur, retain_graph=True)[0]
            assert grad[last > 0].norm(dim=1).min() > 0
            torch.testing.assert_close(sadl, 0.01 * raw, rtol=1e-5, atol=1e-6)
            assert torch.isfinite(total) and (last > 0).any()
            # Keep the autograd setting identical within each causal comparison.
            changed = u.masked_fill(~valid[:, :, None], 0.257)

            def predict(ctrl):
                return (
                    m.dynamics(z[:, :-1], cond=m.action_encoder(ctrl))[0],
                    prefix_jepa.query(m, z[:, 0], torch.zeros_like(cur), ctrl),
                )

            def agree(left, right):
                for l, r in zip(left, right, strict=True):
                    torch.testing.assert_close(l[valid], r[valid], rtol=0, atol=0)

            changed_train = predict(changed)
            agree((y, direct0), changed_train)
            for l, r in zip((y, direct0), changed_train, strict=True):
                gl = torch.autograd.grad(l[valid].square().mean(), z, retain_graph=True)[0]
                gr = torch.autograd.grad(r[valid].square().mean(), z, retain_graph=True)[0]
                torch.testing.assert_close(gl, gr, rtol=0, atol=0)
            with torch.no_grad():
                normal = predict(u)
                agree(normal, predict(changed))
                rel = [
                    float((x[valid] - p[valid]).norm() / p[valid].norm())
                    for x, p in zip((y, direct0), normal)
                ]
                print("grad vs inference relative L2", rel, flush=True)
                assert max(rel) < 0.025
                assert (
                    policy_loss(plan, p, label.masked_fill(~mask[:, :, None], 999.0), mask)
                    == policy
                )
                self.proof = dict(
                    target_grad=float(grad.norm()),
                    padding=True,
                    padding_grad=True,
                    inference_gap=rel,
                    head=digest({"plan": plan}),
                    observed=digest({"v": v, "w": w}),
                    frames=int(valid.sum()) + len(p),
                )
        return total, {k: v.detach() for k, v in stats.items()}, mask
