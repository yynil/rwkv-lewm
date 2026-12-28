"""Paired intervention on the backward pass from INTACT, using the same Hybrid forward graph."""

import os
import math
import hashlib
from pathlib import Path
import torch
import hybrid_models as h
import intact_models as base
from engine import Update as World, optimizer
from episodes import BATCH, CUT, STRIDE
from pair import Pair, SEED, SIG_SEED
from regularize import PackedBridge, SIGReg, SADL

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/pusht-intent-s3072"
ARMS = ("A", "B", "C")
EPOCHS = h.EPOCHS
SIG_WEIGHT = h.SIG_WEIGHT


def signature():
    paths = {os.path.relpath((h.ROOT / k).resolve(), ROOT): v for k, v in h.signature().items()}
    for path in [*ROOT.glob("*.py"), ROOT / "env.sh", ROOT.parent / "diagnostics/frozen.py"]:
        paths[os.path.relpath(path, ROOT)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return paths


def private(name):
    return name.startswith(("context.", "intent_actor.net."))


def world_state(m):
    return {n: t for n, t in m.state_dict().items() if not private(n)}


def same_world(a, c):
    left, right = world_state(a), world_state(c)
    assert left.keys() == right.keys()
    assert torch.stack([(t == right[k]).all() for k, t in left.items()]).all(), "A/C world diverged"


class Update(h.Update):
    def __init__(self, name, *args):
        super().__init__(*args)
        self.variant = name
        self.world = [p for k, p in self.m.named_parameters() if not private(k)]
        self.actor = [p for k, p in self.m.named_parameters() if private(k)]
        assert set(self.actor) == set(self.m.intent_actor.net.parameters()) | set(
            self.m.context.parameters()
        )
        assert not set(self.actor).intersection(self.world)

    def heads(self):
        if self.variant == "A":
            World.heads(self)
        else:
            super().heads()

    def penalty(self):
        sig, info = self.bridge.evaluate(self.h, self.z, self.counts, self.stream)
        reg = info["rvp_loss"]
        raw = info["spectral_penalty"]
        torch.testing.assert_close(reg.detach(), SADL * raw, rtol=1e-6, atol=1e-8)
        wm = self.mse + SIG_WEIGHT * sig + reg
        action = wm.new_zeros(())
        # The action loss can enter the world through shared parameters OR the
        # explicit leaf boundaries of the episode VJP tape. Restrict BOTH routes.
        if self.variant != "A":
            action = self.intent.detach()
            if self.variant == "B":
                self.intent.backward()
            else:
                self.intent.backward(inputs=self.actor)
            assert all(p.grad is not None for p in self.actor)
        else:
            assert all(p.grad is None for p in self.actor)
        leaves = [self.h, self.z, self.src, self.y]
        if self.variant != "B":
            assert all(p.grad is None for p in self.world + leaves)
        if self.check:

            def norm(tensors):
                norms = [p.grad.norm() for p in tensors if p.grad is not None]
                return torch.stack(norms).norm() if norms else wm.new_zeros(())

            self.stats.update(
                intent_to_world=norm(self.world),
                intent_to_latents=norm(leaves),
                intent_context=norm(list(self.m.context.parameters())),
            )
            for k in ("intent_to_world", "intent_to_latents"):
                assert bool(self.stats[k] > 0) == (self.variant == "B")
        self.stats.update(
            world_loss=wm.detach(),
            action_loss=action,
            loss=wm.detach() + action,
            sig=sig.detach(),
            sadl=reg.detach(),
            sadl_raw=raw.detach(),
            supply=info["mincut_capacity"],
            demand=info["target_capacity"],
        )
        wm.backward()

    def finish(self):
        # A combined clipping coefficient would let actor gradients change the C world.
        self.stats["encoder_grad"] = next(self.m.encoder.parameters()).grad.norm()
        for key, params in (("grad", self.world), ("actor_grad", self.actor)):
            # With no actor gradients (A), PyTorch returns a scalar zero on CPU.
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            self.stats[key] = norm.to(self.device)
        assert torch.equal(torch.stack([q.num_batches_tracked for q in self.bn]), self.seen + 1)
        row = dict(
            zip(self.stats, torch.stack(list(self.stats.values())).detach().tolist(), strict=True)
        )
        if not all(math.isfinite(x) for x in row.values()):
            raise FloatingPointError(row)
        if self.check:
            assert row["encoder_grad"] > 0 and (row["actor_grad"] > 0) == (self.variant != "A")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if self.gpu:
            torch.cuda.synchronize()
            row.update(
                peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
            )
        return row


class Three(Pair):
    rng = base.Four.rng

    def __init__(self, ds, device):
        torch.use_deterministic_algorithms(True)
        self.device = device
        self.models = [h.Model("Hybrid", device) for _ in ARMS]
        for m in self.models:
            assert m.intent_actor.core.dynamics is m.dynamics
        for m in self.models[1:]:
            h.equal_weights(self.models[0].state_dict(), m.state_dict())
        self.opts = [optimizer(m) for m in self.models]
        self.stream = [torch.Generator(device=device).manual_seed(SIG_SEED) for _ in ARMS]
        self.reg = [PackedBridge(SIGReg(17, 1024)).to(device) for _ in ARMS]
        for reg in self.reg:
            reg.output_weight = SIG_WEIGHT
        self.zero = torch.tensor(
            [-u / s for u, s in zip(ds.info["action_mean"], ds.info["action_std"])],
            device=device,
            dtype=torch.float32,
        ).repeat(5)
        counts = {a: sum(p.numel() for p in m.parameters()) for a, m in zip(ARMS, self.models)}
        assert max(counts.values()) / min(counts.values()) < 1.01
        self.spec = dict(
            task="pusht",
            data=ds.info,
            arms=list(ARMS),
            layout={a: h.LAYOUT["Hybrid"] for a in ARMS},
            treatments=dict(A="world only", B="joint", C="actor-only INTACT gradient"),
            clipping="separate world and actor, global norm 1.0 each",
            local_window=h.WINDOW,
            attention="causal RoPE 16x64",
            seed=SEED,
            sig_seed=SIG_SEED,
            sig=SIG_WEIGHT,
            sadl={a: SADL for a in ARMS},
            local=base.LOCAL,
            goal=base.GOAL,
            goal_horizon=base.HORIZON,
            history="whole episode",
            segment=CUT,
            truncated=False,
            batch=BATCH,
            chunk=base.CHUNK,
            stride=STRIDE,
            epochs=EPOCHS,
            tail="keep",
            precision="CUDA BF16 AMP, FP32 master and recurrent matrix"
            if device == "cuda"
            else "CPU reference",
            detach_target=False,
            actor_micro=base.MICRO,
            sadl_application="once, additive rvp_loss",
            upstream="193a50621ddfc47a5a5f07c5a93c700b2b22fefc",
            lr=5e-5,
            schedule="constant",
            betas=[0.9, 0.95],
            weight_decay=0.001,
            clip=1.0,
            parameters=counts,
            torch=str(torch.__version__),
            device=device,
            code=signature(),
        )
        torch.manual_seed(SEED)

    def step(self, raw, check=False, initial=False):
        before = self.rng()
        rows = {}
        for i, name in enumerate(ARMS):
            torch.set_rng_state(before[0])
            if self.device == "cuda":
                torch.cuda.set_rng_state(before[1])
            obj = Update(
                name,
                self.models[i],
                self.opts[i],
                self.reg[i],
                self.stream[i],
                raw,
                self.zero,
                check,
            )
            rows[name] = obj.run()
            if name == "B":
                after = self.rng()
            elif name == "C":
                assert all(torch.equal(a, b) for a, b in zip(after, self.rng(), strict=True))
            del obj
        assert all(torch.equal(g.get_state(), self.stream[0].get_state()) for g in self.stream)
        same_world(self.models[0], self.models[2])
        for field in (
            "pred",
            "grad",
            "sig",
            "world_loss",
            "H_energy",
            "Z_energy",
            "sadl",
            "encoder_grad",
            "boundary_grad",
        ):
            assert rows["A"][field] == rows["C"][field], field
        if initial:
            for field in (
                "pred",
                "world_loss",
                "target_grad",
                "sig",
                "sadl",
                "actor_grad",
                "action_loss",
                "local_nll",
                "goal_nll",
            ):
                assert rows["B"][field] == rows["C"][field], field
            for k, v in self.models[1].state_dict().items():
                if private(k):
                    assert torch.equal(v, self.models[2].state_dict()[k])
            assert not torch.equal(
                self.models[1].intent_actor.net[-1].weight,
                self.models[0].intent_actor.net[-1].weight,
            )
        return rows
