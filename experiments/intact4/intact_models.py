"""Four matched INTACT variants on compact episodes. No process-wide patch to training."""

import copy
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.utils.cpp_extension
from adapter import fused_dynamics
from arms import PushModel
from engine import Update, optimizer
from episodes import BATCH, CUT, STRIDE
from jepa import JEPA
from pair import SEED, SIG_SEED, Pair
from regularize import SADL, PackedBridge, SIGReg, packed_sig
from shared_model import SharedActor
from torch.utils.checkpoint import checkpoint
from validation_model import cached_op

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/pusht-intact4-s3072"
ARMS = ACTIVE = ("I-TS", "I-RS", "I-RSF", "I-RS8")
LONG = ARMS[-2:]
SIG_WEIGHT = 0.015
LOCAL = 0.1
GOAL = 0.05
HORIZON = 5
HISTORY = 3
EPOCHS = 10
CHUNK = 64
MICRO = 256


def small_graph(fn, *xs):
    if torch.is_grad_enabled() and len(xs[0]) > MICRO:
        return torch.cat(
            [
                checkpoint(fn, *pieces, use_reentrant=False, preserve_rng_state=True)
                for pieces in zip(*(x.split(MICRO) for x in xs))
            ]
        )
    return fn(*xs)


class ActorQuery:
    """Ephemeral query over [current, endpoint] with the identical dynamics weights.
    Its returned recurrent state is discarded. The input history is strictly pre-action."""

    def __init__(self, dynamics):
        self.dynamics = dynamics

    def __call__(self, state, previous, actor=False):
        assert actor and state.shape[1] == 2

        def query(x, p):
            return self.dynamics(x, None, cond=p.expand(-1, 2, -1))[0][:, -1:]

        return None, small_graph(query, state, previous)


class IntentModel(PushModel):
    action_parameters = JEPA.action_parameters
    action_nll = JEPA.action_nll

    def __init__(self, rwkv, device):
        torch.manual_seed(SEED)
        with patch.object(torch.utils.cpp_extension, "load", cached_op):
            super().__init__(rwkv)
            if rwkv and device == "cuda":
                fused = fused_dynamics()
                fused.load_state_dict(self.dynamics.state_dict())
                self.dynamics = fused
        torch.manual_seed(SEED + 41)
        self.intent_actor = SharedActor(192, 10, 576, 4, False, ActorQuery(self.dynamics))
        self.context = torch.nn.Linear(192, 192, bias=False)
        self.to(device)

    def policy_input(self, prev, mem):
        return self.action_encoder(prev) + self.context(mem)

    def act(self, z, goal, prev, mem):
        return self.intent_actor.action_mean(z, goal - z, self.policy_input(prev, mem))


def aligned(counts, device):
    """Frame offsets for a packed t->min(t+5,last) goal; no next-episode wrap."""
    start = np.cumsum((0,) + counts[:-1])
    lengths = np.zeros(counts[0], dtype=np.int64)
    for n in counts[1:]:
        lengths[:n] += 1
    idx = []
    for t, n in enumerate(counts[1:]):
        idx.append(start[np.minimum(lengths[:n], t + HORIZON)] + np.arange(n))
    return torch.as_tensor(np.concatenate(idx), device=device)


def previous(values, sizes, first, cut=False):
    parts = values.split(sizes)
    out = [first.expand(sizes[0], -1)]
    for t, n in enumerate(sizes[1:], 1):
        x = parts[t - 1][:n]
        out.append(x.detach() if cut and t % CUT == 0 else x)
    return torch.cat(out)


def window(model, z, actions, sizes):
    """Last prediction of each true H<=3 window, all endpoints supervised once."""
    a = model.action_encoder(actions)
    offsets = np.cumsum((0,) + sizes[:-1])
    out = []

    def last(x, u):
        return model.dynamics(x, None, cond=u)[0][:, -1]

    for width in range(1, min(HISTORY, len(sizes)) + 1):
        idx = []
        for t, n in enumerate(sizes):
            if min(t + 1, HISTORY) != width:
                continue
            idx.append(offsets[t - width + 1 : t + 1][None, :] + np.arange(n)[:, None])
        ix = torch.as_tensor(np.concatenate(idx), device=z.device)
        out.append(small_graph(last, z[ix], a[ix]))
    return torch.cat(out)


class WindowTape:
    def __init__(self, step):
        self.step = step
        self.history = []
        self.carry_grad = []
        self.links = []

    def forward(self, t, sizes):
        pass

    def readout(self):
        u = self.step
        del self.step
        return window(u.m, u.src, u.actions, u.counts[1:])


class IntentUpdate(Update):
    def __init__(self, m, opt, reg, stream, raw, arm, initial_action, check=False):
        super().__init__(m, opt, reg, stream, raw, arm == "I-RS8", CHUNK, check)
        self.arm = arm
        self.zero = initial_action

    def project(self):
        super().project()
        if self.arm not in LONG:
            self.tape = WindowTape(self)

    def heads(self):
        super().heads()
        sizes = self.counts[1:]
        prev = previous(self.actions, sizes, self.zero)
        # y_t contains a_t. Only y_(t-1), before pred_proj BN, can condition actor t.
        mem = previous(self.y, sizes, self.y.new_zeros(1, 192), self.cut)
        nxt = self.z[self.counts[0] :]
        goal = self.z.detach()[aligned(self.counts, self.device)]
        q = self.m.policy_input(prev, mem)
        self.nll = []
        for label, endpoint in [("local", nxt), ("goal", goal)]:
            s = self.m.action_nll(
                self.src, endpoint - self.src, prev, self.actions, previous_embedding=q
            )
            self.nll.append(s["loss"])
            self.stats[label + "_nll"] = s["loss"].detach()
            self.stats[label + "_mae"] = s["mae"].mean().detach()
        self.intent = LOCAL * self.nll[0] + GOAL * self.nll[1]
        self.stats["action_loss"] = self.intent.detach()

    def penalty(self):
        if self.arm in ACTIVE:
            sig, info = self.bridge.evaluate(self.h, self.z, self.counts, self.stream)
            raw = info["spectral_penalty"]
            weighted = info["rvp_loss"]
            torch.testing.assert_close(weighted.detach(), raw * SADL, rtol=1e-6, atol=1e-8)
            self.stats.update(supply=info["mincut_capacity"], demand=info["target_capacity"])
        else:
            sig = packed_sig(self.bridge.output_regularizer, self.z, self.counts, self.stream)
            raw = weighted = self.z.new_zeros(())
        base = self.mse + SIG_WEIGHT * sig + self.intent
        total = base + weighted
        torch.testing.assert_close(
            total.detach(), (base.detach() + 0.01 * raw), rtol=1e-6, atol=1e-8
        )
        self.stats.update(
            loss=total.detach(), sig=sig.detach(), sadl_raw=raw, sadl=weighted.detach()
        )
        total.backward()
        self.stats["actor_grad"] = self.m.intent_actor.net[-1].weight.grad.norm()
        if self.check:
            assert self.stats["actor_grad"] > 0

    def project_backward(self):
        if self.m.dynamics.rwkv:
            return super().project_backward()
        from metrics import scalar_metrics

        self.sources.backward(self.src.grad)
        self.z_graph.backward(self.z.grad)
        self.stats.update(
            H_grad=self.h.grad.norm(),
            Z_grad=self.z.grad.norm(),
            **scalar_metrics(self.h[None], self.z[None]),
        )


def signature():
    paths = [
        ROOT / x
        for x in [
            "intact_models.py",
            "accept_four.py",
            "../intact/results/pusht_cases.json",
            "experiment.py",
            "evaluation.py",
            "../phase2/arms.py",
            "../phase2/simulation.py",
            "../cem_env.py",
            "../windows.py",
            "../trajectory/checks.py",
            "../stateful_cuda/validation_model.py",
            "../phase2/dynamics.py",
            "../phase2/lewm_module.py",
            "../phase2/push_data.py",
            "../phase2/validation.py",
            "../phase2/offline.py",
            "../phase2/planning.py",
            "../trajectory/episodes.py",
            "../trajectory/engine.py",
            "../trajectory/regularize.py",
            "../trajectory/recurrence.py",
            "../trajectory/train_episodes.py",
            "../pair.py",
            "../sadl_reference.py",
            "../stateful_cuda/adapter.py",
            "../stateful_cuda/stateful.py",
            "../stateful_cuda/build/x070.so",
            "../stateful_cuda/scan.cu",
            "../intact/upstream/src/model/shared_model.py",
            "../intact/upstream/src/model/jepa.py",
            "../../train.py",
            "../metrics.py",
        ]
    ]
    paths += sorted((ROOT.parent.parent / "src/rwkv_lewm").rglob("*.py"))
    return {
        os.path.relpath(p.resolve(), ROOT): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


class Four(Pair):
    def __init__(self, ds, device):
        torch.use_deterministic_algorithms(True)
        self.device = device
        t = IntentModel(False, device)
        r = IntentModel(True, device)
        for key, x in t.state_dict().items():
            if not key.startswith("dynamics."):
                assert torch.equal(x, r.state_dict()[key]), key
        self.models = [t, r, copy.deepcopy(r), copy.deepcopy(r)]
        for m in self.models:
            assert m.intent_actor.core.dynamics is m.dynamics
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
        self.spec = dict(
            task="pusht",
            data=ds.info,
            arms=list(ARMS),
            seed=SEED,
            sig_seed=SIG_SEED,
            sig=SIG_WEIGHT,
            sadl={a: SADL if a in ACTIVE else 0 for a in ARMS},
            local=LOCAL,
            goal=GOAL,
            goal_horizon=HORIZON,
            history=HISTORY,
            cut=CUT,
            batch=BATCH,
            chunk=CHUNK,
            stride=STRIDE,
            epochs=EPOCHS,
            tail="keep",
            precision="encoder and dynamics CUDA BF16 AMP, FP32 master and matrix state"
            if device == "cuda"
            else "CPU reference",
            detach_target=False,
            actor_micro=MICRO,
            sadl_application="once, additive rvp_loss",
            upstream="193a50621ddfc47a5a5f07c5a93c700b2b22fefc",
            lr=5e-5,
            schedule="constant",
            betas=[0.9, 0.95],
            weight_decay=0.001,
            clip=1.0,
            parameters={
                a: sum(p.numel() for p in m.parameters()) for a, m in zip(ARMS, self.models)
            },
            torch=str(torch.__version__),
            device=device,
            code=signature(),
        )
        torch.manual_seed(SEED)

    def rng(self):
        return [torch.get_rng_state()] + (
            [torch.cuda.get_rng_state()] if self.device == "cuda" else []
        )

    def step(self, raw, check=False, initial=False):
        before = self.rng()
        rows = {}
        for i, name in enumerate(ARMS):
            torch.set_rng_state(before[0])
            if self.device == "cuda":
                torch.cuda.set_rng_state(before[1])
            update = IntentUpdate(
                self.models[i],
                self.opts[i],
                self.reg[i],
                self.stream[i],
                raw,
                name,
                self.zero,
                check,
            )
            row = update.run()
            rows[name] = row
            if name == "I-RSF":
                after = self.rng()
                if initial:
                    pred = update.pred.detach()
            elif name == "I-RS8":
                assert all(torch.equal(a, b) for a, b in zip(after, self.rng()))
                if initial:
                    torch.testing.assert_close(pred, update.pred.detach(), rtol=0, atol=0)
                    for k in [
                        "sig",
                        "pred",
                        "local_nll",
                        "goal_nll",
                        "target_grad",
                        "persistence",
                        "H_energy",
                        "Z_energy",
                    ]:
                        assert row[k] == rows[ARMS[i - 1]][k], (name, k)
                    if name == "I-RS8":
                        assert row["loss"] == rows["I-RSF"]["loss"]
            if initial:
                assert row["sig"] == rows[ARMS[0]]["sig"]
            del update
        assert all(torch.equal(g.get_state(), self.stream[0].get_state()) for g in self.stream)
        return rows
