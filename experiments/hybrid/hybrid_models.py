"""Use the existing full-episode SADL + INTACT objective and re-entrant VJP tape."""

import hashlib
from pathlib import Path
import os
from unittest.mock import patch

import intact_models as base
import torch
import torch.utils.cpp_extension
from engine import optimizer
from episodes import BATCH, CUT, STRIDE
from metrics import scalar_metrics
from pair import Pair, SEED, SIG_SEED
from regularize import PackedBridge, SADL, SIGReg
from sequence import EpisodeDynamics, LAYOUT, WINDOW
from validation_model import cached_op

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/pusht-hybrid-s3072"
ARMS = tuple(LAYOUT)
EPOCHS = base.EPOCHS
SIG_WEIGHT = base.SIG_WEIGHT


class Model(base.IntentModel):
    def __init__(self, arm, device):
        super().__init__(False, "cpu")
        with patch.object(torch.utils.cpp_extension, "load", cached_op):
            self.dynamics = EpisodeDynamics(arm, fused=device == "cuda")
        self.intent_actor.core.dynamics = self.dynamics
        self.to(device)


class Update(base.IntentUpdate):
    def __init__(self, m, opt, reg, stream, raw, initial_action, check):
        # I-RSF selects the full-episode tape, no truncation and one SADL addition.
        super().__init__(m, opt, reg, stream, raw, "I-RSF", initial_action, check)
        assert not self.cut and self.arm in base.LONG and self.arm in base.ACTIVE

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
        for key, grads in (
            ("decay_grad", [b.att.w0.grad for b in self.m.dynamics.layers if hasattr(b, "att")]),
            (
                "qkv_grad",
                [b.attn.to_qkv.weight.grad for b in self.m.dynamics.layers if hasattr(b, "attn")],
            ),
        ):
            if grads:
                self.stats[key] = torch.stack([g.norm() for g in grads]).norm()


def signature():
    # Keep the existing upstream, kernel, dataset cases and trainer fingerprints.
    paths = {
        os.path.relpath((base.ROOT / k).resolve(), ROOT): v for k, v in base.signature().items()
    }
    for name in (
        "sequence.py",
        "hybrid_models.py",
        "accept_three.py",
        "test_sequence.py",
        "hybrid_eval.py",
        "experiment.py",
        "env.sh",
    ):
        paths[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    return paths


def equal_weights(left, right):
    assert left.keys() == right.keys()
    assert all(
        torch.equal(x, right[key]) and x.data_ptr() != right[key].data_ptr()
        for key, x in left.items()
    )


class Three(Pair):
    rng = base.Four.rng

    def __init__(self, ds, device):
        torch.use_deterministic_algorithms(True)
        self.device = device
        self.models = [Model(a, device) for a in ARMS]
        full, rw, hybrid = self.models

        def common(m):
            return {k: v for k, v in m.state_dict().items() if not k.startswith("dynamics.layers.")}

        for m in self.models[1:]:
            equal_weights(common(full), common(m))
        for i, kind in enumerate(LAYOUT["Hybrid"]):
            ref = rw if kind == "R" else full
            equal_weights(
                ref.dynamics.layers[i].state_dict(), hybrid.dynamics.layers[i].state_dict()
            )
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
        counts = {a: sum(p.numel() for p in m.parameters()) for a, m in zip(ARMS, self.models)}
        assert max(counts.values()) / min(counts.values()) < 1.01
        self.spec = dict(
            task="pusht",
            data=ds.info,
            arms=list(ARMS),
            layout=LAYOUT,
            local_window=WINDOW,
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
            update = Update(
                self.models[i], self.opts[i], self.reg[i], self.stream[i], raw, self.zero, check
            )
            row = rows[name] = update.run()
            if initial:
                for k in ("sig", "persistence", "H_energy", "Z_energy", "sadl_raw"):
                    assert row[k] == rows[ARMS[0]][k], (name, k)
            del update
        assert all(torch.equal(g.get_state(), self.stream[0].get_state()) for g in self.stream)
        return rows
