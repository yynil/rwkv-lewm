import copy
import hashlib
from pathlib import Path
from unittest.mock import patch
import torch
import torch.utils.cpp_extension
from adapter import fused_dynamics
from arms import PushModel
from pair import Pair, SEED, SIG_SEED
from validation_model import cached_op
from engine import Update, optimizer, immediate
from episodes import CUT, BATCH, STRIDE
from regularize import PackedBridge, SIGReg, SIG, SADL
from push_data import REV

ROOT = Path(__file__).resolve().parent
ARMS = ("full", "tb8")


def models():
    torch.manual_seed(SEED)
    with patch.object(torch.utils.cpp_extension, "load", cached_op):
        model = PushModel(True)
        fused = fused_dynamics()
        fused.load_state_dict(model.dynamics.state_dict(), strict=True)
        model.dynamics = fused
    assert model.sequence_pos_embedding is None and isinstance(model.fuse, torch.nn.Identity)
    assert not any(
        isinstance(q, torch.nn.modules.batchnorm._BatchNorm) for q in model.encoder.modules()
    )
    return [model.cuda(), copy.deepcopy(model)]


class Matched(Pair):
    def __init__(self, ds, chunk=64, ready=None):
        torch.use_deterministic_algorithms(True)
        self.models = models() if ready is None else ready
        self.opts = [optimizer(m) for m in self.models]
        self.chunk = chunk
        self.sig = [SIGReg(17, 1024).cuda() for _ in ARMS]
        self.stream = [torch.Generator(device="cuda").manual_seed(SIG_SEED) for _ in ARMS]
        self.reg = [PackedBridge(s).cuda() for s in self.sig]
        self.spec = dict(
            data=REV,
            train=ds.info["train_hash"],
            val=ds.info["val_hash"],
            arms=list(ARMS),
            seed=SEED,
            sig_seed=SIG_SEED,
            chunk=chunk,
            frameskip=STRIDE,
            batch=BATCH,
            block=CUT,
            sig=SIG,
            sadl=SADL,
            clip=1.0,
            lr=5e-5,
            betas=[0.9, 0.95],
            weight_decay=0.001,
            torch=str(torch.__version__),
            epochs=10,
            phase=0,
            tail="keep",
            targets="attached",
            code={
                s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest()
                for s in [
                    "matched.py",
                    "episodes.py",
                    "engine.py",
                    "regularize.py",
                    "recurrence.py",
                    "../phase2/dynamics.py",
                    "../phase2/arms.py",
                    "../phase2/push_data.py",
                    "../sadl_reference.py",
                    "../pair.py",
                    "../stateful_cuda/adapter.py",
                    "../stateful_cuda/stateful.py",
                    "../stateful_cuda/build/x070.so",
                    "../stateful_cuda/scan.cu",
                    "../../src/rwkv_lewm/modules.py",
                    "../../src/rwkv_lewm/model.py",
                    "../../src/rwkv_lewm/encoders.py",
                ]
            },
        )
        torch.manual_seed(SEED)

    def step(self, raw, check=False, initial=False, call=immediate, warm=False):
        cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        results = {}
        for i, name in enumerate(ARMS):
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu)
            update = Update(
                self.models[i],
                self.opts[i],
                self.reg[i],
                self.stream[i],
                raw,
                i == 1,
                self.chunk,
                check,
            )
            row = update.run(call, warm and i == 0)
            results[name] = row
            if not i:
                after = (torch.get_rng_state(), torch.cuda.get_rng_state())
                if initial:
                    pred = update.pred.detach()
            else:
                assert torch.equal(after[0], torch.get_rng_state()) and torch.equal(
                    after[1], torch.cuda.get_rng_state()
                )
                if initial:
                    call("same_predictions", 0.01, exact, pred, update.pred.detach())
                    for key in (
                        "pred",
                        "loss",
                        "sig",
                        "sadl",
                        "persistence",
                        "H_energy",
                        "Z_energy",
                    ):
                        assert row[key] == results["full"][key], key
            del update
        assert torch.equal(self.stream[0].get_state(), self.stream[1].get_state())
        return results


def exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)
