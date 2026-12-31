"""Paired interventions on the frozen Hybrid prefix. The model weights never change."""
from pathlib import Path
import json
import torch
from accelerate_eval import capture, fast_front

ARMS = ("full", "no_world", "no_direct", "neither")


class Routing:
    """Two switches on the summands of TiedReadout.layer, shared across all depths."""
    def __init__(self, readout, train_rms):
        self.base = readout.layer
        self.rms = train_rms
        self.direct = torch.ones((), device="cuda", dtype=torch.bool)

    def layer(self, x, scale, field, depth):
        # Disable both the direct visual vector and its scene-dependent norm.
        # Preserve the spatial world field on all 64 visual positions.
        visual = torch.where(self.direct, x[:, :64], 0.0)
        size = torch.where(self.direct, scale[:, :64], self.rms)
        tokens = torch.cat([visual, x[:, 64:]], 1)
        sizes = torch.cat([size, scale[:, 64:]], 1)
        return self.base(tokens, sizes, field, depth)


def init_actor(fresh, bundle):
    import paired_train as tr
    import study20 as st
    from models import q, create, SimulatorActor, front
    import transformers
    tr.torch = torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    q.check()
    st.seed_current(1000)
    world = q.World()
    models = create(world)
    net = models["Hybrid"].eval()
    actor = SimulatorActor(world, front.Front())
    actor.net = net
    initial = tr.digest(tr.saved_state(net))
    for seed in (1000, 2000):
        spec = q.read(fresh / f"study2/Hybrid-{seed}/spec.json")
        assert spec["initial"] == initial and spec["frozen_world"] and spec["frozen_vision"]
        assert spec["transformers"] == transformers.__version__ and spec["torch"] == str(torch.__version__)
        assert all(spec[k] == v for k, v in world.spec.items())
        assert (spec["eval_batch"], spec["flow"], spec["plan"], spec["interval"]) == (10,10,50,8)
        assert spec["code"] == q.tower.sha(fresh / "study_v2/pinned.json")
    assert not any(t.requires_grad for t in actor.world.m.parameters())
    assert not any(t.requires_grad for t in actor.front.parameters())
    return actor


@torch.no_grad()
def load_weights(actor, fresh, bundle, seed):
    import paired_train as tr
    from models import q
    import study20 as st
    spec = q.read(fresh / f"study2/Hybrid-{seed}/spec.json")
    ck = torch.load(bundle / f"sft-{seed}.pt", weights_only=True, map_location="cpu", mmap=True)
    st.check_state(ck, spec, tr.digest)
    assert ck["step"] == 40000 and spec["seed"] == seed
    for k, v in actor.net.parameters_for_sft().items():
        assert v.dtype == ck["model"][k].dtype
        v.copy_(ck["model"][k])
    assert tr.digest(tr.saved_state(actor.net)) == ck["sha"]
    return ck["sha"]


@torch.no_grad()
def train_rms(fresh):
    # Fixed positive scale for the normalized world residual. No evaluation frame contributes.
    from models import q
    folder = fresh.parent / "demo"
    assert q.tower.sha(folder / "00000.pt") == q.read(folder / "ready.json")["hashes"][0]
    v = torch.load(folder / "00000.pt", map_location="cpu", weights_only=True)["grid"]
    assert v.shape == (256, 64, 960)
    return float((v.float() * (960 ** .5)).square().mean(-1).sqrt().mean())


class Runner:
    def __init__(self, actor, rms, rgb, pos, eps):
        self.actor = actor
        self.rms = rms
        self.front = fast_front(actor.front, rgb)
        v = self.front(rgb)
        w = actor.query(actor.world.encode(v)[1], None)
        p = (pos - actor.pm) / actor.ps
        original = actor.net.plan(v, w, p, eps)
        rd = actor.net.flow.vlm_with_expert.readout
        self.route = Routing(rd, rms)
        rd.layer = self.route.layer
        self.empty_v, self.empty_w = torch.zeros_like(v), torch.zeros_like(w)
        self.compiled = capture(actor.net.plan, v, w, p, eps)
        self.probe(v, w, p, eps, original)

    def select(self, arm):
        assert arm in ARMS
        self.world = arm in ("full", "no_direct")
        self.visual = arm in ("full", "no_world")
        self.route.direct.fill_(self.visual)

    def plan(self, v, w, p, eps):
        # TiedReadout.forward is linear with no bias followed by RMS norm.
        # Zeroing all taps also removes the pooled contribution to text and state.
        return self.compiled(v, w if self.world else self.empty_w, p, eps)

    def probe(self, v, w, p, eps, original=None):
        rd = self.actor.net.flow.vlm_with_expert.readout
        if original is None:
            rd.layer = self.route.base
            try:
                original = self.actor.net.plan(v, w, p, eps)
            finally:
                rd.layer = self.route.layer
        assert not torch.count_nonzero(rd(self.empty_w))
        tested = {}
        for arm in ARMS:
            self.select(arm)
            a = self.plan(v, w, p, eps)
            b = self.actor.net.plan(v, w if self.world else self.empty_w, p, eps)
            assert torch.isfinite(a).all() and torch.equal(a,b)
            if arm == "full":
                assert torch.equal(a, original)
            other_v = self.plan(v.roll(1, 0), w, p, eps)
            other_w = self.plan(v, w.roll(1, 0), p, eps)
            assert torch.equal(a, other_v) == (not self.visual), arm
            assert torch.equal(a, other_w) == (not self.world), arm
            tested[arm] = [float((r-a)[:,:8].abs().max()) for r in (other_v,other_w)]
        print("PROBE direct/world perturbations, max normalized change", tested, flush=True)
        return tested
