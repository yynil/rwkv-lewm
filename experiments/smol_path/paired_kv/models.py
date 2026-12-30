"""Models for the paired experiment using a local SmolVLA asset directory."""

import sys
import copy
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from lerobot.policies.smolvla import modeling_smolvla as smol
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

sys.path.append(str(Path(__file__).resolve().parents[1]))
from check_smol_head import reference
from expert import Policy, PROMPT
from layer_kv import LayerReadout, HybridPrefix


class HybridVLM(HybridPrefix, SmolVLMWithExpertModel):
    pass


class ActorModel(nn.Module):
    def __init__(self, assets):
        super().__init__()
        assets = Path(assets)
        base = Policy(assets)
        self.flow = reference(base, assets / "model.safetensors")
        self.config = self.flow.config
        assert self.config.n_action_steps == 50 and self.config.train_expert_only
        tokens = Tokenizer.from_file(str(assets / "vlm/tokenizer.json")).encode(PROMPT).ids
        assert len(tokens) <= 48
        self.register_buffer("ids", torch.tensor(tokens + [0] * (48 - len(tokens))))
        self.register_buffer("valid", torch.arange(48) < len(tokens))
        self.hybrid = False

    def parameters_for_sft(self):
        return {k: v for k, v in self.flow.named_parameters() if v.requires_grad}

    def inputs(self, v, w, p):
        n = len(v)
        if self.hybrid:
            assert w.shape == (n, 16, 192) and not w.requires_grad
            self.flow.vlm_with_expert.observed = w
        else:
            assert w is None
        return (
            [v],
            [torch.ones(n, dtype=torch.bool, device=v.device)],
            self.ids.expand(n, -1),
            self.valid.expand(n, -1),
            F.pad(p, (0, 30)),
        )

    def forward(self, v, w, p, a, valid, noise, t):
        raw = self.flow.forward(*self.inputs(v, w, p), F.pad(a, (0, 30)), noise=noise, time=t)
        return (raw[:, :, :2] * valid.unsqueeze(-1)).sum()

    def plan(self, v, w, p, noise):
        return self.flow.sample_actions(*self.inputs(v, w, p), noise=noise)[:, :, :2]

    @torch.no_grad()
    def cache(self, v, w, p):
        e, pad, att = self.flow.embed_prefix(*self.inputs(v, w, p))
        _, cache = self.flow.vlm_with_expert.forward(
            attention_mask=smol.make_att_2d_masks(pad, att),
            position_ids=pad.long().cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[e, None],
            use_cache=True,
        )
        assert len(cache.layers) == 16 and pad.shape == (len(v), 113)
        return pad, cache


def create(encoder, assets, device="cuda"):
    a = ActorModel(assets)
    b = copy.deepcopy(a)
    b.hybrid = True
    b.flow.vlm_with_expert.__class__ = HybridVLM
    b.flow.vlm_with_expert.replace_backbone(encoder)
    pa, pb = [x.parameters_for_sft() for x in (a, b)]
    assert set(pa) == set(pb) and len(pa) == 155 and sum(t.numel() for t in pa.values()) == 99880992
    assert Counter(t.dtype for t in pa.values()) == {torch.bfloat16: 129, torch.float32: 26}
    assert all(
        t.dtype == pb[k].dtype and torch.equal(t, pb[k]) and t.data_ptr() != pb[k].data_ptr()
        for k, t in pa.items()
    )
    assert all(
        t.requires_grad == dict(b.flow.named_parameters())[k].requires_grad for k, t in pa.items()
    )
    return {"SmolVLA": a.to(device), "Hybrid": b.to(device)}


class SimulatorActor:
    def __init__(self, world, frontend, stats):
        self.world = world
        self.front = frontend
        self.query = LayerReadout(world)
        self.pm, self.ps, self.am, self.ad = stats
        self.mask_world = False

    def reset(self, n, intervene, seed):
        assert not intervene
        self.state = None
        self.gen = torch.Generator(device="cuda").manual_seed(seed)

    @torch.no_grad()
    def act(self, rgb, pos, t):
        v = self.front(torch.from_numpy(rgb))
        if self.net.hybrid:
            _, self.z = self.world.encode(v)
        if t == 0:
            p = (torch.as_tensor(pos, dtype=torch.float32, device="cuda") - self.pm) / self.ps
            noise = torch.randn((len(pos), 50, 32), device="cuda", generator=self.gen)
            w = self.query(self.z, self.state) if self.net.hybrid else None
            self.plan = (self.net.plan(v, w, p, noise) * self.ad + self.am).cpu().numpy()
        return self.plan[:, t : t + 5]

    @torch.no_grad()
    def advance(self, delta, alive):
        if self.net.hybrid:
            u = torch.as_tensor(
                np.where(alive[:, None, None], delta, 0.0), dtype=torch.float32, device="cuda"
            )
            _, self.state = self.world.step(self.z, self.state, u)
