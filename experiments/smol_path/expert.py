"""Native 50-step expert with a Hybrid-generated prefix. No decoder from a VLM."""

import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from lerobot.policies.common.flow_matching import (
    FlowConvention,
    euler_integrate,
    make_flow_matching_inputs,
)
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from lerobot.policies.smolvla.smolvlm_with_expert import (
    SmolVLMWithExpertModel,
    apply_rope,
    get_intermediate_size,
)
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, DynamicCache
from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConfig

WEIGHT = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
VISION = "model.vlm_with_expert.vlm.model."
TEXT = VISION + "text_model."
PROMPT = "Push the T-shaped block onto the T-shaped target.\n"


class NativeExpert(SmolVLMWithExpertModel):
    def __init__(self, vlm_config):
        # Match LeRobot construction without loading a single LM decoder block.
        nn.Module.__init__(self)
        self.config = vlm_config
        text = self.config.text_config
        cfg = copy.deepcopy(text)
        cfg.hidden_size = 720
        cfg.intermediate_size = get_intermediate_size(720)
        cfg.num_hidden_layers = 16
        assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (
            15,
            5,
            64,
        )
        self.lm_expert = AutoModel.from_config(cfg)
        self.lm_expert.embed_tokens = None
        self.num_vlm_layers = self.num_expert_layers = 16
        self.self_attn_every_n_layers = 2
        self.num_attention_heads = 15
        self.num_key_value_heads = 5
        self.attention_mode = "cross_attn"
        self.expert_hidden_size = 720
        self.freeze_vision_encoder = self.train_expert_only = True
        for layer in self.lm_expert.layers[1::2]:
            layer.self_attn.k_proj = nn.Linear(320, 320, bias=False)
            layer.self_attn.v_proj = nn.Linear(320, 320, bias=False)
        self.vlm = nn.Module()
        self.vlm.config = self.config
        self.vlm.model = nn.Module()
        self.vlm.model.vision_model = nn.Identity()
        # Upstream denoise_step reads the prefetched K/V cache exclusively.
        self.vlm.model.text_model = SimpleNamespace(layers=[None] * 16)
        assert sum(p.numel() for p in self.parameters()) == 98245840


class Policy(nn.Module):
    """The policy consumes frozen connector tokens and causal world readouts."""

    sample_time = VLAFlowMatching.sample_time
    sample_noise = VLAFlowMatching.sample_noise
    set_requires_grad = VLAFlowMatching.set_requires_grad
    embed_suffix = VLAFlowMatching.embed_suffix
    denoise_step = VLAFlowMatching.denoise_step

    def __init__(self, assets):
        super().__init__()
        A = Path(assets)
        FILE = A / "model.safetensors"
        with FILE.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT:
                raise ValueError("Expected the pinned SmolVLA base weights")
        self.config = SimpleNamespace(**json.loads((A / "config.json").read_text()))
        vlm_config = SmolVLMConfig.from_dict(
            json.loads((A / "vlm/config.json").read_text())
        )
        c = self.config
        assert (
            c.chunk_size,
            c.num_steps,
            c.self_attn_every_n_layers,
            c.num_vlm_layers,
            c.expert_width_multiplier,
            c.attention_mode,
        ) == (50, 10, 2, 16, 0.75, "cross_attn")
        assert c.max_state_dim == c.max_action_dim == 32 and c.use_cache
        self.vlm_with_expert = NativeExpert(vlm_config)
        self.state_proj = nn.Linear(32, 960)
        self.action_in_proj = nn.Linear(32, 720)
        self.action_out_proj = nn.Linear(720, 32)
        self.action_time_mlp_in = nn.Linear(1440, 720)
        self.action_time_mlp_out = nn.Linear(720, 720)
        ids = Tokenizer.from_file(str(A / "vlm/tokenizer.json")).encode(PROMPT).ids
        with safe_open(FILE, framework="pt") as f:
            keys = [
                k
                for k in f.keys()
                if k.startswith("model.")
                and not k.startswith("model.vlm_with_expert.vlm.")
            ]
            ck = {k[6:]: f.get_tensor(k) for k in keys}
            assert len(ck) == 155 and sum(x.numel() for x in ck.values()) == 99880992
            self.float().load_state_dict(ck, strict=True)
            assert all(
                torch.equal(x, ck[k].float()) for k, x in self.state_dict().items()
            )
            self.n_loaded = len(ck)
            ids = ids[:48]
            self.register_buffer(
                "lang",
                f.get_tensor(TEXT + "embed_tokens.weight")[
                    ids + [0] * (48 - len(ids))
                ].float()
                * math.sqrt(960),
                persistent=False,
            )
            self.register_buffer("valid", torch.arange(48) < len(ids), persistent=False)
            # Reuse the original 16 distinct prefix K/V maps at the expert boundary.
            norm = []
            kv = []
            for j in range(16):
                name = TEXT + f"layers.{j}."
                norm.append(f.get_tensor(name + "input_layernorm.weight").float())
                kv.append(
                    torch.cat(
                        [
                            f.get_tensor(name + "self_attn." + kind + "_proj.weight")
                            for kind in "kv"
                        ]
                    )
                )
            norm = torch.stack(norm)
            self.register_buffer(
                "kv",
                torch.cat([v.float() * n[None] for v, n in zip(kv, norm, strict=True)]),
                persistent=False,
            )
        self.set_requires_grad()

        assert sum(p.numel() for p in self.parameters()) == 99880992

    def prefix(self, v, world, state, mode="normal"):
        # The frozen hybrid contributes H, Z and its last causal transition.
        # Same visual, language and state prefix plus a parameter-free world readout.
        b = len(v)
        assert (
            v.shape == (b, 64, 960)
            and world.shape == (b, 3, 192)
            and state.shape == (b, 2)
        )
        assert mode in ("normal", "reset", "masked")
        h, z, history = world.detach().unbind(1)
        if mode == "reset":
            history = torch.zeros_like(history)
        extra = torch.stack(
            [F.pad(t, (i * 192, 768 - i * 192)) for i, t in enumerate((h, z, history))],
            1,
        )
        prop = self.state_proj(F.pad(state, (0, 30)))[:, None]
        x = torch.cat(
            (
                v.float() * math.sqrt(960),
                self.lang[None].expand(b, -1, -1),
                prop,
                extra,
            ),
            1,
        )
        mask = F.pad(
            F.pad(self.valid, (64, 1), value=True), (0, 3), value=mode != "masked"
        )[None].expand(b, -1)
        positions = mask.long().cumsum(1) - 1
        xn = x * torch.rsqrt(
            x.square().mean(-1, keepdim=True)
            + self.vlm_with_expert.config.text_config.rms_norm_eps
        )
        kv = F.linear(xn, self.kv).view(b, 116, 16, 2, 5, 64)
        k, val = kv.unbind(3)
        k = apply_rope(k.flatten(2, 3), positions).reshape_as(k)
        return mask, k, val

    def velocity(self, ctx, x, t):
        mask, key, val = ctx
        # DynamicCache is mutable, a fresh wrapper prevents suffix accumulation.
        cache = DynamicCache()
        for i in range(16):
            cache.update(key[:, :, i].transpose(1, 2), val[:, :, i].transpose(1, 2), i)
        return self.denoise_step(mask, cache, x, t)

    def losses(self, ctx, actions, valid, noise, t):
        assert actions.shape[1:] == (50, 2)
        a = F.pad(actions, (0, 30))
        x, y, _ = make_flow_matching_inputs(
            a, noise, t, convention=FlowConvention.NOISE_AT_ONE
        )
        v = self.velocity(ctx, x, t)
        return ((v[:, :, :2] - y[:, :, :2]).square() * valid.unsqueeze(-1)).mean()

    def sample(self, ctx, noise):
        return euler_integrate(lambda x, t: self.velocity(ctx, x, t), noise, 10)[
            :, :, :2
        ]
