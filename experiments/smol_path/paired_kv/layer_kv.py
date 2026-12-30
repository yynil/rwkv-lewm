"""Frozen Hybrid backbone with the native SmolVLA prefix and expert interfaces."""

import torch
from torch import nn
from torch.nn import functional as F


class LayerReadout:
    """Read both residual streams in each time block without committing a query."""

    def __init__(self, world):
        self.world = world
        self.dynamics = world.m.dynamics
        assert self.dynamics.layout == "RRRLRRRL"
        assert not world.m.training and not any(p.requires_grad for p in world.m.parameters())

    @torch.no_grad()
    def __call__(self, z, state):
        # Evaluate the present observation under zero relative displacement.
        # The state returned by this probe is discarded. Only executed commands
        # may advance the episode. norm2 sees the post-mixer residual in both
        # the RWKV and local attention blocks. The next norm1 sees the FFN output.
        taps = []

        def capture(module, args):
            taps.append(args[0][:, 0].clone())

        handles = []
        try:
            for j, block in enumerate(self.dynamics.layers):
                if j:
                    handles.append(block.norm1.register_forward_pre_hook(capture))
                handles.append(block.norm2.register_forward_pre_hook(capture))
            handles.append(self.dynamics.norm.register_forward_pre_hook(capture))
            self.world.step(z, state, z.new_zeros(len(z), 5, 2))
        finally:
            for handle in handles:
                handle.remove()
        assert len(taps) == 16
        return torch.stack(taps, 1).float()


class TiedReadout(nn.Module):
    """Lift 192-wide residuals using the frozen spatial encoder in reverse order.

    No learned bridge or teacher fit. Each regional residual is shared across
    its four original patches. The nonvisual slots receive the spatial average.
    The backbone never receives language, target actions or a future observation.
    """

    def __init__(self, encoder):
        super().__init__()
        self.register_buffer("unpool", encoder.pool[1].weight.detach().T.contiguous())
        self.register_buffer("lift", encoder.token[1].weight.detach().T.contiguous())
        assert self.unpool.shape == (16 * 192, 192) and self.lift.shape == (960, 192)
        idx = torch.arange(16, device=self.lift.device).reshape(4, 4)
        self.register_buffer("index", idx.repeat_interleave(2, 0).repeat_interleave(2, 1).flatten())

    @torch.no_grad()
    def forward(self, states):
        assert states.shape[1:] == (16, 192)
        region = F.linear(states, self.unpool).view(len(states), 16, 16, 192)
        field = F.linear(region, self.lift)
        field = torch.cat((field, field.mean(2, keepdim=True)), 2)
        return F.rms_norm(field, (960,), eps=1e-6).bfloat16()

    def layer(self, x, scale, field, depth):
        local = field[:, depth, :16].index_select(1, self.index)
        pooled = field[:, depth, 16:].expand(-1, 49, -1)
        return x + scale * torch.cat((local, pooled), 1)


class HybridPrefix:
    """Mixin for LeRobot's SmolVLMWithExpertModel.

    The text residual path is replaced. Joint self/cross attention, rotary
    positions, prefix cache filling, action MLPs and denoising stay native.
    """

    def replace_backbone(self, encoder):
        self.readout = TiedReadout(encoder)
        text = self.get_vlm_model().text_model
        for layer in text.layers:
            # Only the frozen input normalization and Q/K/V projections are
            # needed by LeRobot's joint training and prefill operations.
            del layer.mlp, layer.self_attn.o_proj, layer.post_attention_layernorm
        self.observed = None

    def forward(
        self,
        attention_mask,
        position_ids,
        past_key_values,
        inputs_embeds,
        use_cache=False,
        **kwargs,
    ):
        if inputs_embeds[0] is None:
            return super().forward(
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        from transformers import DynamicCache

        assert past_key_values is None and not kwargs and self.observed is not None
        raw, suffix = inputs_embeds
        n = raw.size(1)
        assert n == 113 and (suffix is None) == bool(use_cache)
        field = self.readout(self.observed)
        self.observed = None
        scale = raw.detach().square().mean(-1, keepdim=True).sqrt()
        layers = self.get_model_layers([self.get_vlm_model().text_model, self.lm_expert])
        cache = DynamicCache() if use_cache else None
        for j in range(16):
            x = self.readout.layer(raw, scale, field, j)
            joint = use_cache or j % self.self_attn_every_n_layers == 0
            op = self.forward_attn_layer if joint else self.forward_cross_attn_layer
            outputs, cache = op(
                layers,
                [x, suffix],
                j,
                position_ids,
                attention_mask,
                len(raw),
                64,
                use_cache=use_cache,
                past_key_values=cache,
            )
            if suffix is not None:
                part = outputs[0][:, n:] if joint else outputs[1]
                block = layers[1][j]
                out = block.self_attn.o_proj(part.to(block.self_attn.o_proj.weight.dtype))
                out += suffix
                residual = out.clone()
                out = block.mlp(block.post_attention_layernorm(out))
                out += residual
                suffix = out
        if suffix is not None:
            suffix = self.lm_expert.norm(suffix)
        return [None, suffix], cache
