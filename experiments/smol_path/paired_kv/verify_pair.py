"""A native-prefix replay isolates joint attention, denoising and gradients."""

from contextlib import contextmanager
import torch
from torch import nn
from layer_kv import LayerReadout


class Replay(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.inputs = inputs

    def forward(self, observed):
        return self.inputs

    def layer(self, raw, scale, field, j):
        # Keep the trainable state graph of the original prefix for replay.
        return field[j]


@contextmanager
def duplicate_inputs(original, hybrid):
    taps = []

    def capture(module, args):
        taps.append(args[0])

    handles = [
        m.input_layernorm.register_forward_pre_hook(capture)
        for m in original.flow.vlm_with_expert.get_vlm_model().text_model.layers
    ]
    backbone = hybrid.flow.vlm_with_expert
    readout = backbone.readout
    try:
        backbone.readout = Replay(taps)
        yield taps
    finally:
        for h in handles:
            h.remove()
        backbone.readout = readout


def verify(nets, world, v, p, a, valid):
    s, h = nets.values()
    assert len(v) == 8
    s.eval()
    h.eval()
    z = world.encode(v)[1]
    probe = LayerReadout(world)
    taps = probe(z, None)
    noise = s.flow.sample_noise((8, 50, 32), v.device)
    t = s.flow.sample_time(8, v.device)
    stats = {}
    with torch.no_grad():
        with duplicate_inputs(s, h) as seen:
            plan = s.plan(v, None, p, noise.clone())
            assert len(seen) == 16
            other = h.plan(v, taps, p, noise.clone())
            torch.testing.assert_close(plan, other, rtol=0, atol=0)
            stats["same_prefix_action_max"] = float((plan - other).abs().max())
        mask, cache = h.cache(v, taps, p)
        refmask, ref = s.cache(v, None, p)
        assert torch.equal(mask, refmask)
        for group in (cache, ref):
            for layer in group.layers:
                for x in (layer.keys, layer.values):
                    assert x.shape == (len(v), 5, 113, 64) and x.dtype == torch.bfloat16
                    assert torch.isfinite(x).all()
        assert not torch.equal(cache.layers[0].keys, ref.layers[0].keys)
        # A single-depth perturbation must reach its own K and V exclusively.
        changed = taps.clone()
        changed[:, :, 0] += 1
        _, all_changed = h.cache(v, changed, p)
        for i in range(16):
            for attr in ("keys", "values"):
                assert not torch.equal(
                    getattr(cache.layers[i], attr), getattr(all_changed.layers[i], attr)
                )
        changed = taps.clone()
        changed[:, 7, 1] += 1
        _, single = h.cache(v, changed, p)
        for i in range(16):
            for attr in ("keys", "values"):
                assert torch.equal(
                    getattr(cache.layers[i], attr), getattr(single.layers[i], attr)
                ) == (i != 7)
        stats["separate_kv_layers"] = 16
        _, state = world.step(z, None, z.new_ones(8, 5, 2))
        frozen = [[x.clone() for x in layer] for layer in state]
        continuous = probe(z, state)
        assert all(
            torch.equal(x, y)
            for old, now in zip(frozen, state, strict=True)
            for x, y in zip(old, now, strict=True)
        )
        assert torch.equal(taps, probe(z, None))
        late = h.plan(v, continuous, p, noise)
        early = h.plan(v, taps, p, noise)
        stats["history_effect_mae"] = float((late - early).abs().mean())
        assert stats["history_effect_mae"] > 0 and torch.isfinite(early).all()
    denom = (2 * valid.sum()).clamp_min(1)
    with duplicate_inputs(s, h) as seen:
        x = s(v, None, p, a, valid, noise, t) / denom
        assert len(seen) == 16
        y = h(v, taps, p, a, valid, noise, t) / denom
        torch.testing.assert_close(x, y, atol=0, rtol=0)

        def params(net):
            return [
                v for k, v in net.parameters_for_sft().items() if not k.startswith("state_proj.")
            ]

        g1 = torch.autograd.grad(x, params(s), retain_graph=True)
        g2 = torch.autograd.grad(y, params(h))
        assert all(
            torch.isfinite(u).all() and torch.equal(u, v) for u, v in zip(g1, g2, strict=True)
        )
        stats.update(joint_replay_loss=float(y.detach()), matched_expert_grads=len(g2))
    assert len(g2) == 153
    return stats
