"""Goal-free Fast-JEPA style action-prefix prediction for the existing Hybrid.

A prefix query sees only the observed anchor, the previous Hybrid readout, and
action embeddings. No actor, goal image, recurrent rollout or future Z input.
"""
import torch
from torch import nn

WIDTH = 192
DIRECT_WEIGHT = 0.25
REPORT = (1, 2, 3, 4, 5, 8, 16, 32, 64)


class PrefixBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH))
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 384),
                                nn.GELU(), nn.Linear(384, WIDTH))
        self.register_buffer("future", torch.ones(64, 64, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 6, 32).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (32 ** -0.5)
        attn = scores.masked_fill(self.future[:t, :t], -torch.inf).softmax(-1)
        x = x + self.out((attn @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class PrefixHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Linear(WIDTH, WIDTH)
        self.memory = nn.Linear(WIDTH, WIDTH, bias=False)
        self.pos = nn.Parameter(torch.randn(1, 64, WIDTH) * .02)
        self.blocks = nn.Sequential(PrefixBlock(), PrefixBlock())
        self.outcome = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 384),
                                     nn.GELU(), nn.Linear(384, WIDTH))

    def forward(self, z, previous, actions, last_only=False):
        b, t, d = actions.shape
        assert 1 <= t <= 64 and d == WIDTH and z.shape == previous.shape == (b, d)
        context = self.anchor(z) + self.memory(previous)
        x = self.blocks(actions + self.pos[:, :t] + context[:, None])
        return self.outcome(x[:, -1:] if last_only else x)


def query(model, z, previous, actions, last_only=False):
    # A 1x1 Conv1d is pointwise. Use the same parameters in a linear map
    # so short queries do not silently pick a different TF32 cuDNN kernel.
    encoder = model.action_encoder
    conv = encoder.patch_embed
    assert conv.kernel_size == (1,) and conv.groups == 1 and actions.ndim == 3
    projected = nn.functional.linear(actions.to(conv.weight.dtype), conv.weight[:, :, 0], conv.bias)
    return model.prefix(z, previous, encoder.embed(projected), last_only)


def loss(model, z, u, y, start, stats, check=False):
    # Batch first. y[j] has already consumed u[j], so anchor j uses only y[j-1].
    assert z.shape[1] == u.shape[1] + 1 == y.shape[1] + 1
    assert 0 <= start <= u.shape[1] - 64
    values = []
    for j, length in ((start, 64), (start + 32, 32)):
        current = z[:, j]
        previous = y[:, j - 1] if j else torch.zeros_like(current)
        pred = query(model, current, previous, u[:, j:j + length])
        target = z[:, j + 1:j + length + 1]
        errors = (pred - target).square().mean((0, 2))
        if j == start:
            stats.update({f'direct{k}': errors[k-1].detach() for k in REPORT})
            if check:
                grad = torch.autograd.grad(errors[-1], target, retain_graph=True)[0]
                torch.testing.assert_close(grad[:, -1], 2 * (target[:, -1] - pred[:, -1])
                                           / current.numel(), rtol=1e-5, atol=1e-10)
                assert grad[:, -1].norm(dim=-1).min() > 0
        else:
            stats['direct_history32'] = errors[-1].detach()
        values.append(errors)
    direct = torch.cat(values).mean()
    stats['direct'] = direct.detach()
    stats['direct_loss'] = DIRECT_WEIGHT * direct.detach()
    return DIRECT_WEIGHT * direct


def attach(model):
    # Keep the upstream model factory's RNG and shared initialization intact.
    del model.intent_actor, model.context
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1003)
        head = PrefixHead()
    model.prefix = head.to(next(model.parameters()).device)
    assert not any(k.startswith(('context.', 'intent_actor.')) for k in model.state_dict())
    return model
