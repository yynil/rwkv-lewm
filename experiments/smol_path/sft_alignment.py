"""Opt-in SmolVLA SFT conventions for a frozen backbone and a trained action expert.

The original experiments remain reproducible. Use these helpers only with a
fresh optimizer and a new run identifier. Each DDP replica follows LeRobot's
default per-minibatch mean reduction before gradient averaging.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def masked_velocity_loss(prediction, target, valid, action_dim):
    """Exclude padded timesteps and unused motor dimensions from both sums."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("Expected matching batch, time and motor dimensions")
    if valid.shape != prediction.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected a boolean validity mask for every timestep")
    if not 1 <= action_dim <= prediction.shape[-1]:
        raise ValueError("Invalid number of motors")
    error = F.mse_loss(target[..., :action_dim], prediction[..., :action_dim], reduction="none")
    count = (valid.sum() * action_dim).clamp_min(1)
    return (error * valid.unsqueeze(-1)).sum() / count


def learning_rate(config, step, total_steps):
    """LR at a zero-based optimizer update, including proportional short-run warmup."""
    if step < 0 or total_steps <= 0 or config.scheduler_decay_steps <= 0:
        raise ValueError("Invalid optimizer schedule")
    horizon = min(total_steps, config.scheduler_decay_steps)
    warmup = int(config.scheduler_warmup_steps * (horizon / config.scheduler_decay_steps))
    peak = config.optimizer_lr
    if step < warmup:
        return peak * ((step + 1) / (warmup + 1))
    progress = min(step, horizon) / horizon
    floor = config.scheduler_decay_lr / peak
    return peak * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class HybridSFT(nn.Module):
    """LeRobot flow target and reduction, retaining the experimental Hybrid prefix."""

    def __init__(self, actor, flow=None):
        super().__init__()
        self.actor = actor
        if flow is None:
            from lerobot.policies.common import flow_matching as flow
        self.flow = flow

    def forward(self, v, world, state, actions, valid, noise=None, time=None):
        ctx = self.actor.prefix(v, world, state)
        cfg = self.actor.config
        if actions.shape[1] != cfg.chunk_size or actions.shape[-1] > cfg.max_action_dim:
            raise ValueError("Unexpected action shape")
        padded = F.pad(actions, (0, cfg.max_action_dim - actions.shape[-1]))
        if noise is None:
            noise = self.actor.sample_noise(padded.shape, padded.device)
        if time is None:
            time = self.actor.sample_time(len(padded), padded.device)
        noisy, target, _ = self.flow.make_flow_matching_inputs(
            padded, noise, time, convention=self.flow.FlowConvention.NOISE_AT_ONE
        )
        velocity = self.actor.velocity(ctx, noisy, time)
        return masked_velocity_loss(velocity, target, valid, actions.shape[-1])


def match_initial_precision(actor, checkpoint):
    """Restore native parameter dtypes before constructing the optimizer or DDP.

    Refuse to replace learned weights. Frozen feature buffers remain unchanged.
    """
    from safetensors import safe_open

    current = actor.state_dict()
    params = dict(actor.named_parameters())
    if len(params) != 155 or set(current) != set(params):
        raise ValueError("Expected the base expert and projection tensors only")
    originals = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as store:
        for name, value in current.items():
            native = store.get_tensor("model." + name)
            if not torch.equal(value.cpu(), native):
                raise ValueError(f"Refusing to overwrite a changed tensor: {name}")
            originals[name] = native.to(device=value.device, copy=True)
    actor.load_state_dict(originals, strict=True, assign=True)
    return actor
