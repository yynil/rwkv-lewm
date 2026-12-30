"""Compare the expert with LeRobot from the connector output onward, offline."""

import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.smolvla import modeling_smolvla as smol
from lerobot.policies.smolvla import smolvlm_with_expert as vlm
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from expert import PROMPT, Policy
from sft_alignment import HybridSFT, learning_rate, masked_velocity_loss, match_initial_precision


def check_schedule(cfg, steps=1250):
    config = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=cfg.scheduler_warmup_steps,
        num_decay_steps=cfg.scheduler_decay_steps,
        peak_lr=cfg.optimizer_lr,
        decay_lr=cfg.scheduler_decay_lr,
    )
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(()))], lr=cfg.optimizer_lr)
    schedule = config.build(opt, steps)
    worst = 0.0
    for step in range(steps):
        error = abs(opt.param_groups[0]["lr"] - learning_rate(cfg, step, steps))
        worst = max(worst, error)
        opt.step()
        schedule.step()
    assert worst < 1e-16
    return worst


def reference(actor, weights):
    """Load the original text stack and expert without fetching a second vision tower."""
    cfg = copy.deepcopy(actor.config)
    cfg.compile_model = False
    cfg.rtc_config = None
    cfg.action_feature = SimpleNamespace(shape=(2,))
    assert not cfg.add_image_special_tokens
    base = nn.Module()
    base.config = copy.deepcopy(actor.vlm_with_expert.config)
    text = copy.deepcopy(base.config.text_config)
    text.num_hidden_layers = cfg.num_vlm_layers
    base.model = nn.Module()
    base.model.text_model = AutoModel.from_config(text).bfloat16()
    base.model.vision_model = nn.Identity()
    tokens = SimpleNamespace(fake_image_token_id=0, global_image_token_id=0)
    processor = SimpleNamespace(tokenizer=tokens)
    with (
        patch.object(vlm.AutoModelForImageTextToText, "from_pretrained", return_value=base),
        patch.object(vlm.AutoProcessor, "from_pretrained", return_value=processor),
    ):
        model = smol.VLAFlowMatching(cfg)
    model.vlm_with_expert.embed_image = lambda tokens: tokens
    with safe_open(weights, framework="pt") as store:
        state = {k: store.get_tensor("model." + k) for k in model.state_dict()}
        model.load_state_dict(state, strict=True)
    return model.eval()


def synthetic():
    return dict(
        visual=torch.randn(2, 64, 960, dtype=torch.bfloat16),
        world=torch.randn(2, 3, 192),
        state=torch.randn(2, 2),
        action=torch.randn(2, 50, 2),
        valid=torch.arange(50)[None, :] < torch.tensor([[50], [8]]),
        noise=torch.randn(2, 50, 32),
        time=torch.tensor([0.22, 0.75]),
    )


def check(assets, batch, device):
    weights = assets / "model.safetensors"
    actor = match_initial_precision(Policy(assets), weights)
    schedule_delta = check_schedule(actor.config)
    ref = reference(actor, weights)
    init = {k: p for k, p in ref.named_parameters() if p.requires_grad}
    assert len(init) == 155 and set(init) == set(dict(actor.named_parameters()))
    for name, param in actor.named_parameters():
        torch.testing.assert_close(param, init[name], atol=0, rtol=0)

    actor.to(device).eval()
    ref.to(device)
    v, w, p, a, valid, noise, t = (
        batch[k].to(device)
        for k in ("visual", "world", "state", "action", "valid", "noise", "time")
    )
    b = len(v)
    tokens = Tokenizer.from_file(str(assets / "vlm/tokenizer.json")).encode(PROMPT).ids[:48]
    ids = torch.tensor(tokens + [0] * (48 - len(tokens)), device=device)[None].expand(b, -1)
    mask = (torch.arange(48, device=device) < len(tokens))[None].expand(b, -1)
    args = ([v], [torch.ones(b, dtype=torch.bool, device=device)], ids, mask, F.pad(p, (0, 30)))
    with torch.no_grad():
        x, pad, att = ref.embed_prefix(*args)
        _, cache = ref.vlm_with_expert.forward(
            attention_mask=smol.make_att_2d_masks(pad, att),
            position_ids=pad.long().cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[x, None],
            use_cache=True,
        )
        ctx = (pad,) + tuple(
            torch.stack([getattr(layer, attr).transpose(1, 2) for layer in cache.layers], 2)
            for attr in ("keys", "values")
        )
        velocity = ref.denoise_step(pad, cache, noise.clone(), t)
        predicted = actor.velocity(ctx, noise.clone(), t)
        torch.testing.assert_close(velocity, predicted, atol=0, rtol=0)
        plan = ref.sample_actions(*args, noise=noise.clone())[:, :, :2]
        matched = actor.sample(ctx, noise.clone())
        torch.testing.assert_close(plan, matched, atol=0, rtol=0)
        hybrid = actor.sample(actor.prefix(v, w, p), noise.clone())
        joint = ref.forward(*args, F.pad(a, (0, 30)), noise=noise, time=t)
        xt, target, _ = smol.make_flow_matching_inputs(
            F.pad(a, (0, 30)), noise, t, convention=smol.FlowConvention.NOISE_AT_ONE
        )
        cached = masked_velocity_loss(actor.velocity(ctx, xt, t), target, valid, 2)
        joint_loss = (joint[:, :, :2] * valid.unsqueeze(-1)).sum() / (2 * valid.sum()).clamp_min(1)

    # Isolate the reduction from the different backbones. Keep the gradient graph
    # of the Hybrid prediction and supply its unreduced error to LeRobot.
    raw = F.mse_loss(target, actor.velocity(actor.prefix(v, w, p), xt, t), reduction="none")
    handle = SimpleNamespace(
        config=ref.config,
        prepare_images=lambda batch: (None, None),
        prepare_state=lambda batch: None,
        prepare_action=lambda batch: None,
        model=SimpleNamespace(forward=lambda *args: raw),
    )
    inputs = {
        smol.OBS_LANGUAGE_TOKENS: ids,
        smol.OBS_LANGUAGE_ATTENTION_MASK: mask,
        "pad.time.action": ~valid,
    }
    upstream = smol.SmolVLAPolicy.forward(handle, inputs, noise, t)[0]
    aligned = HybridSFT(actor)(v, w, p, a, valid, noise, t)
    torch.testing.assert_close(upstream, aligned, atol=0, rtol=0)
    upstream.backward()
    grads = [param.grad.detach() for param in actor.parameters()]
    actor.zero_grad(set_to_none=True)
    aligned.backward()
    for param, grad in zip(actor.parameters(), grads, strict=True):
        assert torch.isfinite(param.grad).all()
        torch.testing.assert_close(param.grad, grad, atol=0, rtol=0)
    return dict(
        examples=b,
        valid_steps=int(valid.sum()),
        matched_tensors=len(init),
        max_lr_delta=schedule_delta,
        same_context_plan_max_abs=float((plan - matched).abs().max()),
        hybrid_vs_original_plan_mae=float((hybrid - plan).abs().mean()),
        joint_reference_loss=float(joint_loss),
        cached_reference_loss=float(cached),
        hybrid_valid_mean=float(aligned.detach()),
        reduction_gradient_matches=len(grads),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument(
        "--batch", type=Path, help="Optional local tensor dictionary as in synthetic()"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(1252)
    if args.device.startswith("cuda"):
        torch.set_float32_matmul_precision("high")
    sample = (
        torch.load(args.batch, map_location="cpu", weights_only=True) if args.batch else synthetic()
    )
    print(
        json.dumps(
            {"synthetic": args.batch is None, **check(args.assets, sample, args.device)}, indent=2
        )
    )
