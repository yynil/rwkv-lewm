"""LeRobot interface for the frozen RGB contact controller. No trainable state."""

from dataclasses import dataclass

import numpy as np
import torch
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.policies import PreTrainedPolicy
from lerobot.processor import (
    PolicyProcessorPipeline,
    observation_to_transition,
    policy_action_to_transition,
    transition_to_observation,
    transition_to_policy_action,
)
from lerobot.utils.constants import ACTION, OBS_IMAGE

from expert import Rules
from table_frame import TableRegistered


@PreTrainedConfig.register_subclass("pusht_rgb_rules")
@dataclass
class RuleConfig(PreTrainedConfig):
    device: str = "cpu"
    push_to_hub: bool = False
    align_rails: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not self.input_features:
            self.input_features = {OBS_IMAGE: PolicyFeature(FeatureType.VISUAL, (3, 96, 96))}
        if not self.output_features:
            self.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (2,))}
        self.validate_features()

    def validate_features(self):
        if self.input_features != {OBS_IMAGE: PolicyFeature(FeatureType.VISUAL, (3, 96, 96))}:
            raise ValueError("Only the standard 96 by 96 PushT RGB camera is supported")
        if self.output_features != {ACTION: PolicyFeature(FeatureType.ACTION, (2,))}:
            raise ValueError("The controller requires absolute XY actions")
        if self.device != "cpu" or self.n_obs_steps != 1:
            raise ValueError("Use CPU and one frame per step")

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return None

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        raise NotImplementedError("The rule policy has no trainable parameters")

    def get_scheduler_preset(self):
        return None


def processors():
    """Discard state, instructions and other channels before entering select_action."""

    def image_only(batch):
        return observation_to_transition({OBS_IMAGE: batch[OBS_IMAGE]})

    pre = PolicyProcessorPipeline(
        steps=[], to_transition=image_only, to_output=transition_to_observation
    )
    post = PolicyProcessorPipeline(
        steps=[], to_transition=policy_action_to_transition, to_output=transition_to_policy_action
    )
    return pre, post


def decode_rgb(image: torch.Tensor) -> np.ndarray:
    """Invert LeRobot's canonical uint8 HWC -> float32 CHW camera conversion."""
    if image.ndim != 4 or tuple(image.shape[1:]) != (3, 96, 96) or not len(image):
        raise ValueError("Expected a nonempty batch of CHW camera images")
    if image.dtype != torch.float32 or image.device.type != "cpu":
        raise ValueError("Expected LeRobot CPU float32 camera frames")
    frames = (image * 255).round().to(torch.uint8)
    if not torch.equal(frames.float() / 255, image):
        raise ValueError("Camera values must be exact 8-bit intensities scaled to [0, 1]")
    return frames.permute(0, 2, 3, 1).contiguous().numpy()


class RulePolicy(PreTrainedPolicy):
    """Parameter-free adapter for eval_policy. One controller per vector slot."""

    config_class = RuleConfig
    name = "pusht_rgb_rules"

    def __init__(self, config=None):
        super().__init__(config or RuleConfig())
        self.reset()

    def reset(self):
        self.controllers = []

    def get_optim_params(self):
        return []

    def forward(self, batch):
        raise NotImplementedError("Inference only. Call select_action for one step.")

    def predict_action_chunk(self, batch, **kwargs):
        return self.select_action(batch, **kwargs).unsqueeze(1)

    def select_action(self, batch, **kwargs):
        if set(batch) != {OBS_IMAGE}:
            raise ValueError("Only observation.image is allowed. Use processors() first.")
        frames = decode_rgb(batch[OBS_IMAGE])
        if not self.controllers:
            factory = TableRegistered if self.config.align_rails else Rules
            self.controllers = [factory() for _ in frames]
        if len(frames) != len(self.controllers):
            raise ValueError("Call reset before changing the number of environments")
        actions = np.stack([p.act(rgb) for p, rgb in zip(self.controllers, frames, strict=True)])
        if (
            actions.dtype != np.float32
            or actions.shape != (len(frames), 2)
            or not np.isfinite(actions).all()
            or not ((actions >= 0) & (actions <= 512)).all()
        ):
            raise ValueError("Invalid PushT command")
        return torch.from_numpy(actions)
