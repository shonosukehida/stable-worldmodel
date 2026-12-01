"""Episode-local targets for single-robot GPC inference."""
import math
from numbers import Real

import torch

from stable_worldmodel.reward import LatentGoalReward, latent_goal_modality_costs


def validate_threshold(value, *, required):
    if value is None and not required:
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("sequential_goals.wrist_threshold must be a finite nonnegative number")


class SequentialGoals:
    def __init__(self, model, config):
        self.threshold = config.get("wrist_threshold")
        validate_threshold(self.threshold, required=False)
        self.targets = {}
        self.rewards = {}
        for stage in ("intermediate", "final"):
            self.rewards[stage] = LatentGoalReward(model, **config["weights"][stage])
        if self.rewards["intermediate"].image_dim is None:
            raise ValueError("sequential_goals requires overhead, wrist and proprio latent blocks")

    @torch.no_grad()
    def reset(self, policy, goals):
        self.targets = {stage: policy.encode_goal(goals[stage])[:, -1:].detach()
                        for stage in self.rewards}
        for target in self.targets.values():
            if target.shape != (1, 1, self.rewards["final"].latent_dim) or not target.isfinite().all():
                raise ValueError("Expected one finite multiview goal latent per stage")
        self.stage = "intermediate"
        self.switch_step = self.switch_distance = None
        self.measurements = []
        self.evaluations = []

    @torch.no_grad()
    def observe(self, policy, info):
        if not self.targets:
            raise RuntimeError("Reset sequential goals with both goal observations before inference")
        step = int(info["step_idx"].item())
        if self.measurements and step == self.measurements[-1][0]:
            return
        current = policy.encode_goal(dict(goal=info["pixels"][:, -1:],
                                          goal_wrist_pixels=info["wrist_pixels"][:, -1:],
                                          goal_proprio=info["proprio"][:, -1:]))
        reward = self.rewards["intermediate"]
        wrist = slice(reward.overhead_dim, reward.image_dim)
        distance = torch.linalg.vector_norm(current[..., wrist] - self.targets["intermediate"][..., wrist]).item()
        if not math.isfinite(distance):
            raise ValueError("Non-finite measured wrist distance")
        if self.stage == "intermediate" and self.threshold is not None and distance <= self.threshold:
            self.stage = "final"
            self.switch_step, self.switch_distance = step, distance
        self.measurements.append((step, self.stage, distance))

    def score(self, output, info):
        return self.rewards[self.stage](output, info)

    def record_costs(self, output, rewards):
        reward = self.rewards[self.stage]
        costs = latent_goal_modality_costs(output, reward.overhead_dim, reward.image_dim)
        per_candidate = torch.stack((*costs, -rewards))[:, 0].detach().cpu().numpy()
        self.evaluations.append((self.measurements[-1][0], *per_candidate))
