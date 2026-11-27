"""Measured observation windows for GPC latent smoothness (one episode per window)."""
from collections import deque

import numpy as np
import torch


OBSERVATION_KEYS = ("pixels", "wrist_pixels", "proprio")


class MeasuredHistory:
    """Retain consecutive raw WM inputs (B,1,...) with shared control step IDs."""

    def __init__(self, horizon):
        self.frames = deque(maxlen=horizon)
        self.horizon = horizon

    def append(self, step, observation):
        if self.frames and step != self.frames[-1][0] + 1:
            self.frames.clear()
        # Robot camera reads return fresh arrays. Retain references only until eviction.
        frame = {key: observation[key][:, -1:] for key in OBSERVATION_KEYS}
        self.frames.append((int(step), frame))

    @property
    def steps(self):
        steps = [step for step, _ in self.frames]
        return [steps[0]] * (self.horizon - len(steps)) + steps

    @property
    def padded(self):
        return len(self.frames) < self.horizon

    def diagnostics(self, costs, best, selected):
        return dict(observation_steps=self.steps, history_padded=self.padded,
                    smoothness_cost=costs.tolist(), best_idx=int(best), selected_candidate_index=int(selected))

    @classmethod
    def from_episode(cls, horizon, data, proprio, steps, row):
        history = cls(horizon)
        for i in range(max(0, row - horizon + 1), row + 1):
            history.append(steps[i], dict(pixels=data['pixels'][None, i:i+1],
                                          wrist_pixels=data['wrist_pixels'][None, i:i+1],
                                          proprio=proprio[None, i:i+1]))
        return history

    @torch.no_grad()
    def encode(self, policy, observation, current):
        """Reuse the WM's measured z_t. Encode only distinct earlier measurements once."""
        frames = [frame for _, frame in self.frames]
        if not frames or any(not np.array_equal(frames[-1][k], observation[k][:, -1:])
                             for k in OBSERVATION_KEYS):
            raise ValueError("Measured history must end at the current WM observation")
        measured = current
        if len(frames) > 1:
            prior = {k: np.concatenate([frame[k] for frame in frames[:-1]], axis=1)
                     for k in OBSERVATION_KEYS}
            prior = policy._prepare_info(prior)
            encoded = policy.world_model.encode({k: v.to(current.device) for k, v in prior.items()})['emb']
            if encoded.shape != (current.shape[0], len(frames) - 1, current.shape[-1]):
                raise ValueError("Expected prior observation latents (B,history_length-1,D)")
            measured = torch.cat((encoded, current), dim=1)
        missing = self.horizon - len(frames)
        if missing:
            measured = torch.cat((measured[:, :1].expand(-1, missing, -1), measured), dim=1)
        return measured


def differentiable_smoothness_rollout(policy, observation, wm_info, actions):
    """LeWM retains its L encoded input states and appends T-L+1 predictions."""
    history = observation.get('smoothness_history')
    h = policy.smoothness_horizon
    if not isinstance(history, MeasuredHistory) or history.horizon != h:
        raise ValueError("latent_smoothness requires a matching measured smoothness_history")
    b, k, t = actions.shape[:3]
    initial = wm_info['pixels'].shape[2]
    if initial < 1 or t - initial + 1 < h:
        raise ValueError(f"smoothness_horizon={h} exceeds available WM future steps {t-initial+1}")
    output = policy.world_model.rollout(wm_info, actions)
    pred, measured = output['predicted_emb'], output.get('emb')
    if (not torch.is_tensor(pred) or pred.ndim != 4 or pred.shape[:2] != (b, k)
            or pred.shape[2] < initial + h or not torch.is_tensor(measured)
            or measured.shape != (b, k, initial, pred.shape[-1])):
        raise ValueError("Expected WM measured prefix (B,K,L,D) and at least H future predictions")
    current = measured[:, 0, -1:]
    if not torch.equal(pred[:, :, initial-1], current.expand(-1, k, -1)):
        raise ValueError("WM predicted prefix must end at the measured current latent for all candidates")
    output['measured_history_emb'] = history.encode(policy, observation, current)
    output['future_emb'] = pred[:, :, initial:initial+h]
    return output


smoothness_rollout = torch.no_grad()(differentiable_smoothness_rollout)
