"""Horizon-conditioned regression in the frozen multiview WM latent space."""
from pathlib import Path

import torch
from torch import nn


class SubgoalMLP(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        if any(type(d) is not int or d < 1 for d in (latent_dim, hidden_dim)):
            raise ValueError("latent_dim and hidden_dim must be positive integers")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(2 * latent_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, current, final_goal, horizon):
        if current.shape != final_goal.shape or current.shape[-1] != self.latent_dim:
            raise ValueError("Current and final goal must have matching WM latent dimensions")
        steps = torch.as_tensor(horizon, device=current.device, dtype=current.dtype)
        steps = steps.expand(current.shape[:-1]).unsqueeze(-1)
        return self.net(torch.cat((current, final_goal, steps), dim=-1))

    def checkpoint(self):
        return dict(format_version=1, latent_dim=self.latent_dim, hidden_dim=self.hidden_dim,
                    state_dict=self.state_dict())

    @classmethod
    def load(cls, path, latent_dim, device):
        if not path:
            raise ValueError("goal_mode=subgoal requires gpc.subgoal_checkpoint")
        data = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
        if data.get("format_version") != 1 or (latent_dim is not None and data["latent_dim"] != latent_dim):
            raise ValueError("Incompatible subgoal checkpoint version or WM latent dimension")
        # Loading a scoring model need not change the proposal sampler's RNG.
        with torch.random.fork_rng(devices=[]):
            network = cls(data["latent_dim"], data["hidden_dim"])
        network.load_state_dict(data["state_dict"])
        return network.to(device).eval().requires_grad_(False)
