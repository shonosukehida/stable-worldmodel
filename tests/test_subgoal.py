import pytest
import torch

from stable_worldmodel.policy import GPCPolicy
from stable_worldmodel.reward import gpc_scoring_options
from stable_worldmodel.subgoal import SubgoalMLP
from test_gpc_goal_mode import build, observations


def test_subgoal_targets_actual_evaluated_horizon(tmp_path):
    path = tmp_path / "subgoal.pt"
    mlp = SubgoalMLP(3, 3)
    with torch.no_grad():
        # Force the target to depend on all three inputs.
        mlp.net[0].weight.copy_(torch.cat((torch.eye(3), torch.eye(3), torch.ones(3, 1)), 1))
        mlp.net[0].bias.zero_()
        mlp.net[2].weight.copy_(torch.eye(3))
        mlp.net[2].bias.zero_()
    torch.save(mlp.checkpoint(), path)
    policy = build(goal_mode="subgoal", subgoal_checkpoint=path, action_horizon=9)
    assert not policy.subgoal_network.training
    assert not any(p.requires_grad for p in policy.subgoal_network.parameters())
    obs = observations()
    trace = []
    policy.subgoal_network.register_forward_hook(lambda _, args, out: trace.append((args, out)))
    chunk = policy.get_action_chunk(obs)
    (current, goal, h), target = trace.pop()
    candidates = policy.diffusion_policy.candidates[:, :, 1:]
    assert h == candidates.shape[2] == 3
    torch.testing.assert_close(current[:, 0], torch.tensor([[0, 1, 2], [5, 4, 5.]]))
    torch.testing.assert_close(goal[:, 0], torch.tensor([[5, 5, 4], [1, 0, 0.]]))
    assert torch.equal(target, current + goal + h)
    terminal = policy.world_model.wm_actions[:, :, -1]
    costs = (terminal - target).square().sum(-1)
    assert torch.equal(policy.reward_fn(dict(goal_emb=target, predicted_emb=policy.world_model.wm_actions), {}),
                       -costs)
    assert torch.equal(policy.selected_candidate_index, costs.argmin(1))
    assert torch.equal(torch.from_numpy(chunk), candidates[torch.arange(2), costs.argmin(1)])


@pytest.mark.parametrize("mode", [None, "final_goal", "current_observation", "latent_smoothness"])
def test_other_modes_never_load_subgoal(mode, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected subgoal initialization")
    monkeypatch.setattr(SubgoalMLP, "load", unexpected)
    options = {"subgoal_checkpoint": "/missing.pt", "smoothness_horizon": 2}
    if mode:
        options["goal_mode"] = mode
    wm = build().world_model
    settings = gpc_scoring_options(options, wm)
    assert "subgoal_checkpoint" not in settings
    policy = GPCPolicy(build().diffusion_policy, wm, **settings)
    assert not hasattr(policy, "subgoal_network")


def test_subgoal_requires_checkpoint_and_rank():
    with pytest.raises(ValueError, match="subgoal_checkpoint"):
        build(goal_mode="subgoal")
    for option in (dict(rank={"enabled": False}), dict(execute_first_candidate=True)):
        with pytest.raises(ValueError, match="minimum-cost"):
            build(goal_mode="subgoal", **option)
