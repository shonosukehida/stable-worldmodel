import math

import pytest
import torch

from stable_worldmodel.gpc_opt import GradientDescent


def proposals():
    base = torch.zeros(2, 3, 4, 8, dtype=torch.float64)
    base[..., :3] = torch.tensor([.1, -.2, .3])
    base[..., 6] = 1
    base[..., 7] = .75
    return base


def quadratic(action):
    return (2 * action[..., :3]).square().sum((-1, -2))


def test_exact_physical_gradient_finite_difference_and_independent_candidates():
    base = proposals()
    optimizer = GradientDescent(num_steps=1, step_size=.01, max_position_delta_m=1)
    with torch.inference_mode():
        actions, trace = optimizer.optimize(base, quadratic)
    grad = 8 * base[..., :3]
    torch.testing.assert_close(actions[..., :3], base[..., :3] - .01 * grad)
    torch.testing.assert_close(trace['gradient_norm'][0], grad.flatten(2).norm(dim=-1))
    assert torch.equal(base[..., 3:], actions[..., 3:])
    plus, minus = base.clone(), base.clone()
    plus[1, 2, 3, 0] += 1e-6
    minus[1, 2, 3, 0] -= 1e-6
    numerical = ((quadratic(plus) - quadratic(minus)) / 2e-6)[1, 2]
    torch.testing.assert_close(numerical, grad[1, 2, 3, 0])
    assert (quadratic(actions) < trace['cost'][0]).all()


def test_regularization_clipping_and_trace():
    opt = GradientDescent(num_steps=3, regularization_weight=.1, step_size=.01,
                          max_position_delta_m=.2, max_grad_norm=.2)
    act, trace = opt.optimize(proposals(), quadratic)
    assert (trace['regularization_cost'][0] == 0).all()
    assert (trace['regularization_cost'][1:] > 0).all()
    assert (trace['update_norm'] <= .00200001).all()
    assert not act.requires_grad


@pytest.mark.parametrize('sign', [1, -1])
def test_orientation_gripper_and_position_trust_regions(sign):
    base = proposals()
    base[..., 6] = sign
    base[..., 7] = .98
    opt = GradientDescent(num_steps=3, step_size=1, optimize_orientation=True,
                          optimize_gripper=True)
    def cost(a):
        return -(100 * a[..., :3].sum(-1) + sign * a[..., 4] + a[..., 7]).sum(-1)
    final, _ = opt.optimize(base, cost)
    torch.testing.assert_close(final[..., 3:7].norm(dim=-1), torch.ones_like(base[..., 7]))
    angle = 2 * torch.acos((final[..., 6] * sign).clamp(-1, 1))
    torch.testing.assert_close(angle, torch.full_like(angle, .05))
    assert (final[..., 7] == 1).all()
    assert ((base[..., :3] - final[..., :3]).norm(dim=-1) <= .005000001).all()


@pytest.mark.parametrize('name', ['position', 'orientation', 'gripper'])
def test_disabled_fields_are_exact(name):
    opt = GradientDescent(**{'optimize_' + key: key != name for key in ('position', 'orientation', 'gripper')})
    base = proposals()
    final, _ = opt.optimize(base, lambda a: a.sum((-1, -2)))
    field = {'position': slice(0, 3), 'orientation': slice(3, 7), 'gripper': slice(7, 8)}[name]
    assert torch.equal(base[..., field], final[..., field])


def test_zero_steps():
    base = proposals()
    final, trace = GradientDescent(num_steps=0).optimize(base, quadratic)
    assert torch.equal(base, final)
    assert trace['cost'].shape == (0, 2, 3)


def test_detached_cost_fails_even_with_regularization():
    with pytest.raises(RuntimeError, match='grad'):
        GradientDescent(regularization_weight=.5).optimize(proposals(), lambda a: quadratic(a).detach())


@pytest.mark.parametrize('value', [float('inf'), float('nan')])
def test_invalid_cost(value):
    with pytest.raises(ValueError, match='cost'):
        GradientDescent().optimize(proposals(), lambda a: quadratic(a) * value)


def test_finite_cost_infinite_gradient():
    with pytest.raises(ValueError, match='gradient'):
        GradientDescent().optimize(proposals(), lambda a: (a[..., 0] - a[..., 0].detach()).sqrt().sum(-1))


@pytest.mark.parametrize('column,value', [(6, 0.), (6, .7), (7, 1.5), (0, math.inf)])
def test_invalid_physical_proposal_fails_closed(column, value):
    base = proposals()
    base[..., column] = value
    with pytest.raises(ValueError):
        GradientDescent().optimize(base, quadratic)


def test_unknown_method():
    with pytest.raises(ValueError, match='gradient_descent'):
        GradientDescent(method='cem')
