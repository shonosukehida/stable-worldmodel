"""Projected gradient descent on physical Cartesian action proposals (B,K,T,8)."""
from dataclasses import dataclass, fields
import math

import torch


def finite(value, name):
    if not torch.isfinite(value).all():
        raise ValueError(f"GPC-OPT encountered non-finite {name}")
    return value


def project_ball(vector, radius):
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (radius / norm.clamp_min(torch.finfo(vector.dtype).tiny)).clamp(max=1)


def corrected_orientation(q, rotation):
    """Compose the DP orientation with a local rotation vector in radians (xyzw)."""
    q = torch.nn.functional.normalize(q, dim=-1)
    angle = torch.linalg.vector_norm(rotation, dim=-1, keepdim=True)
    xyz = 0.5 * torch.sinc(angle / (2 * math.pi)) * rotation
    w = torch.cos(angle / 2)
    v, s = q[..., :3], q[..., 3:]
    quat = torch.cat((s * xyz + w * v + torch.linalg.cross(v, xyz),
                      s * w - (v * xyz).sum(-1, keepdim=True)), dim=-1)
    return torch.nn.functional.normalize(quat, dim=-1)


@dataclass(frozen=True)
class GradientDescent:
    method: str = "gradient_descent"
    num_steps: int = 5
    step_size: float = 0.001
    regularization_weight: float = 0.0
    optimize_position: bool = True
    optimize_orientation: bool = False
    optimize_gripper: bool = False
    max_position_delta_m: float = 0.005
    max_rotation_delta_rad: float = 0.05
    max_gripper_delta: float = 0.05
    max_grad_norm: float | None = None

    def __post_init__(self):
        if self.method != "gradient_descent":
            raise ValueError(f"Unsupported GPC-OPT method {self.method!r}. Expected gradient_descent")
        if type(self.num_steps) is not int or self.num_steps < 0:
            raise ValueError("num_steps must be a nonnegative integer")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name.startswith("optimize_"):
                if type(value) is not bool:
                    raise ValueError(f"{field.name} must be a boolean")
            elif field.name not in ("num_steps", "method") and not (field.name == "max_grad_norm" and value is None):
                if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{field.name} must be finite and nonnegative")
        if self.max_rotation_delta_rad > math.pi:
            raise ValueError("max_rotation_delta_rad must be <= pi")

    def actions(self, base, delta):
        pos, quat, grip = base.split((3, 4, 1), dim=-1)
        if self.optimize_position:
            pos = pos + delta[..., :3]
        if self.optimize_orientation:
            quat = corrected_orientation(quat, delta[..., 3:6])
        if self.optimize_gripper:
            grip = (grip + delta[..., 6:]).clamp(0, 1)
        return torch.cat((pos, quat, grip), dim=-1)

    def project(self, delta, base):
        position = project_ball(delta[..., :3], self.max_position_delta_m)
        rotation = project_ball(delta[..., 3:6], self.max_rotation_delta_rad)
        grip = delta[..., 6:].clamp(-self.max_gripper_delta, self.max_gripper_delta)
        if self.optimize_gripper:
            grip = grip.clamp(-base[..., 7:], 1 - base[..., 7:])
        return torch.cat((position, rotation, grip), dim=-1)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def optimize(self, proposals, cost_fn):
        if proposals.ndim != 4 or proposals.shape[-1] != 8 or not proposals.is_floating_point():
            raise ValueError("GPC-OPT requires floating Cartesian (B,K,T,8) proposals")
        base = finite(proposals.detach().clone(), "DP action")
        qnorm = base[..., 3:7].norm(dim=-1)
        if (qnorm < 1e-8).any():
            raise ValueError("GPC-OPT cannot interpret a zero quaternion")
        adjust_q = self.optimize_orientation and self.num_steps > 0
        if not adjust_q and not torch.allclose(qnorm, torch.ones_like(qnorm), atol=1e-5, rtol=0):
            raise ValueError("DP quaternion is not unit length and cannot be returned unchanged")
        margin = self.max_gripper_delta if self.optimize_gripper and self.num_steps else 0
        if ((base[..., 7] < -margin) | (base[..., 7] > 1 + margin)).any():
            raise ValueError("DP gripper is outside the feasible correction range")
        trace = {k: [] for k in ("cost", "regularization_cost", "gradient_norm", "update_norm")}
        raw_cost = finite(cost_fn(base), "initial DP cost").detach()
        delta = self.project(base.new_zeros((*base.shape[:-1], 7)), base)
        # Normalize each displacement by its own trust radius only in the optional penalty.
        radii = base.new_tensor([self.max_position_delta_m] * 3 + [self.max_rotation_delta_rad] * 3
                                + [self.max_gripper_delta])
        scale = torch.where(radii > 0, radii, 1)
        for _ in range(self.num_steps):
            delta = delta.detach().requires_grad_(True)
            actions = self.actions(base, delta)
            cost = finite(cost_fn(actions), "WM cost")
            if cost.shape != base.shape[:2]:
                raise ValueError("GPC-OPT expects one cost per (batch, candidate)")
            penalty = self.regularization_weight * (delta / scale).square().sum((-1, -2))
            # Differentiate the WM term separately: a detached reward must fail even with a penalty.
            if any((self.optimize_position, self.optimize_orientation, self.optimize_gripper)):
                grad, = torch.autograd.grad(cost.sum(), delta)
            else:
                grad = torch.zeros_like(delta)
            with torch.no_grad():
                grad = finite(grad + (2 * self.regularization_weight) * delta / scale.square(), "gradient")
                norm = finite(grad.flatten(2).norm(dim=-1), "gradient norm")
                if self.max_grad_norm is not None:
                    grad = project_ball(grad.flatten(2), self.max_grad_norm).reshape_as(delta)
                trial = finite(delta - self.step_size * grad, "gradient step")
                updated = self.project(trial, base)
                for key, value in zip(trace, (cost, finite(penalty, "regularization cost"), norm,
                                              (updated - delta).flatten(2).norm(dim=-1))):
                    trace[key].append(value.detach())
                delta = updated
        with torch.no_grad():
            final = finite(self.actions(base, delta) if self.num_steps else base, "optimized actions")
            if not torch.allclose(final[..., 3:7].norm(dim=-1), torch.ones_like(qnorm), atol=1e-5, rtol=0):
                raise ValueError("GPC-OPT produced a non-unit quaternion")
            if ((final[..., 7] < 0) | (final[..., 7] > 1)).any():
                raise ValueError("GPC-OPT produced an out-of-range gripper")
            history = {key: torch.stack(values) if values else base.new_empty((0, *base.shape[:2]))
                       for key, values in trace.items()}
            return final, dict(history, initial_cost=raw_cost, initial_actions=base, optimized_actions=final,
                               correction=delta.detach(), step_size=base.new_tensor(self.step_size))
