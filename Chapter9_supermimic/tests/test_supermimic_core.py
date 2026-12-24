from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from supermimic.tasks.direct.supermimic.mdp import (
    ANCHOR_POS_DIM,
    ANCHOR_POS_NOISE,
    GOAL_FRAME_DIM,
    MDP,
    NUM_J,
    OBS_DIM,
    flatten_state,
    goal_dim,
)
from supermimic.tasks.direct.supermimic.rotations import so3_exp
from supermimic.tasks.direct.supermimic.trainer import (
    CHECKPOINT_FORMAT,
    TrainerConfig,
    VibedTrainer,
    _GlobalDriftAccumulator,
    evaluate_policy,
    validate_checkpoint,
)
from supermimic.tasks.direct.supermimic import trainer as trainer_module


class FakeMotion:
    def __init__(self, root_p: torch.Tensor):
        self.root_p = root_p
        self.root_R = torch.eye(3).expand(root_p.shape[0], 3, 3).clone()
        self.goal_calls = []

    def goal(self, frames: torch.Tensor, K: int) -> torch.Tensor:
        self.goal_calls.append((frames.detach().clone(), K))
        frames = frames.reshape(-1)
        futures = (frames[:, None] + torch.arange(1, K + 1)).clamp(max=self.root_p.shape[0] - 1)
        local_dp = self.root_p[futures] - self.root_p[frames, None]
        result = torch.zeros((frames.numel(), K, GOAL_FRAME_DIM), dtype=self.root_p.dtype, device=frames.device)
        result[..., :3] = local_dp
        return result.reshape(frames.numel(), K * GOAL_FRAME_DIM)


def make_mdp(motion: FakeMotion) -> MDP:
    mdp = object.__new__(MDP)
    mdp.motion = motion
    return mdp


def state(p: torch.Tensor, R: torch.Tensor | None = None):
    lead = p.shape[:-1]
    if R is None:
        R = torch.eye(3, device=p.device).expand(*lead, 3, 3).clone()
    z3 = torch.zeros_like(p)
    zq = torch.zeros((*lead, NUM_J), device=p.device)
    return p, R, z3, z3.clone(), zq, zq.clone()


def test_policy_goal_appends_robot_frame_root_error_without_changing_reference_features():
    motion = FakeMotion(torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]]))
    mdp = make_mdp(motion)
    p = torch.tensor([[0.1, 0.2, 0.0], [0.7, -0.1, 0.0]])
    f = torch.tensor([0, 1])

    g = mdp.policy_goal(state(p), f, K=2)
    shifted = mdp.policy_goal(state(p + torch.tensor([0.2, 0.0, 0.0])), f, K=2)

    motion_width = 2 * GOAL_FRAME_DIM
    assert ANCHOR_POS_DIM == 3
    assert OBS_DIM == 102
    assert GOAL_FRAME_DIM * 10 == 750
    assert goal_dim(10) == 753
    assert goal_dim(2) == motion_width + 3
    assert g.shape == (2, goal_dim(2))
    torch.testing.assert_close(g[:, :motion_width], shifted[:, :motion_width])
    assert not torch.allclose(g[:, -3:], shifted[:, -3:])
    torch.testing.assert_close(g[0, -3:], torch.tensor([-0.1, -0.2, 0.0]))


def test_policy_goal_uses_robot_frame_for_heading_and_arbitrary_leading_batches():
    motion = FakeMotion(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    mdp = make_mdp(motion)
    angle = torch.tensor(math.pi / 2)
    R = so3_exp(torch.stack((torch.zeros_like(angle), torch.zeros_like(angle), angle))).expand(2, 2, 3, 3)
    p = torch.zeros((2, 2, 3))
    f = torch.zeros((2, 2), dtype=torch.long)

    g = mdp.policy_goal(state(p, R), f, K=1)

    assert g.shape == (2, 2, goal_dim(1))
    torch.testing.assert_close(g[..., -3:], torch.tensor([0.0, -1.0, 0.0]).expand(2, 2, 3), atol=1e-6, rtol=0)


def test_policy_goal_is_translation_invariant_and_keeps_differentiable_feedback():
    root_p = torch.tensor([[0.2, -0.1, 0.3], [0.4, 0.2, 0.3], [0.7, 0.1, 0.4], [0.9, 0.3, 0.5]])
    motion = FakeMotion(root_p.clone())
    mdp = make_mdp(motion)
    p = torch.tensor([[0.1, 0.4, 0.2]], requires_grad=True)
    R = torch.eye(3).unsqueeze(0).clone().requires_grad_()
    f = torch.tensor([0])
    g = mdp.policy_goal(state(p, R), f, K=2)
    weights = torch.tensor([[0.5, -1.0, 0.8]])
    (g[..., -3:] * weights).sum().backward()
    assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert R.grad is not None and torch.isfinite(R.grad).all() and R.grad.abs().sum() > 0

    delta = torch.tensor([4.0, -2.0, 0.0])
    shifted_motion = FakeMotion(root_p + delta)
    shifted = make_mdp(shifted_motion).policy_goal(state(p.detach() + delta, R.detach()), f, K=2)
    torch.testing.assert_close(g.detach(), shifted)


def test_policy_goal_noise_is_bounded_and_only_changes_feedback_tail():
    motion = FakeMotion(torch.zeros((8, 3)))
    mdp = make_mdp(motion)
    S = state(torch.zeros((64, 3)))
    f = torch.arange(64) % 6
    clean = mdp.policy_goal(S, f, K=3)
    torch.manual_seed(7)
    noisy = mdp.policy_goal(S, f, K=3, noise=True)

    assert ANCHOR_POS_NOISE == 0.25
    torch.testing.assert_close(noisy[:, :-ANCHOR_POS_DIM], clean[:, :-ANCHOR_POS_DIM])
    assert torch.all((noisy[:, -ANCHOR_POS_DIM:] - clean[:, -ANCHOR_POS_DIM:]).abs() <= ANCHOR_POS_NOISE)
    assert not torch.equal(noisy[:, -ANCHOR_POS_DIM:], clean[:, -ANCHOR_POS_DIM:])


class _ImagMDP:
    def __init__(self, motion: FakeMotion):
        self.motion = motion
        self.policy_state = None

    def policy_goal(self, S, f, K, noise=False):
        self.policy_state = S
        return MDP.policy_goal(self, S, f, K, noise=noise)

    def obs(self, S, a_prev, xi, f):
        return torch.zeros((*S[0].shape[:-1], OBS_DIM))

    def add_noise(self, obs):
        return obs


class _Predictor:
    def step(self, S, action, xi):
        p, R, v, w, q, qd = S
        return (p + torch.tensor([0.0, 0.0, 0.4]), R, v, w, q, qd)


def test_imagination_goal_is_recomputed_from_predicted_next_state():
    motion = FakeMotion(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))
    trainer = object.__new__(VibedTrainer)
    trainer.pi = lambda hist, goal: torch.zeros((hist.shape[0], NUM_J))
    trainer.wm = _Predictor()
    trainer.mdp = _ImagMDP(motion)
    trainer.motion = motion
    trainer.K = 2
    S0 = state(torch.zeros((1, 3)))
    hist = torch.zeros((1, 2, OBS_DIM))
    xi = torch.zeros((1, 1))
    f = torch.tensor([0])

    S1, _, _, f1, g1 = trainer._imag_step(S0, hist, torch.zeros((1, NUM_J)), f, xi, xi, torch.empty((1, 1)))

    torch.testing.assert_close(f1, torch.tensor([1]))
    assert trainer.mdp.policy_state is S1
    expected = motion.root_p[f1] - S1[0]
    assert torch.all((g1[:, -3:] - expected).abs() <= ANCHOR_POS_NOISE)


class _FakeKin:
    def forward(self, p, R, v, w, q, qd):
        body_p = p.unsqueeze(-2).expand(*p.shape[:-1], 2, 3)
        return body_p, None, None, None


class _DriftMotion:
    names = ["long", "short"]
    clip_len = torch.tensor([3, 2])
    clip_start = torch.tensor([0, 3])
    clip_end = torch.tensor([2, 4])
    root_p = torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.], [5., 0., 0.], [5., 0., 0.]])
    root_R = torch.eye(3).expand(5, 3, 3).clone()
    body_p = root_p[:, None, :].expand(5, 2, 3).clone()


def test_drift_accumulator_excludes_finished_environment_steps():
    motion = _DriftMotion()
    mdp = type("FakeMDP", (), {"kin": _FakeKin()})()
    drift = _GlobalDriftAccumulator(motion, mdp, max_steps=2)
    R = torch.eye(3).expand(2, 3, 3).clone()
    zeros = torch.zeros((2, 3))
    joints = torch.zeros((2, NUM_J))
    # Both clips contribute their first poststep sample.
    p = torch.tensor([[0.1, 0.0, 0.0], [5.1, 0.0, 0.0]])
    drift.update((p, R, zeros, zeros, joints, joints), torch.tensor([1, 4]), torch.tensor([True, True]))
    # The short clip is already finished; its later stale simulator state is ignored.
    p2 = torch.tensor([[0.2, 0.0, 0.0], [50.0, 0.0, 0.0]])
    drift.update((p2, R, zeros, zeros, joints, joints), torch.tensor([2, 4]), torch.tensor([True, False]))

    aggregate, clips = drift.summary()
    assert clips[1]["max_root_xy_error_m"] == pytest.approx(0.1)
    assert aggregate["mean_root_xy_error_m"] == pytest.approx(0.4 / 3)


class _EvalEnv:
    def __init__(self, motion: FakeMotion):
        self.N = len(motion.names)
        self.motion = motion
        self.device = torch.device("cpu")
        self.done_eval = torch.zeros(self.N, dtype=torch.bool)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool)
        self.a_prev = torch.zeros((self.N, NUM_J))
        self.xi = torch.zeros((self.N, 1))
        self.f = torch.zeros(self.N, dtype=torch.long)
        self.p = torch.zeros((self.N, 3))

    def reset(self, ids, frames):
        self.f = frames.clone()
        self.p = self.motion.root_p[frames].clone()

    def state(self):
        return state(self.p)

    def step(self, action):
        f0 = self.f.clone()
        f1 = torch.minimum(f0 + 1, self.motion.clip_end)
        residual = torch.tensor([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0]])
        residual = torch.where(self.done_eval[:, None], torch.tensor([50.0, 0.0, 0.0]), residual)
        p1 = self.motion.root_p[f1] + residual
        S1 = state(p1)
        self.p, self.f = p1, f1
        self.done_eval |= f1 >= self.motion.clip_end
        return {"f": f0, "s1": flatten_state(S1), "r": torch.ones(self.N)}


class _EvalPolicy(nn.Module):
    def __init__(self, obs_dim, goal_dim, hist):
        super().__init__()
        self.goal_dim = goal_dim

    def forward(self, history, goal):
        assert goal.shape[-1] == self.goal_dim
        return torch.zeros((history.shape[0], NUM_J), device=history.device)


def test_evaluate_policy_masks_finished_clip_and_reports_planned_steps(monkeypatch):
    motion = FakeMotion(torch.tensor([[0., 0., 0.], [0., 0., 0.], [0., 0., 0.],
                                      [5., 0., 0.], [5., 0., 0.]]))
    motion.names = ["long", "short"]
    motion.clip_len = torch.tensor([3, 2])
    motion.clip_start = torch.tensor([0, 3])
    motion.clip_end = torch.tensor([2, 4])
    motion.body_p = motion.root_p[:, None, :].expand(5, 2, 3).clone()
    mdp = _ImagMDP(motion)
    mdp.kin = _FakeKin()
    env = _EvalEnv(motion)
    config = TrainerConfig(amp="none")
    payload = {"config": config.__dict__, "pi": {}, "iteration": 0, "wall_time": 0.0, "saved_at": "now"}
    monkeypatch.setattr(trainer_module, "Policy", _EvalPolicy)
    monkeypatch.setattr(trainer_module, "validate_checkpoint", lambda payload: None)

    result = evaluate_policy(env, motion, mdp, payload, "cpu")

    assert result["per_clip"]["short"]["steps"] == 1
    assert result["per_clip"]["short"]["planned_steps"] == 1
    assert result["per_clip"]["short"]["max_root_xy_error_m"] == pytest.approx(0.1)
    assert result["max_root_xy_error_m"] == pytest.approx(0.1)
    assert result["mean_root_xy_error_m"] == pytest.approx(0.1)


def test_checkpoint_format_rejects_incompatible_checkpoint():
    assert CHECKPOINT_FORMAT == "supermimic_tg2_anchor_isaaclab_physx"
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        validate_checkpoint({"format": "unsupported_format", "schema_version": 1})
    assert TrainerConfig().goal_frames == 10
