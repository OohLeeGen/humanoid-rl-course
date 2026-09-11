# 对应文档: §4.4 下蹲动作的奖励函数设计 - 蹲起高度指令生成器
"""Squat height command generator for the TienKung squat task.

Target pelvis height is sampled in [0.55, 0.95] m every 4~6 s.
A fixed fraction of environments (rel_standing_envs) is forced to stand
at 0.95 m, which improves robustness of the standing reference.
"""
from __future__ import annotations

import torch
from isaaclab.utils import configclass


@configclass
class SquatHeightCmdCfg:
    """Configuration for the squat height command generator."""

    height_range: tuple[float, float] = (0.55, 0.95)
    resampling_time_range: tuple[float, float] = (4.0, 6.0)
    rel_standing_envs: float = 0.2


class SquatHeightCommand:
    """Generates per-environment target pelvis height commands.

    The generated command has shape [num_envs, 1] and is exposed as
    ``env.squat_height_cmd.command`` for reward functions.
    """

    def __init__(self, cfg: SquatHeightCmdCfg, env):
        self.cfg = cfg
        self.env = env
        self.num_envs = env.num_envs
        self.device = env.device

        self.command = torch.zeros((self.num_envs, 1), dtype=torch.float, device=self.device)
        self.time_since_resample = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.time_to_resample = torch.empty(self.num_envs, dtype=torch.float, device=self.device).uniform_(
            *self.cfg.resampling_time_range
        )

    def resample(self, env_ids: torch.Tensor) -> None:
        """Resample target heights for the given environment ids."""
        if len(env_ids) == 0:
            return
        lo, hi = self.cfg.height_range
        heights = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)
        is_standing = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_standing_envs
        heights[is_standing] = hi  # 强制站立参照
        self.command[env_ids, 0] = heights
        self.time_since_resample[env_ids] = 0.0
        self.time_to_resample[env_ids] = torch.empty(len(env_ids), dtype=torch.float, device=self.device).uniform_(
            *self.cfg.resampling_time_range
        )

    def compute(self, dt: float) -> torch.Tensor:
        """Advance resampling timers and resample environments whose timer expired."""
        self.time_since_resample += dt
        expired = (self.time_since_resample >= self.time_to_resample).nonzero(as_tuple=False).flatten()
        self.resample(expired)
        return self.command

    def reset(self, env_ids: torch.Tensor) -> None:
        """Resample immediately (called on episode reset)."""
        self.resample(env_ids)
