# -*- coding: utf-8 -*-
"""天工 2 Pro 资产接入体检：验证 20 DOF 训练子集能被 pro_walk 环境使用。

从 Chapter3_TienKungLab 根目录运行：
    python -u legged_lab/scripts/inspect_pro_asset.py --headless --num_envs 2 --steps 5
"""
import argparse
import sys

import h5py  # noqa: F401  # Windows GUI/Isaac Sim 的 hdf5.dll 兼容处理
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="天工 2 Pro 资产接入体检")
parser.add_argument("--num_envs", type=int, default=2, help="并行环境数，至少为 2。")
parser.add_argument("--steps", type=int, default=5, help="零动作后的小随机动作步数。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import legged_lab  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  # 触发 pro_walk 注册
from legged_lab.utils import task_registry  # noqa: E402


def main() -> None:
    # 让 AMP 数据等项目内相对路径从项目根解析，而不是依赖启动时的当前目录。
    project_root = Path(legged_lab.__file__).resolve().parents[1]
    os.chdir(project_root)

    env_cfg, agent_cfg = task_registry.get_cfgs("pro_walk")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed
    env_class = task_registry.get_task_class("pro_walk")
    env = env_class(env_cfg, args_cli.headless)

    actor_obs, extras = env.get_observations()
    critic_obs = extras["observations"]["critic"]
    print("=" * 72)
    print("天工 2 Pro 资产接入体检（pro_walk）")
    print("=" * 72)
    print(f"num_joints  = {env.robot.num_joints}")
    print(f"num_actions = {env.num_actions}")
    print("joint_names =", env.robot.joint_names)
    print(f"actor_obs   = {tuple(actor_obs.shape)}")
    print(f"critic_obs  = {tuple(critic_obs.shape)}")

    expected_actions = 20
    assert env.num_actions == expected_actions, f"期望 {expected_actions} 个训练关节，实际为 {env.num_actions}"
    assert actor_obs.shape[-1] == 780, f"期望 Actor 780 维，实际为 {actor_obs.shape[-1]}"
    assert critic_obs.shape[-1] == 800, f"期望 Critic 800 维，实际为 {critic_obs.shape[-1]}"

    zero_action = torch.zeros((env.num_envs, env.num_actions), device=env.device)
    actor_obs, reward, done, _ = env.step(zero_action)
    print(f"zero_action: reward_shape={tuple(reward.shape)}, finite={bool(torch.isfinite(reward).all())}, resets={int(done.sum())}")

    for _ in range(args_cli.steps):
        action = 0.1 * (2.0 * torch.rand((env.num_envs, env.num_actions), device=env.device) - 1.0)
        actor_obs, reward, done, _ = env.step(action)
    print(f"random_action: obs_finite={bool(torch.isfinite(actor_obs).all())}, reward_finite={bool(torch.isfinite(reward).all())}")
    print("PASS: Pro 训练子集可实例化、接口维度匹配，并能完成环境步进。")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
