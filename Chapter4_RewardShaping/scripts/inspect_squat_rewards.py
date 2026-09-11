# 对应文档: §4.4 下蹲动作的奖励函数设计 - 蹲起奖励体检脚本
"""蹲起奖励体检脚本：加载 squat 任务，逐项核对 §4.4 的奖励设计与高度指令。

验证内容：
  1. 蹲起高度指令 —— [0.55, 0.95] m、20% 环境强制站立、重采样计时器
  2. 奖励项清单 —— SquatRewardCfg 全部奖励项的名称/权重/实现函数
  3. 随机/零动作若干步后每个奖励项的加权单步值
  4. 观测维度 —— 蹲起任务在 walk 单帧 78 维基础上追加 1 维目标骨盆高度

用法（isaaclab conda 环境，工作目录不限；依赖 Chapter3_TienKungLab 的
legged_lab 与 rsl_rl 两个可编辑安装包）：

  # 无头验证
  python -u scripts/inspect_squat_rewards.py --headless --num_envs 4 --steps 10

  # GUI 演示（随机动作，窗口保持打开 60 秒供截图）
  python -u scripts/inspect_squat_rewards.py --num_envs 1 --steps 5 --hold 60
"""

# Windows GUI 模式需在脚本顶部预加载 h5py，避免与 Isaac Sim 自带 hdf5.dll 冲突
import h5py  # noqa: F401
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§4.4 蹲起奖励体检脚本")
parser.add_argument("--num_envs", type=int, default=4, help="并行环境数量。")
parser.add_argument("--steps", type=int, default=10, help="随机动作步数。")
parser.add_argument("--hold", type=float, default=0.0, help="GUI 模式下体检结束后保持窗口打开的秒数。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

import torch  # noqa: E402

from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  触发任务注册
import legged_lab  # noqa: E402

leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)


def get_func_name(func):
    if hasattr(func, "__name__"):
        return func.__name__
    return func.__class__.__name__


def main():
    env_cfg, agent_cfg = task_registry.get_cfgs("squat")
    env_class = task_registry.get_task_class("squat")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed
    env = env_class(env_cfg, args_cli.headless)

    rm = env.reward_manager
    n = args_cli.num_envs
    na = env.num_actions

    print("=" * 76)
    print("§4.4 蹲起奖励体检报告（squat 任务，本机实测）")
    print("=" * 76)

    # ---------- 1. 蹲起高度指令 ----------
    print("\n【1】蹲起高度指令 SquatHeightCmdCfg")
    print(f"  目标高度范围        = {env_cfg.squat_height_cmd.height_range} m")
    print(f"  重采样间隔          = {env_cfg.squat_height_cmd.resampling_time_range} s")
    print(f"  强制站立环境比例    = {env_cfg.squat_height_cmd.rel_standing_envs}")
    cmd = env.squat_height_cmd.command.squeeze(-1)
    print(f"  当前高度指令        = {[float(x) for x in cmd.cpu()]}")
    print(f"  速度指令（应全零）  = {env.command_generator.command[0].tolist()}")

    # ---------- 2. 奖励项清单 ----------
    print("\n【2】SquatRewardCfg 奖励项清单（顺序与 RewardManager 解析一致）")
    print(f"  {'#':>2}  {'名称':<28} {'权重':>10}  {'实现函数'}")
    for idx, name in enumerate(rm.active_terms):
        cfg = rm.get_term_cfg(name)
        print(f"  {idx:>2}  {name:<28} {cfg.weight:>10.4g}  {get_func_name(cfg.func)}")

    # ---------- 3. 随机动作若干步的奖励量级 ----------
    print(f"\n【3】随机动作 {args_cli.steps} 步后，0 号环境各奖励项加权单步值（已含权重，未乘 dt）")
    action = torch.rand((n, na), device=env.device) * 2.0 - 1.0
    for _ in range(args_cli.steps):
        obs, rew, resets, extras = env.step(action)
    total = 0.0
    for name, val in rm.get_active_iterable_terms(0):
        v = val[0]
        total += v
        print(f"  {name:<28} {v:>12.6f}")
    print(f"  {'TOTAL':<28} {total:>12.6f}")
    print(f"  env.step 返回的 reward_buf[0] = {float(rew[0]):.6f}（与 TOTAL 相差 dt 因子）")

    # ---------- 4. 观测维度 ----------
    print("\n【4】观测维度（蹲起任务在 walk 单帧 78 维末尾追加 1 维目标高度）")
    a_frame, c_frame = env.compute_current_observations()
    print(f"  actor  单帧维度 = {a_frame.shape[-1]}（walk/stand 为 78，squat 为 79）")
    print(f"  critic 单帧维度 = {c_frame.shape[-1]}（= actor 单帧 + 双脚触地 2 维）")
    print(f"  历史堆叠长度 actor/critic = {env.cfg.robot.actor_obs_history_length} / "
          f"{env.cfg.robot.critic_obs_history_length}")

    print("\n体检完成。以上奖励项名称、权重、函数均直接读取运行中的 RewardManager。")

    if not args_cli.headless and args_cli.hold > 0:
        print(f"[READY] 演示窗口保持打开 {args_cli.hold} 秒（可截图）...")
        t0 = time.time()
        while time.time() - t0 < args_cli.hold:
            env.sim.render()
            time.sleep(0.1)


if __name__ == "__main__":
    main()
    simulation_app.close()
