# 对应文档: §4.2 奖励函数塑形的原理和过程 - 奖励函数体检脚本
"""奖励函数体检脚本：加载 walk_short 任务，逐项核对 §4.2 的奖励塑形设计事实。

验证内容：
  1. 奖励项清单 —— 每个奖励项的名称、权重、实现函数、参数
  2. 奖励项分类 —— 对照文档中的正向奖励 / 惩罚 / 平滑 / 物理限制等类别
  3. 实际量级 —— 随机/零动作若干步后，打印每个奖励项的加权单步值，
     直观看到“前进奖励”与“力矩/动作惩罚”的量级差异（对应权重归一化的重要性）
  4. 三位一体 —— 奖励项依赖的观测/动作信息与 §4.1 观测动作空间布局对应

用法（isaaclab conda 环境，工作目录不限；依赖 Chapter3_TienKungLab 的
legged_lab 与 rsl_rl 两个可编辑安装包）：

  # 无头验证（打印全部奖励项与几步实测值）
  python -u scripts/inspect_rewards.py --headless --num_envs 4 --steps 10

  # GUI 演示（机器人随机动作，窗口保持打开 60 秒供观察/截图）
  python -u scripts/inspect_rewards.py --num_envs 1 --steps 5 --hold 60
"""

# Windows GUI 模式需在脚本顶部预加载 h5py，避免与 Isaac Sim 自带 hdf5.dll 冲突
import h5py  # noqa: F401
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§4.2 奖励函数体检脚本")
parser.add_argument("--task", type=str, default="walk_short", help="任务 ID（默认 walk_short）。")
parser.add_argument("--num_envs", type=int, default=4, help="并行环境数量。")
parser.add_argument("--steps", type=int, default=10, help="随机动作步数。")
parser.add_argument("--hold", type=float, default=0.0, help="GUI 模式下体检结束后保持窗口打开的秒数。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

import torch  # noqa: E402

from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  触发任务注册
import legged_lab  # noqa: E402

# legged_lab 配置里含相对路径资产，须以仓库根目录为工作目录
leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)


def get_func_name(func) -> str:
    """返回奖励项实现函数名，兼容普通函数与类函数。"""
    if hasattr(func, "__name__"):
        return func.__name__
    return func.__class__.__name__


def main():
    env_cfg, agent_cfg = task_registry.get_cfgs(args_cli.task)
    env_class = task_registry.get_task_class(args_cli.task)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed
    env = env_class(env_cfg, args_cli.headless)

    rm = env.reward_manager
    n = args_cli.num_envs
    na = env.num_actions

    print("=" * 76)
    print(f"§4.2 奖励函数体检报告（任务 {args_cli.task}，本机实测）")
    print("=" * 76)

    # ---------- 1. 奖励项清单 ----------
    print("\n【1】奖励项清单（顺序与 RewardManager 解析一致）")
    print(f"  {'#':>2}  {'名称':<32} {'权重':>10}  {'实现函数'}")
    for idx, name in enumerate(rm.active_terms):
        cfg = rm.get_term_cfg(name)
        print(f"  {idx:>2}  {name:<32} {cfg.weight:>10.4g}  {get_func_name(cfg.func)}")

    # ---------- 2. 奖励项分类（对应文档 4.2.1 的类别） ----------
    print("\n【2】奖励项分类映射（与 §4.2 正文对应）")
    category_map = [
        ("前进/速度类（正向）", ["track_lin_vel_xy_exp", "track_ang_vel_z_exp"]),
        ("存活/终止类", ["alive", "termination_penalty"]),
        ("姿态/平衡惩罚", ["flat_orientation_l2", "body_orientation_l2", "ang_vel_xy_l2", "lin_vel_z_l2"]),
        ("动作能耗/平滑惩罚", ["energy", "action_rate_l2", "dof_acc_l2", "ankle_torque", "ankle_action"]),
        ("关节/结构限制", ["dof_pos_limits", "joint_deviation_hip", "joint_deviation_arms", "joint_deviation_legs"]),
        ("接触/自碰撞/步态高级项", [
            "undesired_contacts", "feet_slide", "feet_force", "feet_too_near", "feet_stumble",
            "gait_feet_frc_perio", "gait_feet_spd_perio", "gait_feet_frc_support_perio",
        ]),
    ]
    active = set(rm.active_terms)
    for label, names in category_map:
        present = [name for name in names if name in active]
        if present:
            print(f"  {label:<20} {', '.join(present)}")

    # ---------- 3. 随机动作若干步的奖励量级 ----------
    print(f"\n【3】随机动作 {args_cli.steps} 步后，0 号环境各奖励项加权单步值（已含权重，未乘 dt）")
    print("  （用于观察不同奖励项的量级差异，对应正文“先归一化再调权重”的动机）")
    action = torch.rand((n, na), device=env.device) * 2.0 - 1.0   # 小随机动作
    for step in range(args_cli.steps):
        obs, rew, resets, extras = env.step(action)
    print(f"  {'名称':<32} {'加权单步值':>12}")
    total = 0.0
    for name, val in rm.get_active_iterable_terms(0):
        v = val[0]
        total += v
        print(f"  {name:<32} {v:>12.6f}")
    print(f"  {'TOTAL':<32} {total:>12.6f}")
    print(f"  env.step 返回的 reward_buf[0] = {float(rew[0]):.6f}（与 TOTAL 相差 dt 因子）")

    # ---------- 4. 依赖的观测/动作信息 ----------
    print("\n【4】奖励项依赖信息与 §4.1 观测/动作空间对应")
    print("  - 速度类奖励依赖 root_lin_vel / command（观测 [0:3] / [9:12]）")
    print("  - 姿态类奖励依赖 projected_gravity / body_orientation（观测 [3:9] 附近）")
    print("  - 关节限制/偏差依赖 joint_pos（观测 [12:32]）")
    print("  - 动作能耗/平滑依赖 action 与 applied_torque / joint_vel（动作空间 + 关节速度）")
    print("  - 接触类依赖 contact_sensor（Critic 特权观测附加双脚触地 2 维）")

    print("\n体检完成。以上奖励项名称、权重、函数均直接读取运行中的 RewardManager。")

    # GUI 模式：保持窗口打开并持续渲染
    if not args_cli.headless and args_cli.hold > 0:
        print(f"[READY] 演示窗口保持打开 {args_cli.hold} 秒（可截图）...")
        t0 = time.time()
        while time.time() - t0 < args_cli.hold:
            env.sim.render()
            time.sleep(0.1)


if __name__ == "__main__":
    main()
    simulation_app.close()
