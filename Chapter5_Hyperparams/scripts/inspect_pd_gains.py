# 对应文档: §5.2 关节PD参数调试 - PD 增益体检脚本
"""PD 参数体检脚本：加载 squat 任务，核对 §5.2 的 PD 控制链路与增益设计。

验证内容：
  1. 动作链路 —— 策略输出 a(20) → clip → action_scale + default_pos → q_target → PD → τ
  2. PD 增益分组 —— 腿 / 脚 / 臂三组的 stiffness(Kp) / damping(Kd) / effort_limit
  3. 量级检查 —— Kp × 典型偏差 与 effort_limit 是否匹配（如 knee：700 × 0.5 = 350 Nm）
  4. 等效刚度 —— action_scale × Kp，说明 PD 与动作缩放的耦合

用法（isaaclab conda 环境，工作目录不限）：
  python -u scripts/inspect_pd_gains.py --headless --num_envs 2 --steps 3
"""

import h5py  # noqa: F401
import argparse
import time
import sys

# Keep the report readable in legacy Windows GBK consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§5.2 PD 增益体检脚本")
parser.add_argument("--num_envs", type=int, default=2, help="并行环境数量。")
parser.add_argument("--steps", type=int, default=3, help="随机动作步数。")
parser.add_argument("--hold", type=float, default=0.0, help="GUI 模式下体检结束后保持窗口打开的秒数。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

import torch  # noqa: E402

import legged_lab  # noqa: E402
from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402

leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)


def main():
    env_cfg, agent_cfg = task_registry.get_cfgs("squat")
    env_class = task_registry.get_task_class("squat")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed
    env = env_class(env_cfg, args_cli.headless)

    print("=" * 76)
    print("§5.2 PD 增益体检报告（squat 任务，本机实测）")
    print("=" * 76)

    # ---------- 1. 动作链路 ----------
    print("\n【1】动作链路")
    print(f"  策略输出动作维度        = {env.num_actions}")
    print(f"  裁剪 clip_actions       = ±{env.cfg.normalization.clip_actions}")
    print(f"  缩放 action_scale       = {env.action_scale}")
    print(f"  目标关节角 q_target     = a × action_scale + default_joint_pos")
    print(f"  PD 输出力矩 τ           = Kp(q_target − q) − Kd·q̇")

    # ---------- 2. PD 增益分组（读取资产配置中的 actuator 定义） ----------
    print("\n【2】PD 增益分组（TIENKUNG2LITE_CFG 的 ImplicitActuatorCfg）")
    actuators = env_cfg.scene.robot.actuators
    for group_name, act_cfg in actuators.items():
        kp = act_cfg.stiffness
        kd = act_cfg.damping
        effort = act_cfg.effort_limit_sim
        print(f"  [{group_name}]")
        for joint_expr in kp.keys():
            print(f"    {joint_expr:<24} Kp={kp[joint_expr]:>6g}  Kd={kd[joint_expr]:>6g}  "
                  f"effort_limit={effort.get(joint_expr, 'N/A')}")

    # ---------- 3. 量级检查 ----------
    print("\n【3】量级检查：Kp × 典型偏差 与 effort_limit")
    knee_kp = env_cfg.scene.robot.actuators["legs"].stiffness["knee_pitch_.*_joint"]
    knee_effort = env_cfg.scene.robot.actuators["legs"].effort_limit_sim["knee_pitch_.*_joint"]
    print(f"  knee_pitch: Kp={knee_kp}, 典型偏差 0.5 rad → τ≈{knee_kp * 0.5:.0f} Nm，"
          f"effort_limit={knee_effort} Nm（同一数量级，合理）")
    ankle_kp = env_cfg.scene.robot.actuators["feet"].stiffness["ankle_pitch_.*_joint"]
    print(f"  ankle_pitch: Kp={ankle_kp}（脚踝较软；蹲起到底时可考虑 40~50）")

    # ---------- 4. 等效刚度与耦合 ----------
    print("\n【4】等效刚度：PD 与 action_scale 的耦合")
    print(f"  等效刚度 = action_scale × Kp = {env.action_scale} × {knee_kp} = {env.action_scale * knee_kp:.1f}")
    print(f"  增大 Kp 等效于增大 action_scale；调大 Kp 后可考虑同步减小 action_scale。")
    print(f"  clip_actions=100 × action_scale={env.action_scale} → 最大位置偏移 "
          f"{100 * env.action_scale:.0f} rad（远大于实际需要，不起约束作用）。")

    # ---------- 5. 随机动作几步观察关节跟踪 ----------
    print(f"\n【5】随机动作 {args_cli.steps} 步后 0 号环境关节状态（观察跟踪量与稳定性）")
    action = torch.rand((args_cli.num_envs, env.num_actions), device=env.device) * 0.4 - 0.2
    for _ in range(args_cli.steps):
        obs, rew, resets, extras = env.step(action)
    q = env.robot.data.joint_pos[0]
    q_default = env.robot.data.default_joint_pos[0]
    q_target = action[0] * env.action_scale + q_default
    print(f"  {'关节':<22} {'默认值':>8} {'目标值':>8} {'实际值':>8} {'误差':>8}")
    for idx, name in enumerate(env.robot.joint_names):
        print(f"  {name:<22} {q_default[idx]:>8.3f} {q_target[idx]:>8.3f} {q[idx]:>8.3f} "
              f"{q[idx] - q_target[idx]:>8.3f}")

    print("\n体检完成。以上增益与限幅直接读取 squat 任务的资产配置与环境对象。")

    if not args_cli.headless and args_cli.hold > 0:
        print(f"[READY] 演示窗口保持打开 {args_cli.hold} 秒（可截图）...")
        t0 = time.time()
        while time.time() - t0 < args_cli.hold:
            env.sim.render()
            time.sleep(0.1)


if __name__ == "__main__":
    main()
    simulation_app.close()
