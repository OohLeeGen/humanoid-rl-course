# 对应文档: §4.1 观测空间和动作空间 - 观测/动作空间体检脚本
"""观测与动作空间体检脚本：加载站立任务（stand）环境，逐项验证 §4.1 的设计事实。

验证内容：
  1. 动作空间 —— 维度 20、裁剪 ±100、缩放 0.25、PD 三组增益、仿真解耦（50 Hz 控制）
  2. 观测空间 —— 单帧 78 维分段布局、历史堆叠（×10 帧）、噪声只加在 Actor 侧
  3. 动作链路 —— 策略输出 → 延迟缓冲 → 裁剪 → 缩放 → 关节目标 → PD 控制器
  4. 动作延迟 —— 域随机化选项：演示"延迟缓冲"如何让旧动作晚到

用法（isaaclab conda 环境，工作目录不限；依赖 Chapter3_TienKungLab 的
legged_lab 与 rsl_rl 两个可编辑安装包）：

  # 无头验证（打印全部体检项）
  python -u scripts/inspect_obs_action.py --headless --num_envs 4 --steps 5

  # GUI 演示（机器人保持默认站立位姿，窗口保持打开 60 秒供截图）
  python -u scripts/inspect_obs_action.py --num_envs 1 --steps 3 --action 0 --hold 60
"""

# Windows GUI 模式需在脚本顶部预加载 h5py，避免与 Isaac Sim 自带 hdf5.dll 冲突
import h5py  # noqa: F401
import argparse
import sys
import time

# Windows PowerShell/重定向默认可能使用 GBK；本脚本报告包含 "−"、"τ" 等符号，
# 显式使用 UTF-8，避免体检过程因打印报告而中断。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="§4.1 观测/动作空间体检脚本")
parser.add_argument("--num_envs", type=int, default=4, help="并行环境数量。")
parser.add_argument("--steps", type=int, default=5, help="末尾统计阶段随机动作的步数。")
parser.add_argument("--action", type=float, default=None, help="固定动作值；缺省时使用随机动作。")
parser.add_argument("--hold", type=float, default=0.0, help="GUI 模式下体检结束后保持窗口打开的秒数。")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

import torch  # noqa: E402

from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  触发任务注册（stand / walk / run ...）
import legged_lab  # noqa: E402

# legged_lab 配置里含相对路径资产（如 AMP 动作展示文件），须以仓库根目录为工作目录
leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)

# 单帧观测的分段布局：与 legged_lab/envs/walker_tienkung/tienkung_env.py 中
# compute_current_observations 的拼接顺序一一对应
OBS_LAYOUT = [
    ("root_lin_vel", 0, 3),     # 躯干线速度（本体坐标系）
    ("ang_vel", 3, 6),          # 躯干角速度（本体坐标系，对应 IMU 陀螺仪）
    ("proj_gravity", 6, 9),     # 重力方向在本体坐标系中的投影（对应 IMU 加速度计）
    ("command", 9, 12),         # 速度指令 [vx, vy, w_yaw]
    ("joint_pos", 12, 32),      # 20 个关节位置偏差 q − q_default
    ("joint_vel", 32, 52),      # 20 个关节速度偏差
    ("action", 52, 72),         # 上一步动作（动作回传）
    ("gait_sin", 72, 74),       # 双脚步态相位正弦 sin(2π·phase)
    ("gait_cos", 74, 76),       # 双脚步态相位余弦 cos(2π·phase)
    ("phase_ratio", 76, 78),    # 双脚摆动相占空比
]


def main():
    """创建站立任务环境并逐项体检。"""
    # 与 legged_lab/scripts/train.py 相同的环境创建方式
    env_cfg, agent_cfg = task_registry.get_cfgs("stand")
    env_class = task_registry.get_task_class("stand")
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed   # 与 train.py 一致：场景随机种子取自智能体配置
    env = env_class(env_cfg, args_cli.headless)

    n = args_cli.num_envs
    na = env.num_actions

    print("=" * 72)
    print("§4.1 观测/动作空间体检报告（stand 任务，本机实测）")
    print("=" * 72)

    # ---------- 1. 动作空间 ----------
    print("\n【1】动作空间")
    print(f"  关节数量 num_joints     = {env.robot.num_joints}")
    print(f"  动作维度 num_actions    = {na}（= default_joint_pos 的列数）")
    print(f"  动作裁剪 clip_actions   = ±{env.clip_actions}")
    print(f"  动作缩放 action_scale   = {env.action_scale}")
    print(f"  物理步长 sim.dt         = {env.cfg.sim.dt} s（物理引擎 200 Hz）")
    print(f"  解耦系数 decimation     = {env.cfg.sim.decimation}")
    print(f"  控制周期 step_dt        = {env.step_dt} s → 控制频率 {1.0 / env.step_dt:.0f} Hz")

    # ---------- 2. PD 分组 ----------
    print("\n【2】PD 控制器分组（ImplicitActuator：τ = K·(q_target − q) − D·q̇）")
    for group, act in env.robot.cfg.actuators.items():
        print(f"  [{group}] 关节: {act.joint_names_expr}")
        print(f"      刚度 K: {act.stiffness}")
        print(f"      阻尼 D: {act.damping}")

    # ---------- 3. 观测空间 ----------
    print("\n【3】观测空间：单帧分段布局（与 compute_current_observations 一致）")
    a_frame, c_frame = env.compute_current_observations()
    for label, s, e in OBS_LAYOUT:
        print(f"  [{s:>2}:{e:<2}] {label:<14} {e - s:>2} 维")
    print(f"  → actor  单帧维度 = {a_frame.shape[-1]}")
    print(f"  → critic 单帧维度 = {c_frame.shape[-1]}（= actor 单帧 + feet_contact 双脚触地 2 维）")
    print(f"  → 历史堆叠长度 actor/critic = {env.cfg.robot.actor_obs_history_length} / "
          f"{env.cfg.robot.critic_obs_history_length}")

    # ---------- 4. 噪声 ----------
    print("\n【4】观测噪声（只加在 Actor 侧，Critic 侧无噪声）")
    ns = env.cfg.noise.noise_scales
    print(f"  noise_scales（配置值）: lin_vel={ns.lin_vel}, ang_vel={ns.ang_vel}, "
          f"projected_gravity={ns.projected_gravity}, joint_pos={ns.joint_pos}, "
          f"joint_vel={ns.joint_vel}, height_scan={ns.height_scan}")
    env.add_noise = False
    env.compute_observations()          # 追加一帧"干净"观测
    env.add_noise = True
    env.compute_observations()          # 追加一帧"加噪"观测
    buf = env.actor_obs_buffer.buffer
    noise_injected = (buf[:, -1, :] - buf[:, -2, :]).abs()   # 最近两帧之差 = 注入的噪声
    for label, s, e in OBS_LAYOUT:
        print(f"  [{s:>2}:{e:<2}] {label:<14} 设定幅度 {float(env.noise_scale_vec[s]):>6.3f}"
              f" 实测注入 {float(noise_injected[0, s:e].max()):.4f}")
    cbuf = env.critic_obs_buffer.buffer
    critic_diff = (cbuf[:, -1, :] - cbuf[:, -2, :]).abs().max()
    print(f"  → critic 最近两帧差异 max = {float(critic_diff):.6f}（无噪声，应为 0）")

    # ---------- 5. 堆叠后维度 ----------
    print("\n【5】历史堆叠后的实际观测维度")
    env.add_noise = True
    obs, critic = env.compute_observations()
    print(f"  actor_obs  shape = {tuple(obs.shape)}    （单帧 {a_frame.shape[-1]} × 历史 "
          f"{env.cfg.robot.actor_obs_history_length}）")
    print(f"  critic_obs shape = {tuple(critic.shape)}（单帧 {c_frame.shape[-1]} × 历史 "
          f"{env.cfg.robot.critic_obs_history_length}）")
    newest = env.actor_obs_buffer.buffer[:, -1, :]   # 刚追加的最新一帧
    tail_diff = (obs[:, -a_frame.shape[-1]:] - newest).abs().max()
    print(f"  → 最新一帧位于展平向量末尾（差异 max = {float(tail_diff):.6f}，应为 0）")
    print(f"  → 观测裁剪 clip_obs = ±{env.clip_obs}")
    print(f"  → 速度指令（stand 恒为 0）: {env.command_generator.command[0].tolist()}")

    # ---------- 6. 动作链路 ----------
    print("\n【6】动作链路：策略输出 → 延迟缓冲 → 裁剪 → 缩放 → 关节目标 → PD")
    if args_cli.action is None:
        raw = torch.rand((n, na), device=env.device) * 200.0 - 100.0
    else:
        raw = torch.full((n, na), args_cli.action, device=env.device)
    enable_delay = env.cfg.domain_rand.action_delay.enable
    print(f"  动作延迟开关 enable = {enable_delay}（关闭时延迟为 0，输出原样通过）")
    obs, rew, resets, extras = env.step(raw)
    mask = ~resets
    expected_target = env.action * env.action_scale + env.robot.data.default_joint_pos
    print(f"  裁剪一致：max |env.action − clip(输出)| = "
          f"{float((env.action - torch.clip(raw, -env.clip_actions, env.clip_actions)).abs().max()):.6f}（应为 0）")
    print(f"  目标一致：max |joint_pos_target − (action×{env.action_scale} + 默认位姿)| = "
          f"{float((env.robot.data.joint_pos_target[mask] - expected_target[mask]).abs().max()):.6f}（应为 0）")
    print(f"  关节目标取值范围：[{float(env.robot.data.joint_pos_target.min()):.3f}, "
          f"{float(env.robot.data.joint_pos_target.max()):.3f}] rad")
    # 硬裁剪测试：策略输出超出 ±100 时被强制截断
    env.step(torch.full((n, na), 500.0, device=env.device))
    print(f"  硬裁剪测试：输入 +500 → env.action.max = {float(env.action.max())}（应为 100）")
    env.step(torch.full((n, na), -500.0, device=env.device))
    print(f"  硬裁剪测试：输入 −500 → env.action.min = {float(env.action.min())}（应为 −100）")

    # ---------- 7. 动作延迟（域随机化）演示 ----------
    print("\n【7】动作延迟演示（域随机化选项，默认关闭；此处临时打开验证机制）")
    if n >= 2:
        # 前面的硬裁剪测试留下了 ±100 的历史动作。先以 0 填满缓冲区，
        # 再做 0.3 → -0.3 的两步对照，输出才只反映 1 步延迟本身。
        env.action_buffer.set_time_lag(0)
        for _ in range(env.action_buffer.history_length + 1):
            env.action_buffer.compute(torch.zeros((n, na), device=env.device))
        env.action_buffer.set_time_lag(1, batch_ids=[0])      # 只让 0 号环境延迟 1 个控制步
        a_old = torch.full((n, na), 0.3, device=env.device)
        a_new = torch.full((n, na), -0.3, device=env.device)
        env.step(a_old)
        print(f"  第 1 步后：0 号环境收到 {float(env.action[0, 0]):+.2f}（上一步缓冲的旧值），"
              f"其余环境收到 {float(env.action[1, 0]):+.2f}（本步输入 0.3）")
        env.step(a_new)
        print(f"  第 2 步后：0 号环境收到 {float(env.action[0, 0]):+.2f}（1 步前的 0.3），"
              f"其余环境收到 {float(env.action[1, 0]):+.2f}（本步输入 −0.3）")
        env.action_buffer.set_time_lag(0, batch_ids=[0])      # 恢复无延迟
        print("  → 已恢复无延迟（lag = 0）")
    else:
        print("  → 跳过（该演示需 ≥2 个环境做对比，请用 --num_envs 2 或以上运行）")

    # ---------- 8. 随机动作若干步后的观测统计 ----------
    print(f"\n【8】随机动作 {args_cli.steps} 步后的观测统计（验证数值有限、量级合理）")
    for _ in range(args_cli.steps):
        obs, rew, resets, extras = env.step(torch.rand((n, na), device=env.device) - 0.5)
    for label, s, e in OBS_LAYOUT:
        seg = obs[0, s:e]
        print(f"  [{s:>2}:{e:<2}] {label:<14} mean={float(seg.mean()):+8.4f}  "
              f"std={float(seg.std()):8.4f}  finite={bool(torch.isfinite(seg).all())}")

    print("\n体检完成。以上所有数值均来自本机 Isaac Sim 环境实测。")

    # GUI 模式：保持窗口打开并持续渲染（保证视口内容新鲜，便于观察与截图）
    if not args_cli.headless and args_cli.hold > 0:
        print(f"[READY] 演示窗口保持打开 {args_cli.hold} 秒（可截图）...")
        t0 = time.time()
        while time.time() - t0 < args_cli.hold:
            env.sim.render()
            time.sleep(0.1)

    # TienKungEnv（rsl_rl.VecEnv 子类）不持有仿真上下文，无显式 close 接口；
    # 统一由下方 simulation_app.close() 关闭 Isaac Sim


if __name__ == "__main__":
    main()
    # close sim app
    simulation_app.close()
