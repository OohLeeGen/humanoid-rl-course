# 对应文档: §4.3 关键奖励项分层设计 - 奖励项权重分层体检脚本
"""奖励项权重分层体检脚本：加载 walk_short 任务，按 |weight| 划分四层。

层次定义（与 §4.3 正文一致）：
  第一层 生存底线        |weight| ≈ 200
  第二层 核心行为与姿态  |weight| ∈ [1.0, 2.0]
  第三层 行为微调与平滑  |weight| ∈ [0.01, 0.3]
  第四层 能效与精细控制  |weight| ≈ 0.001

用法（isaaclab conda 环境，工作目录不限）：
  python -u scripts/inspect_reward_layers.py --headless --num_envs 2
"""

import h5py  # noqa: F401
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§4.3 奖励项权重分层体检脚本")
parser.add_argument("--task", type=str, default="walk_short", help="任务 ID（默认 walk_short）。")
parser.add_argument("--num_envs", type=int, default=2, help="并行环境数量。")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402
import legged_lab  # noqa: E402

leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)

LAYERS = [
    ("第一层 生存底线", lambda w: abs(w) >= 100),
    ("第二层 核心行为与姿态", lambda w: 1.0 <= abs(w) < 100),
    ("第三层 行为微调与平滑", lambda w: 0.01 <= abs(w) < 1.0),
    ("第四层 能效与精细控制", lambda w: abs(w) < 0.01),
]


def main():
    env_cfg, agent_cfg = task_registry.get_cfgs(args_cli.task)
    env_class = task_registry.get_task_class(args_cli.task)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene.seed = agent_cfg.seed
    env = env_class(env_cfg, args_cli.headless)

    rm = env.reward_manager
    print("=" * 76)
    print(f"§4.3 奖励项权重分层体检报告（任务 {args_cli.task}，本机实测）")
    print("=" * 76)

    used = set()
    for layer_name, pred in LAYERS:
        print(f"\n{layer_name}")
        for name in rm.active_terms:
            if name in used:
                continue
            w = rm.get_term_cfg(name).weight
            if pred(w):
                print(f"  {name:<30} weight = {w:>10.4g}")
                used.add(name)

    print("\n体检完成。层次判定只依据运行中的 RewardManager 权重。")
    simulation_app.close()


if __name__ == "__main__":
    main()
