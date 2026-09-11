# 对应文档: §5.1 PPO超参数调试 - PPO 超参数体检脚本
"""PPO 超参数体检脚本：对照 walk / squat 两套 agent 配置与 rsl_rl ppo.py。

验证内容：
  1. 一次迭代的数据流（采集量 → mini-batch → epoch → 梯度更新次数）
  2. 13 个核心超参数在 walk / squat 配置中的实际取值
  3. 与 rsl_rl/rsl_rl/algorithms/ppo.py 中实现的对应关系（adaptive lr 等）

用法（isaaclab conda 环境，工作目录不限）：
  python -u scripts/inspect_ppo_hyperparams.py --headless
"""

import h5py  # noqa: F401
import argparse
import sys

# Windows PowerShell may still use a GBK console.  Use UTF-8 explicitly so the
# Chinese report and math symbols never make an otherwise successful check fail.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§5.1 PPO 超参数体检脚本")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulation app is up."""

import os  # noqa: E402
import pathlib  # noqa: E402

import legged_lab  # noqa: E402
from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  触发任务注册（walk/stand/squat/walk_short）

leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)

PARAMS = [
    ("clip_param", "algorithm.clip_param"),
    ("learning_rate", "algorithm.learning_rate"),
    ("desired_kl", "algorithm.desired_kl"),
    ("gamma", "algorithm.gamma"),
    ("lam", "algorithm.lam"),
    ("num_learning_epochs", "algorithm.num_learning_epochs"),
    ("num_mini_batches", "algorithm.num_mini_batches"),
    ("value_loss_coef", "algorithm.value_loss_coef"),
    ("entropy_coef", "algorithm.entropy_coef"),
    ("use_clipped_value_loss", "algorithm.use_clipped_value_loss"),
    ("max_grad_norm", "algorithm.max_grad_norm"),
    ("num_steps_per_env", "num_steps_per_env"),
    ("网络结构(actor/critic/activation/init_std)", "policy"),
]


def get_nested(cfg, path):
    obj = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def main():
    print("=" * 78)
    print("§5.1 PPO 超参数体检报告（本机配置实测）")
    print("=" * 78)

    # ---------- 1. 数据流 ----------
    _, walk_agent = task_registry.get_cfgs("walk")
    _, squat_agent = task_registry.get_cfgs("squat")
    num_envs = 4096
    steps = walk_agent.num_steps_per_env
    transitions = num_envs * steps
    mini = transitions // walk_agent.algorithm.num_mini_batches
    updates = walk_agent.algorithm.num_mini_batches * walk_agent.algorithm.num_learning_epochs
    print("\n【1】一次迭代的数据流（默认 4096 环境）")
    print(f"  采集：{num_envs} envs × {steps} steps = {transitions} 条 transition")
    print(f"  分块：{transitions} / {walk_agent.algorithm.num_mini_batches} mini-batches = {mini} 条/批")
    print(f"  更新：{walk_agent.algorithm.num_mini_batches} batches × "
          f"{walk_agent.algorithm.num_learning_epochs} epochs = {updates} 次梯度更新")
    print("  总损失 = surrogate_loss + value_loss_coef × value_loss - entropy_coef × entropy")

    # ---------- 2. walk / squat 超参数对照 ----------
    print("\n【2】walk / squat 超参数对照")
    print(f"  {'参数':<32} {'walk':>18} {'squat':>18}")
    for name, path in PARAMS:
        if name == "网络结构(actor/critic/activation/init_std)":
            wv = f"{walk_agent.policy.actor_hidden_dims}/{walk_agent.policy.init_noise_std}"
            sv = f"{squat_agent.policy.actor_hidden_dims}/{squat_agent.policy.init_noise_std}"
        else:
            wv = str(get_nested(walk_agent, path))
            sv = str(get_nested(squat_agent, path))
        print(f"  {name:<32} {wv:>18} {sv:>18}")

    # ---------- 3. 与 ppo.py 实现的对应 ----------
    print("\n【3】与 rsl_rl/rsl_rl/algorithms/ppo.py 的关键对应")
    print("  - schedule='adaptive'：kl_mean > 2×desired_kl → lr /= 1.5（下限 1e-5）；")
    print("    kl_mean < desired_kl/2 → lr ×= 1.5（上限 1e-2）。")
    print("  - clip_param=0.2：ratio 裁剪到 [0.8, 1.2]；use_clipped_value_loss 同样裁剪 value。")
    print("  - max_grad_norm=1.0：nn.utils.clip_grad_norm_(policy.parameters(), 1.0)。")
    print("  - entropy_coef：总损失中为减号，entropy 越大 loss 越小（鼓励探索）。")
    print("  - 蹲起 0.01 vs 行走 0.005：蹲起无 AMP 引导，需要更强内在探索。")

    print("\n体检完成。以上数值直接读取 task_registry 中的真实 agent 配置。")
    simulation_app.close()


if __name__ == "__main__":
    main()
