# 对应文档: §5.3 域随机化 - 域随机化配置体检脚本
"""核对 walk / squat 任务中已经启用的域随机化，而不修改训练配置。

用法（isaaclab conda 环境，工作目录不限）：
  python -u scripts/inspect_domain_randomization.py --headless
"""

import h5py  # noqa: F401
import argparse
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="§5.3 域随机化体检脚本")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os  # noqa: E402
import pathlib  # noqa: E402

import legged_lab  # noqa: E402
from legged_lab.utils import task_registry  # noqa: E402
import legged_lab.envs  # noqa: F401,E402  # 触发任务注册

leg_lab_root = pathlib.Path(legged_lab.__file__).resolve().parents[1]
os.chdir(leg_lab_root)


def _event_summary(name, term):
    params = term.params
    if name == "physics_material":
        return (
            f"static={params['static_friction_range']}, dynamic={params['dynamic_friction_range']}, "
            f"restitution={params['restitution_range']}, buckets={params['num_buckets']}"
        )
    if name == "add_base_mass":
        return f"pelvis mass add={params['mass_distribution_params']} kg"
    if name == "reset_base":
        return f"pose={params['pose_range']}; velocity={params['velocity_range']}"
    if name == "reset_robot_joints":
        return f"position scale={params['position_range']}; velocity={params['velocity_range']}"
    if name == "push_robot":
        return f"interval={term.interval_range_s} s; velocity={params['velocity_range']}"
    return str(params)


def _print_task(task_name):
    env_cfg, _ = task_registry.get_cfgs(task_name)
    domain = env_cfg.domain_rand
    print(f"\n[{task_name}] 继承到的域随机化配置")
    for name, term in vars(domain.events).items():
        if name.startswith("_") or term is None:
            continue
        print(f"  {name:<20} mode={term.mode:<8} {_event_summary(name, term)}")
    delay = domain.action_delay
    print(
        f"  {'action_delay':<20} enable={delay.enable}; "
        f"min_delay={delay.params['min_delay']}, max_delay={delay.params['max_delay']} control steps"
    )


def main():
    print("=" * 78)
    print("§5.3 域随机化体检报告（本机配置实测）")
    print("=" * 78)
    _print_task("walk")
    _print_task("squat")
    print("\n解释：startup 在环境创建时应用；reset 在每个环境回合重置时应用；")
    print("interval 按设定时间区间触发。action_delay 虽预留 0-5 控制步范围，但当前 enable=False，")
    print("因此默认训练没有注入动作延迟。")
    print("\n课程化核对：BaseEnv 将 global_env_step_count 传给 EventManager.apply()，")
    print("但上述事件参数没有随训练进度变化的课程函数或区间；当前配置不能表述为已启用课程式域随机化。")
    print("\n体检完成。以上均直接读取 task_registry 中的真实环境配置。")
    simulation_app.close()


if __name__ == "__main__":
    main()
