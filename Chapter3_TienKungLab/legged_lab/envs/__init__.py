# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from legged_lab.envs.base.base_env import BaseEnv
from legged_lab.envs.base.base_env_config import BaseAgentCfg, BaseEnvCfg
from legged_lab.envs.walker_tienkung.run_cfg import TienKungRunAgentCfg, TienKungRunFlatEnvCfg
from legged_lab.envs.walker_tienkung.run_with_sensor_cfg import (
    TienKungRunWithSensorAgentCfg,
    TienKungRunWithSensorFlatEnvCfg,
)
from legged_lab.envs.walker_tienkung.tienkung_env import TienKungEnv
from legged_lab.envs.walker_tienkung.walk_cfg import (
    TienKungWalkAgentCfg,
    TienKungWalkFlatEnvCfg,
)
from legged_lab.envs.walker_tienkung.walk_with_sensor_cfg import (
    TienKungWalkWithSensorAgentCfg,
    TienKungWalkWithSensorFlatEnvCfg,
)
from legged_lab.utils.task_registry import task_registry
# 对应文档: §3.3.2 任务注册 - 站立任务
from legged_lab.envs.tienkung.stand_cfg import TienKungStandAgentCfg, TienKungStandCfg
# 对应文档: §4.4 下蹲动作的奖励函数设计 - 蹲起任务注册
from legged_lab.envs.tienkung.squat_cfg import TienKungSquatAgentCfg, TienKungSquatCfg
from legged_lab.envs.tienkung.pro_walk_cfg import TienKungProWalkAgentCfg, TienKungProWalkEnvCfg
# 对应文档: §3.4.1 环境逻辑测试 - walk_short 任务变体（平地 + 修正出生高度）
from legged_lab.terrains.terrain_generator_cfg import FLAT_TERRAINS_CFG

task_registry.register("walk", TienKungEnv, TienKungWalkFlatEnvCfg(), TienKungWalkAgentCfg())
task_registry.register("run", TienKungEnv, TienKungRunFlatEnvCfg(), TienKungRunAgentCfg())
task_registry.register(
    "walk_with_sensor", TienKungEnv, TienKungWalkWithSensorFlatEnvCfg(), TienKungWalkWithSensorAgentCfg()
)
task_registry.register(
    "run_with_sensor", TienKungEnv, TienKungRunWithSensorFlatEnvCfg(), TienKungRunWithSensorAgentCfg()
)
task_registry.register("stand", TienKungEnv, TienKungStandCfg(), TienKungStandAgentCfg())
task_registry.register("squat", TienKungEnv, TienKungSquatCfg(), TienKungSquatAgentCfg())
task_registry.register("pro_walk", TienKungEnv, TienKungProWalkEnvCfg(), TienKungProWalkAgentCfg())

# walk_short：逻辑测试与短期训练的专用变体。
# 与 walk 的唯一区别：① 平地（砾石地形起伏会让机器人在出生点失衡，笔记本级 GPU
# 在几百次迭代内难以观察到学习趋势）；② 出生高度修正为 0.9 m（原 1.0 m 时双脚悬空，
# 每次重置都先摔落一次）。其余配置（奖励/网络/AMP）与 walk 完全一致。
_walk_short_cfg = TienKungWalkFlatEnvCfg()
_walk_short_cfg.scene.terrain_type = "generator"
_walk_short_cfg.scene.terrain_generator = FLAT_TERRAINS_CFG
_walk_short_cfg.scene.robot.init_state.pos = (0.0, 0.0, 0.9)
_walk_short_agent = TienKungWalkAgentCfg()
_walk_short_agent.run_name = "WalkShort"
# ③ 初始探索噪声从 1.0 降到 0.4：笔记本级 GPU 环境数少，σ≈1 的强抖动让
# 机器人无法形成接近专家动作的 rollout，AMP 的模仿梯度无从发挥作用；
# 降低噪声后机器人能在早期生存更久，运动模仿信号才能引导出走路。
_walk_short_agent.policy.init_noise_std = 0.4
task_registry.register("walk_short", TienKungEnv, _walk_short_cfg, _walk_short_agent)
