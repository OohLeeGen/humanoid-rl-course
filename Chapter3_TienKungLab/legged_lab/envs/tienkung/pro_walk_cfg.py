# -*- coding: utf-8 -*-
"""天工 2 Pro 的最小可用行走配置。

该配置明确选择 Pro 的 20 个训练关节：双腿 12 个 + 双臂肩/肘俯仰 8 个。
腰部、头部、elbow_yaw 和 wrist 虽然在 Pro URDF 中是可动关节，但为了复用
现有 TienKungEnv 的 20 维观测、奖励和 AMP 数据接口，暂不加入训练动作。
"""
from isaaclab.utils import configclass
from legged_lab.assets.tiangong2pro_urdf import TIANGONG2PRO_CFG
from legged_lab.envs.tienkung.walk_cfg import TienKungWalkFlatEnvCfg, TienKungWalkAgentCfg


@configclass
class TienKungProWalkEnvCfg(TienKungWalkFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = TIANGONG2PRO_CFG
        self.scene.robot.init_state.pos = (0.0, 0.0, 1.0)
        self.scene.height_scanner.enable_height_scan = False
        self.scene.depth_camera.enable_depth_camera = False
        self.scene.lidar.enable_lidar = False
        self.commands.debug_vis = False


@configclass
class TienKungProWalkAgentCfg(TienKungWalkAgentCfg):
    experiment_name = "pro_walk"
    run_name = "ProWalk"

