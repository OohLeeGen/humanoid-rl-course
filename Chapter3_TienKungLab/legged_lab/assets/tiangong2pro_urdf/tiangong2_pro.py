# -*- coding: utf-8 -*-
"""天工 2 Pro 的 Isaac Lab 资产配置。

该配置使用转换脚本生成的 `tiangong2.0_pro.usd` 训练子集：腰部、头部、
elbow_yaw 和 wrist 关节在训练 URDF 中冻结，因此最终保留 20 个可控 DOF，
与现有 TienKungEnv 的观测、AMP 数据和奖励接口一致。原始完整 URDF 仍保留。
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from legged_lab.assets import ISAAC_ASSET_DIR

TIANGONG2PRO_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAAC_ASSET_DIR}/tiangong2pro_urdf/usd_standalone2/tiangong2.0_pro.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0),
        joint_pos={
            "hip_roll_.*_joint": 0.0,
            "hip_pitch_.*_joint": -0.5,
            "hip_yaw_.*_joint": 0.0,
            "knee_pitch_.*_joint": 1.0,
            "ankle_pitch_.*_joint": -0.5,
            "ankle_roll_.*_joint": 0.0,
            "shoulder_pitch_.*_joint": 0.0,
            "shoulder_roll_l_joint": 0.1,
            "shoulder_roll_r_joint": -0.1,
            "shoulder_yaw_.*_joint": 0.0,
            "elbow_pitch_.*_joint": -0.3,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["hip_roll_.*_joint", "hip_pitch_.*_joint", "hip_yaw_.*_joint", "knee_pitch_.*_joint"],
            effort_limit_sim={"hip_roll_.*_joint": 235, "hip_pitch_.*_joint": 330, "hip_yaw_.*_joint": 235, "knee_pitch_.*_joint": 330},
            velocity_limit_sim={"hip_roll_.*_joint": 16.76, "hip_pitch_.*_joint": 15.71, "hip_yaw_.*_joint": 16.76, "knee_pitch_.*_joint": 15.71},
            stiffness={"hip_roll_.*_joint": 700, "hip_pitch_.*_joint": 700, "hip_yaw_.*_joint": 500, "knee_pitch_.*_joint": 700},
            damping={"hip_roll_.*_joint": 20, "hip_pitch_.*_joint": 20, "hip_yaw_.*_joint": 15, "knee_pitch_.*_joint": 10},
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=["ankle_pitch_.*_joint", "ankle_roll_.*_joint"],
            effort_limit_sim={"ankle_pitch_.*_joint": 55, "ankle_roll_.*_joint": 55},
            velocity_limit_sim={"ankle_pitch_.*_joint": 14.14, "ankle_roll_.*_joint": 14.14},
            stiffness={"ankle_pitch_.*_joint": 30, "ankle_roll_.*_joint": 15},
            damping={"ankle_pitch_.*_joint": 1.25, "ankle_roll_.*_joint": 1.25},
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pitch_.*_joint", "shoulder_roll_.*_joint", "shoulder_yaw_.*_joint", "elbow_pitch_.*_joint"],
            effort_limit_sim={".*": 52.5},
            velocity_limit_sim={".*": 14.1},
            stiffness={
                "shoulder_pitch_.*_joint": 60,
                "shoulder_roll_.*_joint": 20,
                "shoulder_yaw_.*_joint": 10,
                "elbow_pitch_.*_joint": 10,
            },
            damping={
                "shoulder_pitch_.*_joint": 3,
                "shoulder_roll_.*_joint": 1.5,
                "shoulder_yaw_.*_joint": 1.0,
                "elbow_pitch_.*_joint": 1.0,
            },
        ),
    },
)
