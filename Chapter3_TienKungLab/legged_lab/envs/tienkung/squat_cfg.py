# 对应文档: §4.4 下蹲动作的奖励函数设计 - 蹲起任务配置
"""蹲起（squat）任务配置：继承 walk 环境配置，替换为蹲起专用奖励与高度指令。

三个配置类：
- SquatHeightCmdCfg      目标骨盆高度指令（[0.55, 0.95]m，每 4~6 s 重采，20% 强制站立）
- TienKungSquatCfg       环境配置（继承 TienKungWalkFlatEnvCfg，平地 + 零速度指令 + SquatRewardCfg）
- TienKungSquatAgentCfg  智能体配置（标准 PPO，不用 AMP；高度命令跟踪无需参考运动）
"""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

import legged_lab.mdp as mdp
from legged_lab.envs.tienkung.walk_cfg import TienKungWalkAgentCfg, TienKungWalkFlatEnvCfg
from legged_lab.mdp.commands import SquatHeightCmdCfg
from legged_lab.terrains import FLAT_TERRAINS_CFG


# 对应文档: §4.4 下蹲动作的奖励函数设计 - 蹲起奖励配置（五大类 22 项）
@configclass
class SquatRewardCfg:
    """蹲起奖励。核心思想：高斯型骨盆高度跟踪是绝对核心（weight=5.0），
    双脚接触/稳定与躯干竖直是第二优先级（|weight|=1~5），
    关节偏离、平滑与能效项权重递减，终止惩罚 -200 划定生存底线。"""

    # 一、核心任务奖励（引导蹲起行为）
    base_height_track = RewTerm(func=mdp.base_height_track, weight=5.0, params={"std": 0.1})
    feet_both_contact = RewTerm(
        func=mdp.feet_both_contact,
        weight=2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"), "threshold": 1.0},
    )
    feet_stable_contact = RewTerm(
        func=mdp.feet_stable_contact,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_roll.*"),
        },
    )

    # 二、姿态与稳定性惩罚
    body_orientation_l2 = RewTerm(
        func=mdp.body_orientation_l2,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},
        weight=-5.0,  # 比行走任务 -2.0 更严格
    )
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    feet_y_distance = RewTerm(func=mdp.feet_y_distance, weight=-2.0)
    feet_too_near = RewTerm(
        func=mdp.feet_too_near_humanoid,
        weight=-2.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["ankle_roll.*"]), "threshold": 0.2},
    )

    # 三、关节行为约束
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "hip_yaw_.*_joint",
                    "hip_roll_.*_joint",
                    "shoulder_pitch_.*_joint",
                    "elbow_pitch_.*_joint",
                ],
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.15,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["shoulder_roll_.*_joint", "shoulder_yaw_.*_joint"])},
    )
    joint_deviation_legs = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.02,  # 腿部 pitch 是蹲起的主要运动来源，约束故意放得很松
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    "hip_pitch_.*_joint",
                    "knee_pitch_.*_joint",
                    "ankle_pitch_.*_joint",
                    "ankle_roll_.*_joint",
                ],
            )
        },
    )
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-2.0)
    ankle_torque = RewTerm(func=mdp.ankle_torque, weight=-0.0005)
    ankle_action = RewTerm(func=mdp.ankle_action, weight=-0.001)

    # 四、运动平滑性惩罚
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    energy = RewTerm(func=mdp.energy, weight=-1e-3)

    # 五、安全与终止惩罚
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_sensor", body_names=["knee_pitch.*", "shoulder_roll.*", "elbow_pitch.*", "pelvis"]
            ),
            "threshold": 1.0,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.25,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_roll.*"),
        },
    )
    feet_force = RewTerm(
        func=mdp.body_force,
        weight=-3e-3,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "threshold": 500,
            "max_reward": 400,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=["ankle_roll.*"])},
    )
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-1.0)
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class TienKungSquatCfg(TienKungWalkFlatEnvCfg):
    """蹲起环境配置：平地 + 零速度指令 + 蹲起高度指令 + 蹲起奖励。"""

    reward = SquatRewardCfg()
    squat_height_cmd = SquatHeightCmdCfg(
        height_range=(0.55, 0.95),
        resampling_time_range=(4.0, 6.0),
        rel_standing_envs=0.2,
    )

    def __post_init__(self):
        super().__post_init__()
        # 本机网络受限：程序化平地，避免 Isaac Lab 默认 plane 联网下载云资产
        self.scene.terrain_type = "generator"
        self.scene.terrain_generator = FLAT_TERRAINS_CFG
        # 蹲起任务：速度指令全零，专注高度跟踪（继承 walk 的随机速度指令会与奖励冲突）
        self.commands.rel_standing_envs = 1.0
        self.commands.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.ranges.heading = (0.0, 0.0)
        self.commands.debug_vis = False  # 调试箭头需云资产，本机关闭
        # 出生高度取站姿上限 0.95 m，避免悬空摔落（3.3/3.4 验证过的坑）
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.95)


@configclass
class TienKungSquatAgentCfg(TienKungWalkAgentCfg):
    """蹲起智能体配置：标准 PPO（无 AMP 参考运动）。"""

    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=1.0,  # §5.1：蹲起无 AMP 引导，初始探索强度保持默认 1.0
        noise_std_type="scalar",
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",  # 标准 PPO，不用 AMP
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,  # §5.1：蹲起 0.01（行走 0.005），无 AMP 需要更强探索
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
    )
    runner_class_name = "OnPolicyRunner"
    experiment_name = "squat"
    run_name = "PPO_Squat"

    def __post_init__(self):
        super().__post_init__()
        # 彻底移除 AMP 相关配置
        self.amp_reward_coef = None
        self.amp_motion_files = []
        self.amp_num_preload_transitions = 0
        self.runner_class_name = "OnPolicyRunner"  # configclass 会以父类值覆盖类属性，须在此显式指定
