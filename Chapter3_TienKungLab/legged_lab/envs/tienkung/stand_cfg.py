# 对应文档: §3.3.1 任务配置 - 站立任务（继承 walk 配置并覆盖）
"""站立任务配置：以 walk 任务为模板，通过"继承 + 覆盖"改造成站立任务。

三个配置类：
- StandRewardCfg          站立专用奖励（正向奖励主导 + 惩罚兜底，见下方说明）
- TienKungStandCfg        环境配置（继承 TienKungWalkFlatEnvCfg，平地 + 零速度指令）
- TienKungStandAgentCfg   智能体/算法配置（继承 TienKungWalkAgentCfg，
                          更小的网络、标准 PPO、彻底移除 AMP）

奖励设计教训（2026-08-17 复验）：纯惩罚 + 微弱生存奖励会让智能体学会
"快速倒下止损"（回合长度平台在 ~17 步）。站立每一步都在累积惩罚，而倒地只需
一次性支付终止惩罚，"早死"反而总收益更高。修复方向：让"站得好"本身有明确的
正向收益（高斯高度/竖直/双脚稳定接触 + 生存奖励），站立的累计收益才能压倒倒地。
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg

from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

import torch

import legged_lab.mdp as mdp
from legged_lab.envs.tienkung.walk_cfg import TienKungWalkFlatEnvCfg, TienKungWalkAgentCfg
from legged_lab.terrains import FLAT_TERRAINS_CFG


# 对应文档: §3.4.2 智能体短期训练测试 - 生存奖励
def stand_alive(env) -> torch.Tensor:
    """生存奖励：本步未终止（reset_buf 为假）时返回 1，否则返回 0。"""
    return (~env.reset_buf).float()


# 对应文档: §3.3.1 任务配置 - 站立正向奖励（高斯型）
def stand_height_exp(env, target_height: float, std: float) -> torch.Tensor:
    """高斯骨盆高度奖励：骨盆越接近目标站立高度，奖励越接近 1（偏离按高斯衰减）。"""
    asset = env.scene["robot"]
    err = torch.square(asset.data.root_pos_w[:, 2] - target_height)
    return torch.exp(-err / std**2)


def stand_upright_exp(env, std: float) -> torch.Tensor:
    """高斯躯干竖直奖励：机身越水平（投影重力 xy 分量越小），奖励越接近 1。"""
    return torch.exp(-mdp.flat_orientation_l2(env) / std**2)


@configclass
class StandRewardCfg:
    """站立奖励（v2）。核心思想：站得好有明确的正向收益（高度/竖直/双脚稳定），
    惩罚项负责抑制移动与晃动，终止惩罚划定生存底线。

    注意：奖励配置类必须使用 @configclass 装饰（与 walk 任务的 LiteRewardCfg 一致），
    否则 RewardManager 在实例 __dict__ 中找不到任何奖励项，奖励恒为 0，训练无梯度信号。"""

    # 一、正向奖励：站得好才拿得到（修复"快速倒下止损"的关键）
    height_track = RewTerm(func=stand_height_exp, weight=3.0, params={"target_height": 0.9, "std": 0.1})
    upright = RewTerm(func=stand_upright_exp, weight=2.0, params={"std": 0.3})
    feet_stable = RewTerm(
        func=mdp.feet_stable_contact,
        weight=1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_sensor", body_names="ankle_roll.*"),
            "asset_cfg": SceneEntityCfg("robot", body_names="ankle_roll.*"),
        },
    )
    alive = RewTerm(func=stand_alive, weight=1.0)
    # 二、惩罚任何移动（保持文档设计骨架）
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)        # 惩罚 z 轴方向的移动
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-2.0)      # 惩罚旋转
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-5.0)  # 保持基座水平
    joint_deviation = RewTerm(func=mdp.joint_deviation_l1, weight=-0.2)  # 保持在默认位置附近（20 关节 L1，原 -1.0 过狠）
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)   # 动作变化别太猛
    energy = RewTerm(func=mdp.energy, weight=-1e-3)                   # 惩罚多余动作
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
    # 三、终止惩罚：划定生存底线
    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)


@configclass
class TienKungStandCfg(TienKungWalkFlatEnvCfg):
    """站立环境配置：继承 walk 的全部环境设置，替换奖励函数 + 平地 + 修正出生高度。"""

    reward = StandRewardCfg()

    def __post_init__(self):
        super().__post_init__()
        # 5.1 适配：指令调试箭头需联网下载资产，本机网络受限，关闭调试可视化
        self.commands.debug_vis = False
        # 站立任务：全部环境强制零速度指令（否则会继承 walk 的随机速度指令，
        # 与"惩罚一切移动"的奖励设计互相矛盾，且 joint_deviation 项的零指令门控永不生效）
        self.commands.rel_standing_envs = 1.0
        self.commands.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.ranges.heading = (0.0, 0.0)
        # 程序化平地：砾石地形起伏会让机器人在出生点失衡（walk_short/4.4 验证结论），
        # 且避免 Isaac Lab 默认 plane 联网下载云资产
        self.scene.terrain_type = "generator"
        self.scene.terrain_generator = FLAT_TERRAINS_CFG
        # 出生高度 1.0 → 0.9 m：原高度双脚悬空，每次重置都先摔落一次（3.4 复验发现的坑）
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.9)


@configclass
class TienKungStandAgentCfg(TienKungWalkAgentCfg):
    """站立智能体配置：更小的策略网络 + 标准 PPO（walk 任务使用 AMP-PPO）。"""

    policy = RslRlPpoActorCriticCfg(
        class_name="ActorCritic",
        init_noise_std=0.5,   # 站立是稳定化任务，σ=1.0 的剧烈抖动超出踝关节稳定能力（walk_short 用 0.4）
        noise_std_type="scalar",
        actor_hidden_dims=[256, 128, 64],   # ← 比 walk 的 [512, 256, 128] 更小
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",                    # ← 标准 PPO，不用 AMP
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,                   # §5.1 口径：无 AMP 引导的任务用 0.01（squat 同）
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
    runner_class_name = "OnPolicyRunner"     # ← walk 用 AmpOnPolicyRunner
    experiment_name = "stand"
    run_name = "PPO_Stand"

    def __post_init__(self):
        super().__post_init__()
        # 彻底移除 AMP 相关配置
        self.amp_reward_coef = None
        self.amp_motion_files = []
        self.amp_num_preload_transitions = 0
        self.runner_class_name = "OnPolicyRunner"  # configclass 会以父类值覆盖类属性，须在此显式指定
