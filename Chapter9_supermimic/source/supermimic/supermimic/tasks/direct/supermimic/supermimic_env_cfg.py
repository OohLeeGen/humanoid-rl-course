"""One control tick spans four PhysX substeps."""
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from supermimic.paths import CORRECTED_MOTIONS
from .env import PHYSICS_SUBSTEPS, make_sim
from .mdp import NUM_J, OBS_DIM


@configclass
class SuperMimicEnvCfg(DirectRLEnvCfg):
    decimation = PHYSICS_SUBSTEPS
    episode_length_s = 10.0
    action_space = NUM_J
    observation_space = OBS_DIM
    state_space = 0
    sim = make_sim("cuda:0", None)
    scene = InteractiveSceneCfg(num_envs=4096, env_spacing=0.0, replicate_physics=True)
    motion_dir: str = str(CORRECTED_MOTIONS)
    goal_frames: int = 10
    gamma: float = 0.99
    eval_mode: bool = False
    seed: int = 0
