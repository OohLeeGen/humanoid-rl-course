"""Official DirectRLEnv lifecycle shared by training, evaluation and playback."""
import gymnasium as gym
import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from .env import TrackingState, JOINT_OFFSET
from .kinematics import TienkungKinematics
from .mdp import MDP, NUM_J, goal_dim
from .motion import MotionLib, CONTROL_DT
from .robot import default_joint_pos_list, get_tg2_cfg
from .supermimic_env_cfg import SuperMimicEnvCfg


class SuperMimicEnv(DirectRLEnv):
    cfg: SuperMimicEnvCfg

    def __init__(self, cfg, render_mode=None, motion=None, mdp=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if abs(self.step_dt - CONTROL_DT) > 1e-8:
            raise ValueError("Policy and motion clocks disagree")
        if motion is None:
            kin = TienkungKinematics(self.device)
            motion = MotionLib.from_dir(cfg.motion_dir, kin, self.device)
            pose = torch.tensor(default_joint_pos_list(), device=self.device)
            mdp = MDP(kin, motion, pose)
        if mdp is None or mdp.motion is not motion:
            raise ValueError("MotionLib and MDP must share the same frames")
        self.tracking = TrackingState(self, motion, mdp)
        self._inside_step = False

    def _configure_gym_env_spaces(self):
        super()._configure_gym_env_spaces()
        self.single_observation_space["goal"] = gym.spaces.Box(
            -np.inf, np.inf, (goal_dim(self.cfg.goal_frames),), dtype=np.float32)
        self.observation_space = gym.vector.utils.batch_space(
            self.single_observation_space, self.num_envs)

    def _setup_scene(self):
        self.robot = Articulation(get_tg2_cfg())
        floor = sim_utils.CuboidCfg(
            size=(1024.0, 1024.0, 0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=self.cfg.sim.physics_material,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.24, 0.26, 0.3)))
        floor.func("/World/ground", floor, translation=(0., 0., -0.1))
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot

    def _pre_physics_step(self, actions):
        t = self.tracking
        if actions.shape != (self.num_envs, NUM_J) or not torch.isfinite(actions).all():
            raise ValueError("Invalid joint action")
        self._inside_step = True
        self._before = (t.state(), t.f.clone(), t.xi.clone(),
                        t.a_prev.clone(), t.ep_step.clone())
        self.actions = actions.clamp(-20., 20.)
        self._target = t.default_q + t.xi[:, JOINT_OFFSET] + t.alpha * self.actions

    def _apply_action(self):
        self.robot.set_joint_position_target(self._target, joint_ids=self.tracking.joint_ids)

    def _get_dones(self):
        out = self.tracking.finish_step(self.actions, *self._before)
        self.extras = {"transition": out}
        return out["term"], out["timeout"]

    def _get_rewards(self):
        return self.extras["transition"]["r"]

    def _reset_idx(self, env_ids):
        # Evaluation consumes each clip once. Keep the last sample until
        # the scorer reads it, and let the scorer mask completed rows.
        if self.cfg.eval_mode and self._inside_step:
            return
        super()._reset_idx(env_ids)
        t = self.tracking
        t.done_eval[env_ids] = False
        t.failed_eval[env_ids] = False
        frames = t.motion.clip_start[env_ids] if self.cfg.eval_mode else None
        t.reset(env_ids, frames)

    def _get_observations(self):
        self._inside_step = False
        t = self.tracking
        s = t.state()
        return {"policy": t.mdp.obs(s, t.a_prev, t.xi, t.f),
                "goal": t.mdp.policy_goal(s, t.f, self.cfg.goal_frames)}
