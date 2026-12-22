"""Validate asset loading and a PhysX control step without running the learner."""

import argparse
import sys

import _project
from isaaclab.app import AppLauncher
from supermimic.tasks.direct.supermimic import TASK_ID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    env = None
    try:
        import gymnasium as gym
        import torch
        from isaaclab.envs import DirectRLEnv
        from supermimic.tasks.direct.supermimic.supermimic_env_cfg import SuperMimicEnvCfg

        cfg = SuperMimicEnvCfg()
        cfg.sim.device = args.device
        cfg.scene.num_envs = 2
        env = gym.make(TASK_ID, cfg=cfg)
        assert isinstance(env.unwrapped, DirectRLEnv)
        obs, _ = env.reset(seed=cfg.seed)
        assert obs["policy"].shape == (2, 102)
        assert obs["goal"].shape == (2, 753)
        t = env.unwrapped.tracking
        t.ep_step[0] = t.max_episode_steps - 1
        before = t.f.clone()
        _, rewards, _, timeout, info = env.step(torch.zeros((2, 30), device=args.device))
        tr = info["transition"]
        assert torch.isfinite(rewards).all() and torch.isfinite(tr["s1"]).all()
        assert bool(timeout[0]) and t.ep_step[0] == 0 and tr["ep_step"][0] == 499
        assert torch.equal(tr["f"], before) and tr["s1"].shape == (2, 73)
        assert t.first_physics_alignment["first_physics_alignment_passed"]
        print("DIRECT_CHECK", obs["policy"].shape, obs["goal"].shape, tr["s1"].shape,
              "dt", env.unwrapped.step_dt, "autoreset", bool(timeout[0]), flush=True)
        assert len(env.unwrapped.tracking.motion.names) == 40
        print("SUPERMIMIC_ANCHOR_PREFLIGHT_PASS", flush=True)
    finally:
        if env is not None:
            env.close()
        else:
            from isaaclab.sim import SimulationContext

            SimulationContext.clear_instance()
        if sys.exc_info()[0] is None:
            app.close()


if __name__ == "__main__":
    main()
