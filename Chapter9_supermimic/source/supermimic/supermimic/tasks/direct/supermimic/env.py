"""Batched Isaac Lab / PhysX adapter for the reference motion-tracking MDP.

The simulator advances four 5 ms PhysX steps for each 20 ms control transition.
The wrapper owns reset sampling and transition labeling; AppLauncher lifetime is
owned by the executable that constructs the Direct task.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation

from .mdp import MAX_STEP_REWARD, MDP, NUM_J, XI_DIM, flatten_state
from .motion import CONTROL_DT, MotionLib
from .robot import (
    JOINT_NAMES,
    SPEC,
    TRACKED_BODIES,
    action_scale,
    joint_indices_in_articulation,
)
from .rotations import mat_to_quat, quat_to_mat, so3_exp

PHYSICS_SUBSTEPS = 4
PHYSICS_DT = CONTROL_DT / PHYSICS_SUBSTEPS
JOINT_OFFSET = slice(1, 1 + NUM_J)
BODY_COM_OFFSET = slice(1 + NUM_J, XI_DIM)


def make_sim(device: str, args) -> sim_utils.SimulationCfg:
    """Build the PhysX config for a 50 Hz controller and 200 Hz physics loop."""
    del args  # AppLauncher owns application flags; this adapter needs no extra sim options.
    return sim_utils.SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=PHYSICS_SUBSTEPS,
        device=device,
        physx=sim_utils.PhysxCfg(
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**20,
        ),
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
            friction_combine_mode="multiply",
        ),
    )


def _uniform(shape, low: float, high: float, *, device: torch.device) -> torch.Tensor:
    return torch.empty(shape, device=device).uniform_(low, high)


def _root_pose_velocity(robot: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
    """Read root pose and velocity across Isaac Lab 2.x data naming variants."""
    data = robot.data
    pose = getattr(data, "root_link_pose_w", None)
    velocity = getattr(data, "root_link_vel_w", None)
    if pose is not None and velocity is not None:
        return pose, velocity
    state = getattr(data, "root_link_state_w", None)
    if state is None:
        raise AttributeError("Articulation data has no root link pose/velocity state")
    return state[..., :7], state[..., 7:13]


def _body_state(robot: Articulation) -> torch.Tensor:
    """Return body link state as position, wxyz quaternion, linear and angular velocity."""
    data = robot.data
    state = getattr(data, "body_link_state_w", None)
    if state is not None:
        return state
    pose = getattr(data, "body_link_pose_w", None)
    velocity = getattr(data, "body_link_vel_w", None)
    if pose is None or velocity is None:
        raise AttributeError("Articulation data has no body link pose/velocity state")
    return torch.cat((pose, velocity), dim=-1)


def _cpu_indices(env_ids: torch.Tensor) -> torch.Tensor:
    # PhysX tensor views in Isaac Lab 2.x take CPU indices even on CUDA.
    return env_ids.detach().to(device="cpu", dtype=torch.long)


class TrackingState:
    """Per-environment state and the transition view used by the learner."""

    def __init__(self, direct, motion, mdp):
        self.direct = direct
        self.sim, self.scene, self.robot = direct.sim, direct.scene, direct.robot
        num_envs, gamma = direct.num_envs, direct.cfg.gamma
        eval_mode = direct.cfg.eval_mode
        reset_noise = not eval_mode
        max_episode_steps = direct.max_episode_length
        self.device = torch.device(direct.device)

        self.joint_ids = torch.tensor(
            joint_indices_in_articulation(self.robot.joint_names), device=self.device, dtype=torch.long
        )
        if self.robot.num_joints != NUM_J:
            raise ValueError(f"Expected {NUM_J} Tienkung2Pro joints, got {self.robot.num_joints}")
        self.body_ids = torch.tensor(
            [self.robot.body_names.index(name) for name in TRACKED_BODIES], device=self.device, dtype=torch.long
        )
        com_body_name = SPEC.get("com_randomization_body")
        if com_body_name is None:
            com_body_name = "waist_yaw_link" if "waist_yaw_link" in self.robot.body_names else SPEC["root_body"]
        self.com_body_name = com_body_name
        self.com_body_id = self.robot.body_names.index(com_body_name)
        self.N = num_envs
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = bool(eval_mode)
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = bool(reset_noise and not eval_mode)

        self.default_q = self.robot.data.default_joint_pos[0, self.joint_ids].clone()
        self.alpha = torch.tensor([action_scale(name) for name in JOINT_NAMES], device=self.device)

        # Simulation context xi = [friction, episode joint offsets (NUM_J), COM-body offset (3)].
        self.xi = torch.zeros((self.N, XI_DIM), device=self.device)
        if self.eval_mode:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0] = _uniform((self.N,), 0.3, 1.2, device=self.device)
            self.xi[:, BODY_COM_OFFSET] = torch.stack(
                (
                    _uniform((self.N,), -0.025, 0.025, device=self.device),
                    _uniform((self.N,), -0.05, 0.05, device=self.device),
                    _uniform((self.N,), -0.05, 0.05, device=self.device),
                ),
                dim=-1,
            )

        self._setup_physx_randomization()

        # Per-environment episode state and return-based bin sampler.
        self.f = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.a_prev = torch.zeros((self.N, NUM_J), device=self.device)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=self.device)
        self.ep_disc_ret = torch.zeros(self.N, device=self.device)
        self.ep_ret = torch.zeros(self.N, device=self.device)
        if not 0.0 < gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {gamma}")
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=self.device)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=self.device)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        # PhysX can defer the link-velocity correction for a randomized COM
        # until its first simulation step. Keep that first post-physics readback
        # so the executable can record and validate it separately from startup.
        self.first_physics_alignment: dict[str, object] | None = None
        self.on_first_physics_alignment = None
        # DirectRLEnv.reset initializes state once the task has been created.

    def _setup_physx_randomization(self) -> None:
        """Cache nominal articulation properties and install startup friction/COM samples."""
        view = self.robot.root_physx_view
        self.nominal_material = view.get_material_properties().clone()
        self.nominal_com = view.get_coms().clone()

        if not self.eval_mode:
            env_ids = torch.arange(self.N, device=self.device)
            com = self.nominal_com.clone()
            com[_cpu_indices(env_ids), self.com_body_id, :3] += self.xi[:, BODY_COM_OFFSET].to("cpu")
            view.set_coms(com, _cpu_indices(env_ids))
        self._apply_friction(torch.arange(self.N, device=self.device))

    def _apply_friction(self, env_ids: torch.Tensor) -> None:
        properties = self.nominal_material.clone()
        ids_cpu = _cpu_indices(env_ids)
        mu_cpu = self.xi[env_ids, 0].detach().to("cpu")
        properties[ids_cpu, :, 0] = mu_cpu[:, None]
        properties[ids_cpu, :, 1] = mu_cpu[:, None]
        properties[ids_cpu, :, 2] = 0.0
        self.robot.root_physx_view.set_material_properties(properties, ids_cpu)

    # ------------------------------------------------------------------ state
    def state(self):
        pose, velocity = _root_pose_velocity(self.robot)
        origins = self.scene.env_origins
        p = pose[:, :3].clone() - origins
        quat = pose[:, 3:7].clone()  # Isaac Lab / PhysX tensor convention is wxyz.
        R = quat_to_mat(quat)
        d = self.robot.data
        q = d.joint_pos[:, self.joint_ids].clone()
        qd = d.joint_vel[:, self.joint_ids].clone()
        return (p, R, velocity[:, :3].clone(), velocity[:, 3:6].clone(), q, qd)

    # ------------------------------------------------------------------ reset sampling
    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        motion = self.motion
        soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / motion.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = motion.bin_start[bins]
        end = torch.minimum(start + 50, motion.clip_end[motion.bin_clip[bins]])
        frames = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return frames, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).flatten()
        if env_ids.numel() == 0:
            return
        n = env_ids.numel()
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            frames = torch.as_tensor(frames, device=self.device, dtype=torch.long).flatten()
            if frames.numel() != n:
                raise ValueError("frames and env_ids must have the same length")
            bins = self.motion.frame_bin[frames]

        # Clear articulation-side episode buffers before writing a reference state.
        self.robot.reset(env_ids)
        p, R, v, w, q, qd = (value.clone() for value in self.motion.ref_state(frames))
        if self.reset_noise:
            p += torch.stack(
                (
                    _uniform((n,), -0.05, 0.05, device=self.device),
                    _uniform((n,), -0.05, 0.05, device=self.device),
                    _uniform((n,), -0.01, 0.01, device=self.device),
                ),
                dim=-1,
            )
            R = so3_exp(
                torch.stack(
                    (
                        _uniform((n,), -0.1, 0.1, device=self.device),
                        _uniform((n,), -0.1, 0.1, device=self.device),
                        _uniform((n,), -0.2, 0.2, device=self.device),
                    ),
                    dim=-1,
                )
            ) @ R
            v += torch.stack(
                (
                    _uniform((n,), -0.5, 0.5, device=self.device),
                    _uniform((n,), -0.5, 0.5, device=self.device),
                    _uniform((n,), -0.2, 0.2, device=self.device),
                ),
                dim=-1,
            )
            w += torch.stack(
                (
                    _uniform((n,), -0.52, 0.52, device=self.device),
                    _uniform((n,), -0.52, 0.52, device=self.device),
                    _uniform((n,), -0.78, 0.78, device=self.device),
                ),
                dim=-1,
            )
            q += _uniform(q.shape, -0.1, 0.1, device=self.device)
        q = torch.maximum(torch.minimum(q, self.mdp.kin.q_hi), self.mdp.kin.q_lo)

        quat = mat_to_quat(R)  # wxyz, matching Isaac Lab's root pose API.
        pose = torch.cat((p + self.scene.env_origins[env_ids], quat), dim=-1)
        self.robot.write_root_link_pose_to_sim(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(root_velocity=torch.cat((v, w), dim=-1), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, qd, joint_ids=self.joint_ids, env_ids=env_ids)
        self.robot.set_joint_position_target(q, joint_ids=self.joint_ids, env_ids=env_ids)

        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.direct.episode_length_buf[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if not self.eval_mode:
            self.xi[env_ids, JOINT_OFFSET] = _uniform((n, NUM_J), -0.01, 0.01, device=self.device)
        self.scene.write_data_to_sim()
        self.refresh()

    def refresh(self) -> None:
        """Update articulation readback after explicit state writes, without stepping time."""
        if self.sim is not None and hasattr(self.sim, "forward"):
            self.sim.forward()
        self.scene.update(0.0)

    # ------------------------------------------------------------------ step
    def step(self, a):
        _, _, _, _, extras = self.direct.step(a)
        return extras["transition"]

    def finish_step(self, a, S, f, xi, a_prev, ep_step):
        S1 = self.state()
        if self.first_physics_alignment is None:
            # Startup readback can precede PhysX's COM-velocity correction after
            # set_coms(). Validate the first actual physics readback before it is
            # used for rewards, transition labels, or autoreset.
            alignment = self.alignment_report()
            self.first_physics_alignment = alignment
            alignment_errors = {
                key: float(alignment[key])
                for key in (
                    "fk_pose_position_max_abs_error",
                    "fk_pose_rotation_max_abs_error",
                    "fk_linear_velocity_max_abs_error",
                    "fk_angular_velocity_max_abs_error",
                )
            }
            failed = {
                key: value
                for key, value in alignment_errors.items()
                if not math.isfinite(value) or value >= 1e-3
            }
            alignment["first_physics_alignment_tolerance"] = 1e-3
            alignment["first_physics_alignment_passed"] = not failed
            alignment["first_physics_alignment_failures"] = failed
            callback = self.on_first_physics_alignment
            if callable(callback):
                callback(alignment)
            if failed:
                raise RuntimeError(
                    "First post-physics FK alignment failed (tolerance 1e-3): "
                    f"{failed}; full report is available as first_physics_alignment"
                )
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S),
            "a": a.clone(),
            "a_prev": a_prev,
            "f": f,
            "s1": flatten_state(S1),
            "r": r,
            "term": term,
            "done": done,
            "timeout": timeout,
            "ep_step": ep_step,
            "xi": xi,
            "terms": terms,
        }

        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out

        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            T = self.ep_step[done_ids].float()
            bootstrap = torch.where(
                term[done_ids],
                0.0,
                (self.gamma**T) * (self.ep_ret[done_ids] / T) / (1 - self.gamma),
            )
            G = self.ep_disc_ret[done_ids] + bootstrap
            bins = self.start_bin[done_ids]
            ids, inverse, count = torch.unique(bins, return_inverse=True, return_counts=True)
            sums = G.new_zeros(ids.shape).scatter_add_(0, inverse, G)
            self.bin_G[ids] = 0.8 * self.bin_G[ids] + 0.2 * (sums / count)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[done_ids] / (T * MAX_STEP_REWARD)
        return out

    # ------------------------------------------------------------------ checkpoint helpers
    def sampler_state_dict(self) -> dict[str, torch.Tensor]:
        return {"bin_G": self.bin_G.detach().clone(), "bin_w_avg": self.bin_w_avg.detach().clone()}

    def load_sampler_state_dict(self, state: dict) -> None:
        for key in ("bin_G", "bin_w_avg"):
            if key not in state:
                raise KeyError(f"Sampler checkpoint is missing {key!r}")
            value = torch.as_tensor(state[key], device=self.device, dtype=self.bin_G.dtype)
            expected = self.bin_G.shape
            if value.shape != expected:
                raise ValueError(f"Sampler state {key} has shape {tuple(value.shape)}, expected {tuple(expected)}")
            getattr(self, key).copy_(value)

    def checkpoint_env_state(self) -> dict[str, torch.Tensor]:
        """Persist randomized context and return sampler state for exact resume metadata."""
        return {"xi": self.xi.detach().clone(), **self.sampler_state_dict()}

    def load_checkpoint_env_state(self, state: dict) -> None:
        if "xi" in state:
            value = torch.as_tensor(state["xi"], device=self.device, dtype=self.xi.dtype)
            if value.shape != self.xi.shape:
                raise ValueError(f"xi has shape {tuple(value.shape)}, expected {tuple(self.xi.shape)}")
            self.xi.copy_(value)
            env_ids = torch.arange(self.N, device=self.device)
            self._apply_friction(env_ids)
            com = self.nominal_com.clone()
            com[_cpu_indices(env_ids), self.com_body_id, :3] += self.xi[:, BODY_COM_OFFSET].detach().to("cpu")
            self.robot.root_physx_view.set_coms(com, _cpu_indices(env_ids))
        if "bin_G" in state or "bin_w_avg" in state:
            self.load_sampler_state_dict(state)

    # ------------------------------------------------------------------ alignment diagnostics
    def alignment_report(self) -> dict:
        """Report live PhysX properties and FK agreement for the current sampled states."""
        report: dict[str, object] = {
            "num_envs": self.N,
            "com_randomization_body": self.com_body_name,
            "physics_dt": PHYSICS_DT,
            "control_dt": CONTROL_DT,
            "physics_substeps": PHYSICS_SUBSTEPS,
            "self_collisions": False,
        }

        material = self.robot.root_physx_view.get_material_properties().detach().float().cpu()
        expected_mu = self.xi[:, 0].detach().float().cpu()
        if material.numel():
            actual_mu = material[..., :2]
            report["friction_actual_mean"] = float(actual_mu.mean())
            report["friction_actual_min"] = float(actual_mu.min())
            report["friction_actual_max"] = float(actual_mu.max())
            report["friction_expected_mean"] = float(expected_mu.mean())
            report["friction_max_abs_error"] = float((actual_mu - expected_mu[:, None, None]).abs().max())

        com = self.robot.root_physx_view.get_coms().detach().float().cpu()
        expected_com = self.nominal_com.detach().float().cpu().clone()
        expected_com[:, self.com_body_id, :3] += self.xi[:, BODY_COM_OFFSET].detach().float().cpu()
        if com.numel():
            report["com_max_abs_error"] = float((com[..., :3] - expected_com[..., :3]).abs().max())
            report["com_body_offset_mean"] = self.xi[:, BODY_COM_OFFSET].detach().mean(0).cpu().tolist()

        gains = {}
        for group_name, actuator in getattr(self.robot, "actuators", {}).items():
            for attr in ("stiffness", "damping", "armature", "effort_limit"):
                values = getattr(actuator, attr, None)
                if not isinstance(values, torch.Tensor) or values.numel() == 0:
                    continue
                values = values.detach().float()
                if values.ndim > 1:
                    values = values.reshape(-1, values.shape[-1])[0]
                if values.numel() == len(self.robot.joint_names):
                    values = values[self.joint_ids.to(values.device)]
                    gains[f"{group_name}.{attr}_by_joint"] = {
                        name: float(value) for name, value in zip(JOINT_NAMES, values.cpu())
                    }
                gains[f"{group_name}.{attr}_mean"] = float(values.double().mean())
        report["gains"] = gains

        # The reference runner enables TF32 for training throughput. Disable it
        # only while computing alignment diagnostics so GPU batch size does not
        # introduce millimeter/rotation readback noise; always restore its exact
        # prior setting before returning to training.
        matmul_backend = torch.backends.cuda.matmul
        allow_tf32 = matmul_backend.allow_tf32
        report["fk_alignment_matmul_allow_tf32_before"] = bool(allow_tf32)
        try:
            matmul_backend.allow_tf32 = False
            S = self.state()
            kin = self.mdp.kin.forward(*S)
            actual = _body_state(self.robot)[:, self.body_ids]
            actual_pos = actual[..., :3] - self.scene.env_origins[:, None, :]
            actual_rot = quat_to_mat(actual[..., 3:7])
            actual_lin = actual[..., 7:10]
            actual_ang = actual[..., 10:13]
            report["fk_pose_position_max_abs_error"] = float(
                (actual_pos - kin[0]).abs().max().detach().cpu()
            )
            report["fk_pose_rotation_max_abs_error"] = float(
                (actual_rot - kin[1]).abs().max().detach().cpu()
            )
            report["fk_linear_velocity_max_abs_error"] = float(
                (actual_lin - kin[2]).abs().max().detach().cpu()
            )
            report["fk_angular_velocity_max_abs_error"] = float(
                (actual_ang - kin[3]).abs().max().detach().cpu()
            )
        finally:
            matmul_backend.allow_tf32 = allow_tf32
        report["fk_alignment_matmul_allow_tf32_after"] = bool(matmul_backend.allow_tf32)
        return report

    # Alias used by diagnostics that predate the combined property report.
    fk_alignment_report = alignment_report

    def close(self):
        self.direct.close()


def make_tracking(sim_cfg, num_envs, motion, mdp, gamma, eval_mode=False,
                  goal_frames=10, seed=0):
    """Build the registered Direct task and expose its training view."""
    import gymnasium as gym
    from . import TASK_ID
    from .supermimic_env_cfg import SuperMimicEnvCfg

    cfg = SuperMimicEnvCfg()
    cfg.sim = sim_cfg
    cfg.scene.num_envs = num_envs
    cfg.gamma, cfg.eval_mode = gamma, eval_mode
    cfg.seed, cfg.goal_frames = seed, goal_frames
    task = gym.make(TASK_ID, cfg=cfg, motion=motion, mdp=mdp).unwrapped
    task.reset(seed=seed)
    print(f"DIRECT_READY {type(task).__name__} N={task.num_envs} dt={task.step_dt}", flush=True)
    return task.tracking
