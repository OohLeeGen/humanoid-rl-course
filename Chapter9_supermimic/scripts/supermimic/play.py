#!/usr/bin/env python3
"""Play a saved SuperMimic-Tienkung2Pro policy in a single live Isaac Lab Tienkung scene.

This is evaluation-only: it loads the policy and its normalizers, builds no
optimizers or replay buffer, and never writes to a training run.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _project
from supermimic.paths import PROJECT_ROOT
from supermimic.tasks.direct.supermimic.provenance import provenance_for_run, select_motion_directory

DEFAULT_ROOT = PROJECT_ROOT


def _motion_files(root: Path, motion_dir: Path | None = None) -> list[Path]:
    return sorted((motion_dir or root / "data/motions").glob("*.csv"))


def _default_checkpoint(root: Path) -> Path:
    candidates = list((root / "runs").glob("*/best.pt"))
    if not candidates:
        raise FileNotFoundError(f"No runs/*/best.pt checkpoint found under {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="SuperMimic project root")
    parser.add_argument("--motion-dir", type=Path, default=None, help="Raw reference motion CSV directory")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Full Tienkung2Pro checkpoint; defaults to the project's best.pt")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--motion", help="Clip name (CSV extension optional); default: first sorted clip")
    selector.add_argument("--all", action="store_true", help="Play all clips in sorted order")
    parser.add_argument("--list-motions", action="store_true", help="List clip names and exit without launching Isaac Sim")
    parser.add_argument("--seconds", type=float, default=None, help="Limit visible playback time; default: play through selected clips")
    parser.add_argument("--start-seconds", type=float, default=0.0, help="Run the policy from frame zero for this long before playback")
    parser.add_argument("--loop", action="store_true", help="Repeat the selected clip or all-clips playlist")
    parser.add_argument("--steps", type=int, default=None, help="Bound visible control steps (useful with --headless)")
    parser.add_argument("--no-ghost", action="store_true", help="Disable the reference-motion visual ghost")
    parser.add_argument("--ghost-opacity", type=float, default=0.3,
                        help="Reference ghost opacity in [0, 1] (default: 0.3)")
    parser.add_argument("--screenshot", type=Path, default=None,
                        help="Capture the final viewport to this path when bounded playback ends")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args(argv)

    args.root = args.root.expanduser().resolve()
    args.checkpoint = (_default_checkpoint(args.root) if args.checkpoint is None
                       else args.checkpoint.expanduser().resolve()).resolve()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.start_seconds < 0:
        parser.error("--start-seconds must be nonnegative")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if not 0.0 <= args.ghost_opacity <= 1.0:
        parser.error("--ghost-opacity must be between 0 and 1")
    args.screenshot = args.screenshot.expanduser().resolve() if args.screenshot else None
    if args.headless and args.loop and args.seconds is None and args.steps is None:
        parser.error("headless --loop needs --seconds or --steps to bound playback")
    return args


def _select_clips(names: list[str], args: argparse.Namespace) -> list[int]:
    if args.all:
        return list(range(len(names)))
    if args.motion is None:
        return [0]
    requested = Path(args.motion).stem
    try:
        return [names.index(requested)]
    except ValueError as error:
        raise ValueError(f"Unknown motion {args.motion!r}; available: {', '.join(names)}") from error


class PlaybackPanel:
    """Small Kit UI; callbacks enqueue requests and leave all simulation work to main."""

    def __init__(self, names: list[str], initial_clip: int, controls: dict, ghost_enabled: bool = True):
        import omni.ui as ui

        self.ui = ui
        self.names = names
        self.controls = controls
        self.window = ui.Window("SuperMimic policy player", width=420, height=300, visible=True)
        with self.window.frame:
            with ui.VStack(spacing=6, height=0):
                ui.Label("SuperMimic · live PhysX policy", height=22)
                ui.Label("Clip")
                self.combo = ui.ComboBox(initial_clip, *names, width=ui.Fraction(1), height=24)
                self.combo.model.get_item_value_model().add_value_changed_fn(self._selection_changed)
                with ui.HStack(spacing=4, height=26):
                    ui.Button("Play selected", clicked_fn=self._play_selected)
                    ui.Button("Previous", clicked_fn=self._previous)
                    ui.Button("Next", clicked_fn=self._next)
                    ui.Button("Restart", clicked_fn=self._restart)
                self.pause_button = ui.Button("Pause", clicked_fn=self._toggle_pause, height=26)
                with ui.HStack(spacing=4, height=22):
                    ui.Label("Follow camera", width=100)
                    self.follow_model = ui.SimpleBoolModel(True)
                    ui.CheckBox(self.follow_model, width=20)
                    self.follow_model.add_value_changed_fn(self._follow_changed)
                if ghost_enabled:
                    with ui.HStack(spacing=4, height=22):
                        ui.Label("Reference ghost", width=100)
                        self.ghost_model = ui.SimpleBoolModel(bool(controls["reference_ghost_visible"]))
                        ui.CheckBox(self.ghost_model, width=20)
                        self.ghost_model.add_value_changed_fn(self._ghost_changed)
                self.status_label = ui.Label("Ready", word_wrap=True, height=48)

    def _selection_changed(self, model) -> None:
        self.controls["selected_clip"] = int(model.as_int)

    def _follow_changed(self, model) -> None:
        self.controls["follow_camera"] = bool(model.as_bool)

    def _ghost_changed(self, model) -> None:
        self.controls["reference_ghost_visible"] = bool(model.as_bool)

    def set_selected(self, clip_index: int) -> None:
        self.controls["selected_clip"] = clip_index
        self.combo.model.get_item_value_model().set_value(clip_index)

    def set_status(self, text: str) -> None:
        self.status_label.text = text

    def _queue(self, command: str, clip_index: int | None = None) -> None:
        self.controls["request"] = (command, clip_index)

    def _play_selected(self) -> None:
        self._queue("play", int(self.controls["selected_clip"]))

    def _previous(self) -> None:
        clip_index = (int(self.controls["selected_clip"]) - 1) % len(self.names)
        self.set_selected(clip_index)
        self._queue("play", clip_index)

    def _next(self) -> None:
        clip_index = (int(self.controls["selected_clip"]) + 1) % len(self.names)
        self.set_selected(clip_index)
        self._queue("play", clip_index)

    def _restart(self) -> None:
        self._queue("restart")

    def _toggle_pause(self) -> None:
        paused = not bool(self.controls["paused"])
        self.controls["paused"] = paused
        self.pause_button.text = "Resume" if paused else "Pause"

    def set_paused(self, paused: bool) -> None:
        self.controls["paused"] = bool(paused)
        self.pause_button.text = "Resume" if paused else "Pause"


class ReferenceGhost:
    """Render-only reference Tienkung copied from the source visual layer, never an actor."""

    ROOT_PATH = "/World/ReferenceGhost"

    def __init__(self, stage, root: Path, kin, motion, env_origin, opacity: float):
        # Keep USD imports lazy: AppLauncher must initialize Kit before pxr is imported.
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from supermimic.tasks.direct.supermimic.rotations import mat_to_quat

        source_file = root / "data/assets/Tienkung2Pro/configuration/Tienkung2Pro_base.usd"
        if not source_file.is_file():
            raise FileNotFoundError(f"Tienkung visual source USD not found: {source_file}")
        source_stage = Usd.Stage.Open(str(source_file))
        if source_stage is None:
            raise RuntimeError(f"Could not open Tienkung visual source USD: {source_file}")
        # Flatten only the source asset so CopySpec captures referenced visual meshes
        # without bringing the live scene's articulation and collision prims along.
        source_layer = source_stage.Flatten()
        flattened_stage = Usd.Stage.Open(source_layer)
        if flattened_stage is None:
            raise RuntimeError(f"Could not flatten Tienkung visual source USD: {source_file}")

        self._Gf = Gf
        self._UsdGeom = UsdGeom
        self._Sdf = Sdf
        self._stage = stage
        self._motion = motion
        self._kin = kin
        self._env_origin = env_origin
        self._mat_to_quat = mat_to_quat
        self._visible = None
        self._body_prims = {}
        self._transform_ops = {}
        self.link_count = 0
        self.mesh_count = 0

        root_path = Sdf.Path(self.ROOT_PATH)
        if stage.GetPrimAtPath(root_path).IsValid():
            stage.RemovePrim(root_path)
        previous_edit_target = stage.GetEditTarget()
        stage.SetEditTarget(stage.GetRootLayer())
        try:
            root_prim = UsdGeom.Xform.Define(stage, root_path).GetPrim()
            self._root_prim = root_prim

            looks_path = root_path.AppendChild("Looks")
            UsdGeom.Scope.Define(stage, looks_path)
            material = UsdShade.Material.Define(stage, looks_path.AppendChild("CyanGhost"))
            shader = UsdShade.Shader.Define(stage, looks_path.AppendChild("CyanGhost").AppendChild("Shader"))
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.88, 1.0))
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.08, 0.10))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

            target_layer = stage.GetRootLayer()
            for body in kin.body_names:
                source_path = Sdf.Path(f"/visuals/{body}")
                source_prim = flattened_stage.GetPrimAtPath(source_path)
                if not source_prim.IsValid():
                    continue
                source_meshes = [p for p in Usd.PrimRange(source_prim, Usd.TraverseInstanceProxies())
                                 if p.IsA(UsdGeom.Mesh)]
                if not source_meshes:
                    continue

                body_path = root_path.AppendChild(body)
                body_prim = UsdGeom.Xform.Define(stage, body_path).GetPrim()
                visual_path = body_path.AppendChild("visuals")
                if not Sdf.CopySpec(source_layer, source_path, target_layer, visual_path):
                    raise RuntimeError(f"Could not copy source visuals for Tienkung link {body}")
                visual_prim = stage.GetPrimAtPath(visual_path)
                if not visual_prim.IsValid():
                    raise RuntimeError(f"Copied Tienkung visual subtree is missing for {body}")
                # Flattened source visuals can retain an instanceable bit. Disable it
                # so bindings are authored on each standalone render mesh.
                visual_prim.SetInstanceable(False)
                visual_prim.SetTypeName("Xform")
                # Imported TG2 visuals include ancestor/subset material bindings.
                # Remove copied bindings before applying the ghost material so
                # strong original opinions cannot leave white opaque limbs.
                for copied in Usd.PrimRange(visual_prim, Usd.TraverseInstanceProxies()):
                    for relationship in list(copied.GetRelationships()):
                        if relationship.GetName().startswith("material:binding"):
                            copied.RemoveProperty(relationship.GetName())
                meshes = [p for p in Usd.PrimRange(visual_prim, Usd.TraverseInstanceProxies())
                          if p.IsA(UsdGeom.Mesh)]
                if not meshes:
                    raise RuntimeError(f"Copied Tienkung visual subtree has no meshes for {body}")

                xformable = UsdGeom.Xformable(body_prim)
                self._transform_ops[body] = xformable.MakeMatrixXform()
                self._body_prims[body] = body_prim
                # The material binding is authored on each copied mesh at the live
                # stage's strongest layer, overriding material opinions in the asset.
                for mesh in meshes:
                    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(
                        material, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                    )
                self.link_count += 1
                self.mesh_count += len(meshes)
        finally:
            stage.SetEditTarget(previous_edit_target)

        self.physics_api_count = self._count_physics_apis()
        if self.link_count == 0 or self.mesh_count == 0:
            raise RuntimeError("Reference ghost source contained no visual Tienkung meshes")
        if self.physics_api_count != 0:
            raise AssertionError(f"Reference ghost contains {self.physics_api_count} physics APIs")
        self._root_prim.CreateAttribute("supermimic:ghostLinkCount", Sdf.ValueTypeNames.Int).Set(self.link_count)
        self._root_prim.CreateAttribute("supermimic:ghostMeshCount", Sdf.ValueTypeNames.Int).Set(self.mesh_count)
        self._root_prim.CreateAttribute("supermimic:ghostPhysicsApiCount", Sdf.ValueTypeNames.Int).Set(0)
        self._root_prim.CreateAttribute("supermimic:ghostFrame", Sdf.ValueTypeNames.Int).Set(0)
        self.set_visible(True)
        self.update(0)

    def _count_physics_apis(self) -> int:
        from pxr import Usd

        count = 0
        for prim in Usd.PrimRange(self._root_prim, Usd.TraverseInstanceProxies()):
            if prim.GetTypeName().startswith("Physics"):
                count += 1
            count += sum("Physics" in schema or "Physx" in schema for schema in prim.GetAppliedSchemas())
        return count

    def set_visible(self, visible: bool) -> None:
        visible = bool(visible)
        if self._visible == visible:
            return
        imageable = self._UsdGeom.Imageable(self._root_prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
        self._visible = visible

    def update(self, frame) -> None:
        """Place each visual link at the global reference FK pose for ``frame``."""
        import torch

        from pxr import Gf

        frame = torch.as_tensor(frame, device=self._motion.device, dtype=torch.long).reshape(1)
        state = self._motion.ref_state(frame)
        positions, rotations, _, _ = self._kin.forward(*state, all_bodies=True)
        positions = positions + self._env_origin.reshape(1, 1, 3)
        quaternions = self._mat_to_quat(rotations)
        positions = positions[0].detach().to("cpu").tolist()
        quaternions = quaternions[0].detach().to("cpu").tolist()
        for index, body in enumerate(self._kin.body_names):
            op = self._transform_ops.get(body)
            if op is None:
                continue
            px, py, pz = positions[index]
            qw, qx, qy, qz = quaternions[index]
            rotation = Gf.Rotation(Gf.Quatd(float(qw), Gf.Vec3d(float(qx), float(qy), float(qz))))
            op.Set(Gf.Matrix4d(rotation, Gf.Vec3d(float(px), float(py), float(pz))))
        self.final_frame = int(frame[0].item())
        self._root_prim.GetAttribute("supermimic:ghostFrame").Set(self.final_frame)

    def metadata(self) -> dict:
        return {"enabled": True, "visual_links": self.link_count, "meshes": self.mesh_count,
                "physics_apis": self.physics_api_count, "final_frame": getattr(self, "final_frame", None)}


def _list_motions_without_isaac(argv: list[str]) -> bool:
    """Keep the read-only clip listing usable without starting/importing Kit."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--motion-dir", type=Path, default=None)
    parser.add_argument("--list-motions", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if not args.list_motions:
        return False
    root = args.root.expanduser().resolve()
    directory = args.motion_dir.expanduser().resolve() if args.motion_dir else root / "data/motions"
    files = _motion_files(root, directory)
    if not files:
        raise FileNotFoundError(f"No raw motion CSV files found in {directory}")
    print("\n".join(path.stem for path in files), flush=True)
    return True


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if _list_motions_without_isaac(argv):
        return 0
    args = _parse_args(argv)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    os.environ["SUPERMIMIC_ROOT"] = str(args.root)
    import torch

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    args.motion_dir = select_motion_directory(args.root, args.motion_dir, payload)
    files = _motion_files(args.root, args.motion_dir)
    names = [path.stem for path in files]
    selected = _select_clips(names, args)

    from isaaclab.app import AppLauncher

    app = AppLauncher(args).app
    try:
        from supermimic.tasks.direct.supermimic.env import make_tracking, make_sim
        from supermimic.tasks.direct.supermimic.kinematics import TienkungKinematics
        from supermimic.tasks.direct.supermimic.mdp import MAX_STEP_REWARD, MDP, OBS_DIM, goal_dim
        from supermimic.tasks.direct.supermimic.motion import CONTROL_DT, MotionLib
        from supermimic.tasks.direct.supermimic.networks import Policy
        from supermimic.tasks.direct.supermimic import networks
        from supermimic.tasks.direct.supermimic.robot import default_joint_pos_list
        from supermimic.tasks.direct.supermimic.trainer import TrainerConfig, validate_checkpoint, UPSTREAM_COMMIT
        import isaaclab.sim as sim_utils

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if not str(args.device).startswith("cuda"):
            raise ValueError("The Tienkung2Pro PhysX policy player requires a CUDA device")

        validate_checkpoint(payload, provenance=provenance_for_run(args.root, args.motion_dir, UPSTREAM_COMMIT))
        checkpoint_iteration = int(payload["iteration"])
        config = TrainerConfig(**payload["config"])
        config.validate()
        networks.AMP_DTYPE = torch.bfloat16 if config.amp == "bf16" else None
        policy = Policy(OBS_DIM, goal_dim(config.goal_frames), hist=config.hist).to(args.device)
        policy.load_state_dict(payload["pi"])
        policy.eval()
        del payload

        kin = TienkungKinematics(args.device)
        motion = MotionLib.from_dir(str(args.motion_dir), kin, args.device)
        if motion.names != names:
            raise RuntimeError("Motion list changed between discovery and loading")
        mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=args.device))
        player_sim_cfg = make_sim(args.device, args)
        # Balanced rendering disables translucent meshes unless explicitly enabled.
        player_sim_cfg.render.enable_translucency = True
        env = make_tracking(player_sim_cfg, num_envs=1, motion=motion, mdp=mdp,
                          gamma=config.gamma, eval_mode=True, goal_frames=config.goal_frames, seed=config.seed)
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/PolicyPlayerLight", light_cfg)

        ghost = None
        if not args.no_ghost:
            import omni.usd

            ghost = ReferenceGhost(
                omni.usd.get_context().get_stage(), args.root, kin, motion,
                env.scene.env_origins[0], args.ghost_opacity,
            )

        print(json.dumps({"mode": "live_policy_playback", "checkpoint": str(args.checkpoint),
                          "iteration": checkpoint_iteration, "device": str(args.device),
                          "motions": [names[i] for i in selected], "eval_mode": True,
                          "control_hz": int(round(1 / CONTROL_DT)), "gui": not args.headless,
                          "reference_ghost": ghost.metadata() if ghost else {"enabled": False}}, ensure_ascii=False),
              flush=True)

        env_ids = torch.zeros(1, dtype=torch.long, device=args.device)
        max_play_steps = args.steps if args.steps is not None else (
            max(1, int(round(args.seconds / CONTROL_DT))) if args.seconds is not None else None
        )
        warmup_steps = int(round(args.start_seconds / CONTROL_DT))
        play_steps = 0
        transition_count = 0
        reward_sum = 0.0
        active_clip = selected[0]
        history = None
        controls = {"selected_clip": active_clip, "request": None, "paused": False, "follow_camera": True,
                    "reference_ghost_visible": ghost is not None}
        panel = None if args.headless else PlaybackPanel(names, active_clip, controls,
                                                          ghost_enabled=ghost is not None)
        automatic = bool(args.all or args.loop)
        automatic_position = 0
        is_playing = False
        is_done = False
        active_failed = False
        failures: list[str] = []
        stop_reason = "running"

        @torch.no_grad()
        def policy_action() -> torch.Tensor:
            nonlocal history
            observation = mdp.obs(env.state(), env.a_prev, env.xi, env.f)
            if history is None:
                history = observation.unsqueeze(1).repeat(1, config.hist, 1)
            else:
                history = torch.cat((history[:, 1:], observation.unsqueeze(1)), dim=1)
            action = policy(history, mdp.policy_goal(env.state(), env.f, config.goal_frames, noise=False))
            if not bool(torch.isfinite(action).all()):
                raise FloatingPointError("Policy produced nonfinite actions")
            return action

        def follow_robot() -> None:
            if args.headless or not controls["follow_camera"]:
                return
            root_pos = env.state()[0][0].detach().cpu().tolist()
            env.sim.set_camera_view((root_pos[0] + 3.0, root_pos[1] - 3.6, root_pos[2] + 1.2),
                                    (root_pos[0], root_pos[1], root_pos[2] + 0.05))

        def set_status(text: str) -> None:
            if panel is not None:
                panel.set_status(text)

        def reset_clip(clip_index: int) -> None:
            nonlocal history, active_clip, is_playing, is_done, active_failed
            active_clip = clip_index
            controls["selected_clip"] = clip_index
            env.done_eval.zero_()
            env.failed_eval.zero_()
            frame = motion.clip_start[clip_index:clip_index + 1]
            env.reset(env_ids, frame)
            env.refresh()
            if ghost is not None:
                ghost.update(env.f)
            history = None
            is_done = False
            active_failed = False
            if panel is not None:
                panel.set_selected(clip_index)
                panel.set_paused(False)
            follow_robot()
            is_playing = True
            set_status(f"Starting {names[clip_index]} · checkpoint iteration {checkpoint_iteration}")
            print(f"[clip] {names[clip_index]} start_frame=0 start_seconds={args.start_seconds:.2f}", flush=True)

        @torch.no_grad()
        def transition(visible: bool = False) -> tuple[bool, bool]:
            nonlocal transition_count, reward_sum, play_steps, is_playing, is_done, active_failed
            tick = time.monotonic()
            out = env.step(policy_action())
            if ghost is not None:
                ghost.update(env.f)
            reward_sum += float(out["r"][0].item())
            transition_count += 1
            if visible:
                play_steps += 1
            is_done = bool(env.done_eval[0])
            active_failed = bool(env.failed_eval[0])
            if visible and not args.headless:
                follow_robot()
                env.sim.render()
                remaining = CONTROL_DT - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
            if is_done:
                is_playing = False
                result = "Policy termination" if active_failed else "Clip ended"
                start = int(motion.clip_start[active_clip].item())
                local_frame = max(0, int(env.f[0].item()) - start)
                set_status(f"{result}: {names[active_clip]} · frame {local_frame}. Choose a clip or restart.")
            elif visible:
                start = int(motion.clip_start[active_clip].item())
                frame = max(0, int(env.f[0].item()) - start)
                elapsed = frame * CONTROL_DT
                set_status(f"Playing {names[active_clip]} · {elapsed:.2f}s · frame {frame} · iteration {checkpoint_iteration}")
            return is_done, active_failed

        def preroll() -> bool:
            """Advance from frame zero through start_seconds using the live policy."""
            nonlocal is_playing
            clip_len = int(motion.clip_len[active_clip].item())
            if warmup_steps >= clip_len - 1:
                raise ValueError(f"--start-seconds reaches the end of {names[active_clip]} ({(clip_len - 1) * CONTROL_DT:.2f}s)")
            for _ in range(warmup_steps):
                done, failed = transition(visible=False)
                if done:
                    is_playing = False
                    if failed:
                        failures.append(names[active_clip])
                        print(f"[failed] {names[active_clip]} terminated during start-up", flush=True)
                    set_status(f"Startup {'terminated' if failed else 'reached clip end'}: {names[active_clip]}")
                    return False
            return True

        reset_clip(active_clip)
        preroll()
        if not is_playing and args.headless and not automatic:
            stop_reason = "terminated_during_startup" if active_failed else "clip_ended_during_startup"

        while app.is_running():
            if ghost is not None:
                ghost.set_visible(controls["reference_ghost_visible"])
            if max_play_steps is not None and play_steps >= max_play_steps:
                stop_reason = "step_limit" if args.steps is not None else "seconds_limit"
                break

            request = controls["request"]
            if request is not None:
                controls["request"] = None
                command, requested_clip = request
                automatic = False
                if command == "restart":
                    requested_clip = active_clip
                active_failed = False
                reset_clip(int(requested_clip))
                if not preroll() and args.headless:
                    stop_reason = "terminated_during_startup" if active_failed else "clip_ended_during_startup"
                    break

            if controls["paused"]:
                if not args.headless:
                    env.sim.render()
                    time.sleep(0.01)
                else:
                    stop_reason = "paused"
                    break
                continue

            if not is_playing:
                if automatic:
                    automatic_position += 1
                    if automatic_position >= len(selected):
                        if args.loop:
                            automatic_position = 0
                        else:
                            automatic = False
                            if args.headless:
                                stop_reason = "playlist_complete"
                                break
                            set_status("Playlist complete. Select a clip and press Play selected.")
                            env.sim.render()
                            time.sleep(0.01)
                            continue
                    reset_clip(selected[automatic_position])
                    preroll()
                    continue
                if args.headless:
                    stop_reason = "policy_termination" if active_failed else "clip_end"
                    break
                env.sim.render()
                time.sleep(0.01)
                continue

            done, failed = transition(visible=True)
            if done and failed:
                failures.append(names[active_clip])
                print(f"[failed] {names[active_clip]} terminated at frame {int(env.f[0].item())}", flush=True)
            if done and not automatic and args.headless:
                stop_reason = "policy_termination" if failed else "clip_end"
                break

        if not app.is_running() and stop_reason == "running":
            stop_reason = "window_closed" if not args.headless else "app_stopped"
        screenshot_path = None
        if args.screenshot is not None:
            from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

            viewport = get_active_viewport()
            if viewport is None:
                raise RuntimeError("No active viewport is available for --screenshot")
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            capture_path = args.screenshot.with_name(
                f".{args.screenshot.stem}.{os.getpid()}.pending{args.screenshot.suffix}"
            )
            capture = capture_viewport_to_file(viewport, file_path=str(capture_path))
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if capture_path.is_file() and capture_path.stat().st_size > 0:
                    capture_path.replace(args.screenshot)
                    screenshot_path = str(args.screenshot)
                    break
                env.sim.render()
                app.update()
                time.sleep(0.05)
            if screenshot_path is None:
                raise TimeoutError(f"Viewport screenshot was not written: {args.screenshot}")
        global_frame = int(env.f[0].item())
        clip_start = int(motion.clip_start[active_clip].item())
        frame = max(0, global_frame - clip_start)
        print(json.dumps({"mode": "live_policy_playback", "checkpoint": str(args.checkpoint),
                          "iteration": checkpoint_iteration, "motion": names[active_clip], "frame": frame,
                          "global_frame": global_frame,
                          "clip_elapsed_seconds": round(frame * CONTROL_DT, 3),
                          "policy_transitions": transition_count, "visible_control_steps": play_steps,
                          "normalized_return_so_far": reward_sum / max(transition_count * MAX_STEP_REWARD, 1e-12),
                          "failed_motions": failures, "failed": active_failed, "stop_reason": stop_reason,
                          "reference_ghost": ghost.metadata() if ghost else {"enabled": False},
                          "screenshot": screenshot_path},
                         ensure_ascii=False), flush=True)
        return 0
    finally:
        # Isaac Sim's close path has a known hang on this installation; the process
        # wrapper exits after flushing streams, following the project's run scripts.
        pass


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as request:
        code = request.code if isinstance(request.code, int) else 1
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
