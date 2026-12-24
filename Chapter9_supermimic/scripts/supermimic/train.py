"""Run the pinned SuperMimic learner with the Tienkung2Pro Isaac Lab / PhysX adapter.

Default training: 4096 environments, 320000 outer iterations, ten separate
2048-window world-model Adam steps per iteration, BF16 MLPs and torch.compile.
Evaluation is a separate process with one environment per full reference motion.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _project
from supermimic.paths import PROJECT_ROOT
from supermimic.tasks.direct.supermimic.provenance import provenance_for_run, select_motion_directory


def _alignment_report(env, mdp) -> dict:
    import torch
    from supermimic.tasks.direct.supermimic.robot import JOINT_NAMES, action_scale, default_joint_pos_list
    from supermimic.tasks.direct.supermimic.trainer import capture_rng_state, restore_rng_state
    from supermimic.tasks.direct.supermimic.mdp import NUM_J

    rng = capture_rng_state()
    try:
        with torch.no_grad():
            report = env.alignment_report() if hasattr(env, "alignment_report") else {}
            size = min(env.N, 64)
            states = tuple(component[:size] for component in env.state())
            xi, frames, previous = env.xi[:size], env.f[:size], env.a_prev[:size]
            clean = mdp.obs(states, previous, xi, frames)
            noisy = mdp.add_noise(clean)
            delta = (noisy - clean).abs()
            torch.testing.assert_close(clean[:, :NUM_J], states[4] - mdp.default_q - xi[:, 1:1 + NUM_J])
            if not bool((delta <= mdp.obs_noise + 2e-6).all()):
                raise AssertionError("Observation noise exceeds the upstream component half-widths")
            torch.testing.assert_close(noisy[:, 2 * NUM_J + 6:3 * NUM_J + 6], previous)
            torch.testing.assert_close(env.default_q, torch.tensor(default_joint_pos_list(), device=env.device))
            torch.testing.assert_close(env.alpha, torch.tensor([action_scale(name) for name in JOINT_NAMES], device=env.device))
            if any(component.dtype != torch.float32 for component in states):
                raise AssertionError("Simulator/rotation state must remain FP32 under BF16 MLP autocast")
            report.update({"bounded_observation_samples": size, "calibration_observation_verified": True,
                           "observation_noise_half_widths_verified": True, "previous_action_noise_zero_verified": True,
                           "default_pose_verified": True, "linear_action_scale_verified": True, "state_dtype": "float32"})
            tolerances = {"friction_max_abs_error": 1e-4, "com_max_abs_error": 1e-5,
                          "fk_pose_position_max_abs_error": 1e-3, "fk_pose_rotation_max_abs_error": 1e-3}
            failures = {name: {"measured": report[name], "tolerance": tolerance} for name, tolerance in tolerances.items()
                        if name in report and (not torch.isfinite(torch.tensor(report[name])) or report[name] > tolerance)}
            report["velocity_validation"] = "Deferred until first real physics transition, before resets; mandatory 1e-3 tolerance. Startup COM changes have delayed PhysX link-velocity readback."
            report["tolerances"] = tolerances
            report["passed"] = not failures
            report["failures"] = failures
            return report
    finally:
        restore_rng_state(rng)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Set the asset root before importing pure modules that bind URDF constants.
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--root", default=str(PROJECT_ROOT))
    root_args, _ = early.parse_known_args(argv)
    root = Path(root_args.root).expanduser().resolve()
    os.environ["SUPERMIMIC_ROOT"] = str(root)

    from isaaclab.app import AppLauncher
    from supermimic.tasks.direct.supermimic.trainer import (UPSTREAM_COMMIT, VibedTrainer, atomic_json, evaluate_policy, load_checkpoint, utc_now,
                                   validate_checkpoint)
    from supermimic.tasks.direct.supermimic.agents.supermimic_cfg import add_training_arguments, config_from_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--resume", help="Full versioned checkpoint; hyperparameters default to the saved configuration")
    parser.add_argument("--verify-iterations", type=int, default=0, help="Run this many additional iterations, checkpoint and exit")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate --resume in a separate one-environment-per-motion process")
    parser.add_argument("--motion-dir", "--motion_dir", default=None)
    parser.add_argument("--no-tensorboard-launch", action="store_true",
                        help="Write event files for an already running TensorBoard service")
    add_training_arguments(parser)
    AppLauncher.add_app_launcher_args(parser)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("--run-id must be a single fresh directory name")
    if args.evaluate and not args.resume:
        parser.error("--evaluate requires --resume")
    if args.evaluate and args.verify_iterations:
        parser.error("--evaluate and --verify-iterations are separate modes")
    if args.verify_iterations < 0:
        parser.error("--verify-iterations must be nonnegative")

    run = root / "runs" / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / ".run.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another process owns run {run}")
    existing = [path for path in run.iterdir() if path.name != ".run.lock"]
    if existing and not args.resume:
        lock.close()
        raise ValueError(f"Run directory is not empty: {run}; select a new --run-id or explicitly resume")
    if args.evaluate and existing:
        lock.close()
        raise ValueError(f"Evaluation run directory is not empty: {run}; select a fresh --run-id")

    stage, app, env, trainer, writer = "initializing", None, None, None, None
    stop_signal = None
    checkpoint_path = str(Path(args.resume).expanduser().resolve()) if args.resume else None
    config = None

    def status(**values) -> None:
        nonlocal stage
        stage = values.pop("stage", stage)
        state = {"stage": stage, "pid": os.getpid(), "run_id": args.run_id, "updated_at": utc_now(),
                 "target_iterations": config.iterations if config else None, "mode": "evaluation" if args.evaluate else "training",
                 "resume": checkpoint_path, **values}
        atomic_json(run / "status.json", state)

    def request_stop(signum, frame) -> None:
        nonlocal stop_signal
        del frame
        stop_signal = signum
        print(f"Received signal {signum}; checkpointing at the next completed iteration boundary", flush=True)

    try:
        payload = load_checkpoint(checkpoint_path) if checkpoint_path else None
        if payload is not None:
            # Restore saved values unless the user explicitly supplies an option.
            # Evaluation always uses the checkpoint architecture and curriculum.
            explicit_flags = {arg.split("=", 1)[0] for arg in argv if arg.startswith("--")}
            explicit_dest = {action.dest for action in parser._actions if explicit_flags.intersection(action.option_strings)}
            for name, value in payload["config"].items():
                if args.evaluate or name not in explicit_dest:
                    setattr(args, name, value)
        config = config_from_args(args)
        motion_dir = select_motion_directory(root, args.motion_dir, payload)
        provenance = provenance_for_run(root, motion_dir, UPSTREAM_COMMIT)
        if payload is not None:
            validate_checkpoint(payload, None if args.evaluate else config, provenance)
        atomic_json(run / "config.json", dataclasses.asdict(config))
        atomic_json(run / "args.json", vars(args))
        atomic_json(run / "provenance.json", provenance)
        status()
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)

        # Resolve the installed TensorBoard before Kit changes module resolution.
        from torch.utils.tensorboard import SummaryWriter

        # AppLauncher MUST precede all simulator imports, including robot assets.
        app = AppLauncher(args).app
        # Isaac Lab installs its own SIGTERM handler while constructing the app.
        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        import numpy as np
        import torch
        from supermimic.tasks.direct.supermimic.env import make_tracking, make_sim
        from supermimic.tasks.direct.supermimic.kinematics import TienkungKinematics
        from supermimic.tasks.direct.supermimic.mdp import MDP
        from supermimic.tasks.direct.supermimic.motion import MotionLib
        from supermimic.tasks.direct.supermimic.robot import default_joint_pos_list

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        random.seed(config.seed)
        device = args.device
        if not str(device).startswith("cuda"):
            raise ValueError("Production PhysX training/evaluation requires a CUDA device")
        kin = TienkungKinematics(device)
        motion = MotionLib.from_dir(str(motion_dir), kin, device)
        if not bool((motion.clip_len > config.horizon).any()):
            raise ValueError("No motion is long enough for the imagination horizon")
        mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=device))
        # Match upstream initialization order: models first, then simulator resets.
        learner = None if args.evaluate else VibedTrainer.build_learner(config, device)
        num_envs = len(motion.names) if args.evaluate else config.num_envs
        env = make_tracking(make_sim(device, args), num_envs, motion, mdp, gamma=config.gamma, eval_mode=args.evaluate,
                            goal_frames=config.goal_frames, seed=config.seed)
        env.on_first_physics_alignment = lambda report: atomic_json(run / "first_physics_alignment.json", report)
        writer = SummaryWriter(log_dir=str(run / "tensorboard"), purge_step=payload["iteration"] if payload else None)
        writer.add_text("run/config", json.dumps(dataclasses.asdict(config), indent=2))
        writer.add_text("run/provenance", json.dumps(provenance, indent=2))
        if args.evaluate:
            status(stage="evaluating", iteration=payload["iteration"], num_envs=num_envs)
            alignment = _alignment_report(env, mdp)
            atomic_json(run / "environment_alignment.json", alignment)
            if not alignment["passed"]:
                raise RuntimeError(f"PhysX alignment failed: {alignment['failures']}")
            def evaluation_progress(progress: dict) -> None:
                record = {"event": "evaluation_progress", "updated_at": utc_now(), **progress}
                atomic_json(run / "evaluation_progress.json", record)
                print(json.dumps(record, allow_nan=False), flush=True)
                status(stage="evaluating", **progress)

            result = evaluate_policy(env, motion, mdp, payload, device,
                                     lambda: stop_signal is not None,
                                     progress_callback=evaluation_progress)
            atomic_json(run / "evaluation.json", result)
            for name, value in result.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and name not in ("iteration", "wall_time", "motion_count"):
                    writer.add_scalar("evaluation/" + name, value, result["iteration"])
            with (run / "metrics.jsonl").open("a") as file:
                file.write(json.dumps({"timestamp": utc_now(), "event": "evaluation", **result}, allow_nan=False) + "\n")
            print(json.dumps({k: value for k, value in result.items() if k != "per_clip"}), flush=True)
            status(stage="evaluation_complete", iteration=result["iteration"], num_envs=num_envs,
                   norm_return=result["norm_return"], n_failed=result["n_failed"])
            return 0

        trainer = VibedTrainer(config, env, motion, mdp, device, run, provenance, payload=payload,
                               writer=writer, status_callback=status, learner=learner)
        payload = None
        learner = None
        alignment = _alignment_report(env, mdp)
        atomic_json(run / "environment_alignment.json", alignment)
        if not alignment["passed"]:
            raise RuntimeError(f"PhysX alignment failed: {alignment['failures']}")
        initial_counters = dict(trainer.counters)
        if not args.verify_iterations and not args.no_tensorboard_launch:
            from launch_tensorboard import switch_tensorboard
            switch_tensorboard(root, args.run_id)
        outcome = trainer.run(args.verify_iterations, lambda: stop_signal is not None)
        if outcome == "verification_complete":
            atomic_json(run / "verification.json", {"passed": True, "bounded_training": True,
                        "additional_iterations": trainer.iteration - (initial_counters["world_updates"] // config.wm_batches),
                        "iteration": trainer.iteration, "counters": dict(trainer.counters),
                        "world_updates_tested": trainer.counters["world_updates"] - initial_counters["world_updates"],
                        "actor_updates_tested": trainer.counters["actor_updates"] - initial_counters["actor_updates"],
                        "critic_updates_tested": trainer.counters["critic_updates"] - initial_counters["critic_updates"],
                        "gpu_peak_bytes": torch.cuda.max_memory_allocated(device), "alignment_passed": alignment["passed"],
                        "checkpoint": str(run / "last.pt"), "evaluation": "separate --evaluate process"})
        status(stage=outcome, iteration=trainer.iteration, counters=dict(trainer.counters),
               wall_time=trainer.wall_time, checkpoint=str(run / "last.pt"), signal=stop_signal)
        return 128 + stop_signal if outcome == "interrupted" and stop_signal else 0
    except InterruptedError as error:
        status(stage="interrupted", signal=stop_signal, error=str(error),
               iteration=trainer.iteration if trainer else None, checkpoint=str(run / "last.pt") if trainer else checkpoint_path)
        return 128 + stop_signal if stop_signal else 130
    except BaseException as error:
        traceback.print_exc()
        status(stage="failed", error=repr(error), iteration=trainer.iteration if trainer else None,
               counters=dict(trainer.counters) if trainer else {}, safe_checkpoint=str(run / "last.pt") if (run / "last.pt").exists() else checkpoint_path,
               partial_iteration=bool(trainer and trainer._in_iteration))
        return 1
    finally:
        if writer is not None:
            with contextlib.suppress(Exception):
                writer.flush()
                writer.close()
        # Kit/PhysX close can hang after a headless CUDA run on this installation.
        # The CLI flushes streams and exits without invoking those finalizers.
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def cli(argv: list[str] | None = None) -> None:
    try:
        exit_code = main(argv)
    except SystemExit as exit_request:
        exit_code = exit_request.code if isinstance(exit_request.code, int) else 1
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    cli()
