"""Importable port of zita-ch/supermimic_vibed's Algorithm A.1 trainer.

The simulator is supplied by the caller, after Isaac Lab's AppLauncher starts.
The update equations, ten separate world-model Adam steps, replay masks,
normalizer updates, and imagined rewards follow upstream commit ee0608f.
Checkpoints contain every optimizer and normalizer, the adaptive reset sampler,
RNGs, collection accumulator, and completed optimizer counts.  Replay and physical
episodes are deliberately rebuilt on resume; this is not trajectory-exact resume.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from .agents import TrainerConfig
from .buffer import ReplayBuffer
from .mdp import CRITIC_EXTRA, INV_DIM, MAX_STEP_REWARD, MDP, NUM_J, OBS_DIM, goal_dim, normalize_xi, unflatten_state
from .motion import CONTROL_DT, MotionLib
from . import networks
from .networks import Critic, Policy, WorldModel
from .provenance import CHECKPOINT_IDENTITY_FIELDS, checkpoint_identity

UPSTREAM_COMMIT = "ee0608f917d08a591356b9bdc7d94bd949157341"
CHECKPOINT_FORMAT = "supermimic_tg2_anchor_isaaclab_physx"
CHECKPOINT_VERSION = 1


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temp.open("w") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def capture_rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy": np.random.get_state(), "python": random.getstate()}


def restore_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Checkpoint CUDA RNG device count differs from this process")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def _cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return value


def _sampler_state(env) -> dict:
    if hasattr(env, "sampler_state_dict"):
        return _cpu_copy(env.sampler_state_dict())
    return {k: _cpu_copy(getattr(env, k)) for k in ("bin_G", "bin_w_avg")}


def _load_sampler_state(env, state: dict) -> None:
    if hasattr(env, "load_sampler_state_dict"):
        env.load_sampler_state_dict(state)
    else:
        for key in ("bin_G", "bin_w_avg"):
            current = getattr(env, key)
            if current.shape != state[key].shape:
                raise ValueError(f"Reset sampler shape changed for {key}")
            current.copy_(state[key].to(current.device))


def validate_checkpoint(payload: dict, config: TrainerConfig | None = None, provenance: dict | None = None) -> None:
    """Reject checkpoints from other robot formats and inference-only checkpoints before TG2 training setup."""
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT or payload.get("schema_version") != CHECKPOINT_VERSION:
        raise ValueError("Incompatible checkpoint: use a complete Tienkung2Pro root-feedback checkpoint from this port")
    required = {"wm", "pi", "critic", "opt_wm", "opt_pi", "opt_v", "iteration", "wall_time", "sim_steps", "config",
                "rng", "sampler", "counters", "step_acc", "provenance", "cursor"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Incomplete checkpoint: missing {sorted(missing)}")
    if payload["cursor"] != "iteration_boundary":
        raise ValueError("Only checkpoints at a completed iteration boundary can resume")
    iteration = payload["iteration"]
    if not isinstance(iteration, int) or iteration < 0:
        raise ValueError("Invalid checkpoint iteration")
    saved = TrainerConfig(**payload["config"])
    saved.validate()
    if config is not None:
        # Logging/checkpoint cadence and final budget may change without changing an update.
        mutable = {"iterations", "ckpt_every", "log_every"}
        differences = {f.name: (getattr(saved, f.name), getattr(config, f.name)) for f in dataclasses.fields(saved)
                       if f.name not in mutable and getattr(saved, f.name) != getattr(config, f.name)}
        if differences:
            raise ValueError(f"Checkpoint training configuration mismatch: {differences}")
        if config.iterations < iteration:
            raise ValueError("The target iteration is behind the checkpoint cursor")
    if provenance is not None:
        checkpoint_provenance = payload["provenance"]
        compatible = provenance.get("compatible_checkpoint_sha256", ())
        if checkpoint_identity(checkpoint_provenance) not in compatible:
            for key in CHECKPOINT_IDENTITY_FIELDS:
                if checkpoint_provenance.get(key) != provenance.get(key):
                    raise ValueError(f"Checkpoint provenance mismatch for {key}")
    counters = payload["counters"]
    actor_iterations = max(0, iteration - saved.wm_only_iters)
    expected = {"world_updates": iteration * saved.wm_batches, "actor_updates": actor_iterations,
                "critic_updates": 0 if saved.no_critic else actor_iterations * saved.critic_epochs * saved.critic_minibatches}
    for key, expected_value in expected.items():
        if counters.get(key) != expected_value:
            raise ValueError(f"Checkpoint {key}={counters.get(key)} disagrees with completed cursor {expected_value}")
    if not 0 <= float(payload["step_acc"]) < 1:
        raise ValueError("Invalid fractional simulator-step accumulator")
    if counters.get("transitions") != payload["sim_steps"]:
        raise ValueError("Checkpoint transition counters disagree")


def load_checkpoint(path: str | Path, config: TrainerConfig | None = None, provenance: dict | None = None) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    validate_checkpoint(payload, config, provenance)
    return payload


class VibedTrainer:
    """The upstream learner, with an explicit safe completed-iteration cursor."""

    @staticmethod
    def build_learner(config: TrainerConfig, device: str) -> dict:
        """Initialize networks before scene resets, matching upstream RNG order."""
        wm = WorldModel().to(device)
        pi = Policy(OBS_DIM, goal_dim(config.goal_frames), hist=config.hist).to(device)
        critic = Critic(INV_DIM + CRITIC_EXTRA + goal_dim(config.goal_frames)).to(device)
        return {"wm": wm, "pi": pi, "critic": critic,
                "opt_wm": torch.optim.Adam(wm.parameters(), lr=config.lr),
                "opt_pi": torch.optim.Adam(pi.parameters(), lr=config.lr, betas=(0.9, 0.95)),
                "opt_v": torch.optim.Adam(critic.parameters(), lr=config.lr)}

    def __init__(self, config: TrainerConfig, env, motion: MotionLib, mdp: MDP, device: str,
                 run_dir: str | Path, provenance: dict, payload: dict | None = None,
                 writer=None, status_callback: Callable | None = None, learner: dict | None = None):
        config.validate()
        self.args, self.env, self.motion, self.mdp = config, env, motion, mdp
        self.device, self.run_dir, self.provenance = device, Path(run_dir), provenance
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.writer, self.status_callback = writer, status_callback
        self.K, self.Hh, self.HZ = config.goal_frames, config.hist, config.horizon
        networks.AMP_DTYPE = torch.bfloat16 if config.amp == "bf16" else None
        learner = self.build_learner(config, device) if learner is None else learner
        for name in ("wm", "pi", "critic", "opt_wm", "opt_pi", "opt_v"):
            setattr(self, name, learner[name])
        self.iteration, self.wall_offset, self.sim_steps, self.step_acc = 0, 0.0, 0, 0.0
        self.counters = {"world_updates": 0, "actor_updates": 0, "critic_updates": 0, "transitions": 0,
                         "collection_vector_steps": 0, "bootstrap_vector_steps": 0, "replay_rebuilds": 0}
        self.resumed = payload is not None
        if payload is not None:
            validate_checkpoint(payload, config, provenance)
            self.wm.load_state_dict(payload["wm"])
            self.pi.load_state_dict(payload["pi"])
            self.critic.load_state_dict(payload["critic"])
            self.opt_wm.load_state_dict(payload["opt_wm"])
            self.opt_pi.load_state_dict(payload["opt_pi"])
            self.opt_v.load_state_dict(payload["opt_v"])
            self.iteration, self.wall_offset = payload["iteration"], float(payload["wall_time"])
            self.sim_steps, self.step_acc = int(payload["sim_steps"]), float(payload["step_acc"])
            self.counters = dict(payload["counters"])
            _load_sampler_state(env, payload["sampler"])
            if payload.get("environment") is not None:
                if not hasattr(env, "load_checkpoint_env_state"):
                    raise ValueError("Environment cannot restore checkpoint domain randomization")
                env.load_checkpoint_env_state(payload["environment"])
            # Model/scene construction is allowed to consume RNG; restore only now.
            restore_rng_state(payload["rng"])
            env.reset(torch.arange(config.num_envs, device=device))
            if hasattr(env, "refresh"):
                env.refresh()
        self.buffer = ReplayBuffer(config.buffer_steps, config.num_envs, device)
        self.obs_hist = torch.zeros(config.num_envs, self.Hh, OBS_DIM, device=device)
        self.err_floor = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2),
                                    torch.full((3,), 5e-2), torch.full((NUM_J,), 3e-3), torch.full((NUM_J,), 5e-2))).to(device)
        compile_fn = torch.compile if config.compile else (lambda fn: fn)
        self.wm_rollout = compile_fn(self._wm_rollout)
        self.wm_err = compile_fn(self._wm_err)
        self.imag_step = compile_fn(self._imag_step)
        self.reward_term = compile_fn(self._reward_term)
        self.critic_input_c = compile_fn(self._critic_input)
        self.started_at = time.monotonic()
        self._in_iteration = False
        self._stats = {k: [] for k in ("r", "ep_len", "ep_ret", "term", "done")}
        self._agg = {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")}
        self._log_start, self._log_iteration = time.monotonic(), self.iteration
        self.profile = bool(int(os.environ.get("SM_PROFILE", "0")))

    @property
    def wall_time(self) -> float:
        return self.wall_offset + time.monotonic() - self.started_at

    @staticmethod
    def _requires_grad(module: nn.Module, flag: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(flag)

    @staticmethod
    def _finite(value: torch.Tensor, name: str) -> None:
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"Nonfinite {name}; stopping before the next optimizer step")

    def _wm_rollout(self, s, a, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(self.args.wm_window):
            S = self.wm.step(S, a[:, j], normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.wm.out_norm.std(), self.err_floor)
        e = (self.wm.state_error(S_hat, unflatten_state(s1)) / std) ** 2
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g):
        a = self.pi(o_hist, g).clamp(-20., 20.)
        S1 = self.wm.step(S, a, xi_n)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, self.mdp.policy_goal(S1, f1, self.K, noise=True)

    def _reward_term(self, S, f, a, a_prev):
        return self.mdp.reward(S, f, a, a_prev), self.mdp.soft_termination(S, f)

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def lr_at(self, iteration: int) -> float:
        if iteration >= self.args.lr_decay_iters:
            return self.args.lr * 0.03
        return self.args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * iteration / self.args.lr_decay_iters)))

    def wm_update(self):
        w = self.buffer.sample_windows(self.args.wm_batch, self.args.wm_window)
        S_hat = self.wm_rollout(w["s"], w["a"], w["xi"])
        loss, e_last = self.wm_err(S_hat, w["s1"], w["mask"])
        self._finite(loss, "world-model loss")
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        gradnorm = nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self._finite(gradnorm, "world-model gradient norm")
        self.opt_wm.step()
        self.counters["world_updates"] += 1
        m = w["mask"][:, -1]
        return loss.detach() / self.args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    def sample_valid_starts(self, batch: int):
        starts, hists, n = [], [], 0
        # The bounded guard detects invalid motion/replay inputs, without changing
        # upstream sampling for any successful batch.
        for _ in range(1000):
            s, h = self.buffer.sample_starts(2 * batch, self.Hh)
            f = s["f"]
            ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[:batch - n]
            starts.append({k: v[idx] for k, v in s.items()})
            hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
            if n >= batch:
                cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}
                return cat(starts), cat(hists)
        raise RuntimeError("Could not sample valid imagination starts from the replay/motion library")

    def policy_update(self):
        args, B, HZ, dev = self.args, self.args.pi_batch, self.HZ, self.device
        if self.profile:
            torch.cuda.synchronize()
            tq0 = time.monotonic()
        s, h = self.sample_valid_starts(B)
        S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = normalize_xi(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = self.mdp.add_noise(o_hist)
        self._requires_grad(self.wm, False)
        self._requires_grad(self.critic, False)
        try:
            g0 = self.mdp.policy_goal(S, f, self.K, noise=True)
            g, S0 = g0, S
            Ss, As, Aps, Fs, Gs = [], [], [], [], []
            for _ in range(HZ):
                Aps.append(a_prev)
                S, a_prev, o_hist, f, g = self.imag_step(S, o_hist, a_prev, f, xi, xi_n, g)
                Ss.append(S)
                As.append(a_prev)
                Fs.append(f)
                Gs.append(g)
            flat = lambda xs: torch.stack(xs).flatten(0, 1)
            S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
            f_all = flat(Fs)
            r, d = self.reward_term(S_all, f_all, flat(As), flat(Aps))
            r, d = r.view(HZ, B), d.view(HZ, B)
            alive = torch.cumprod(1 - d, 0)
            c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
            disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
            J = (disc * c_t * r).sum(0)
            c = alive[-1]
            r_sum = (c_t * r).detach().sum(0)
            rews, dones = r.detach(), d.detach()
            if not args.no_critic:
                J = J + (args.gamma ** HZ) * c * self.critic(self._critic_input(S, f, xi_n, g))
            loss = -J.mean()
            self._finite(loss, "policy loss")
            if self.profile:
                torch.cuda.synchronize()
                tq1 = time.monotonic()
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            if self.profile:
                torch.cuda.synchronize()
                tq2 = time.monotonic()
            gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
            nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
            self._finite(gn, "policy gradient norm")
            self.opt_pi.step()
            self.counters["actor_updates"] += 1
        finally:
            self._requires_grad(self.wm, True)
            self._requires_grad(self.critic, True)
        # GAE(lambda) targets over the same imagined transitions as upstream.
        v_loss = torch.zeros((), device=dev)
        if not args.no_critic:
            with torch.no_grad():
                S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
                f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
                g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
                xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
                X = self.critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
            self.critic.norm.update(X)
            with torch.no_grad():
                V = self.critic(X)
                R = V[-1]
                targets = []
                for t in range(HZ - 1, -1, -1):
                    R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
                    targets.append(R)
                targets = torch.stack(targets[::-1])
            Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
            n = Xf.shape[0]
            mb = n // args.critic_minibatches
            for _ in range(args.critic_epochs):
                perm = torch.randperm(n, device=dev)
                for i in range(args.critic_minibatches):
                    idx = perm[i * mb:(i + 1) * mb]
                    v_loss = ((self.critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                    self._finite(v_loss, "critic loss")
                    self.opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    vgn = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                    self._finite(vgn, "critic gradient norm")
                    self.opt_v.step()
                    self.counters["critic_updates"] += 1
        if self.profile:
            torch.cuda.synchronize()
            print(f"[prof] imagine fwd {1e3 * (tq1 - tq0):.0f} ms | bwd {1e3 * (tq2 - tq1):.0f} ms | critic {1e3 * (time.monotonic() - tq2):.0f} ms", flush=True)
        return loss.detach(), v_loss.detach(), (r_sum / HZ / 0.1).mean(), gn.detach(), c.mean().detach()

    @torch.no_grad()
    def collect(self, n_steps: int) -> None:
        for _ in range(n_steps):
            S = self.env.state()
            o = self.mdp.add_noise(self.mdp.obs(S, self.env.a_prev, self.env.xi, self.env.f))
            fresh = self.env.ep_step == 0
            self.obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(self.obs_hist),
                                        torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = self.mdp.policy_goal(S, self.env.f, self.K, noise=True)
            self.pi.obs_norm.update(o)
            self.pi.goal_norm.update(g)
            a = self.pi(self.obs_hist, g)
            a = torch.clamp(a + self.args.action_noise * torch.randn_like(a), -20, 20)
            self._finite(a, "collection action")
            out = self.env.step(a)
            self._finite(out["s1"], "simulator transition")
            self._finite(out["r"], "simulator reward")
            self.buffer.add(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            self.wm.in_norm.update(self.wm.inputs(S0, out["a"], normalize_xi(out["xi"])))
            self.wm.out_norm.update(self.wm.targets(S0, S1))
            self.sim_steps += self.args.num_envs
            self.counters["transitions"] += self.args.num_envs
            self.counters["collection_vector_steps"] += 1
            self._stats["r"].append(out["r"].mean() / 0.1)
            if "ep_len" in out:
                self._stats["ep_len"].append(out["ep_len"].mean())
                self._stats["ep_ret"].append(out["ep_ret_norm"].mean())
                self._stats["term"].append(out["term"].float().sum())
                self._stats["done"].append(out["done"].float().sum())

    def emit(self, event: str, **values) -> None:
        row = {"timestamp": utc_now(), "event": event, "iteration": self.iteration, "counters": dict(self.counters), **values}
        with (self.run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
        if self.writer:
            for name, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.writer.add_scalar(f"{event}/{name}", value, self.iteration)
            for name, value in self.counters.items():
                self.writer.add_scalar("counters/" + name, value, self.iteration)

    def checkpoint(self, reason: str, numbered: bool = True) -> Path:
        if self._in_iteration:
            raise RuntimeError("Cannot checkpoint partial optimizer work")
        state = {"format": CHECKPOINT_FORMAT, "schema_version": CHECKPOINT_VERSION, "cursor": "iteration_boundary",
                 "wm": self.wm.state_dict(), "pi": self.pi.state_dict(), "critic": self.critic.state_dict(),
                 "opt_wm": self.opt_wm.state_dict(), "opt_pi": self.opt_pi.state_dict(), "opt_v": self.opt_v.state_dict(),
                 "iteration": self.iteration, "wall_time": self.wall_time, "sim_steps": self.sim_steps,
                 "args": dataclasses.asdict(self.args), "config": dataclasses.asdict(self.args), "saved_at": utc_now(),
                 "rng": capture_rng_state(), "sampler": _sampler_state(self.env), "counters": dict(self.counters),
                 "environment": _cpu_copy(self.env.checkpoint_env_state()) if hasattr(self.env, "checkpoint_env_state") else None,
                 "step_acc": self.step_acc, "provenance": self.provenance, "reason": reason,
                 "replay_resume_policy": "rebuild replay and physical episodes; restore optimizer, normalizers, sampler, RNG and counters"}
        validate_checkpoint(state, self.args, self.provenance)
        path = self.run_dir / (f"ckpt_{self.iteration:06d}.pt" if numbered else "last.pt")
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        try:
            with temporary.open("wb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
            if numbered:
                last = self.run_dir / "last.pt"
                link = last.with_name(last.name + f".{os.getpid()}.tmp")
                try:
                    link.unlink(missing_ok=True)
                    try:
                        os.link(path, link)
                    except OSError:
                        shutil.copyfile(path, link)
                    os.replace(link, last)
                finally:
                    link.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                descriptor = os.open(self.run_dir, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            temporary.unlink(missing_ok=True)
        if self.writer:
            self.writer.flush()
        self.emit("checkpoint", path=str(path), reason=reason)
        return path

    def _status(self, stage: str, **extra) -> None:
        if self.status_callback:
            self.status_callback(stage=stage, iteration=self.iteration, counters=dict(self.counters), wall_time=self.wall_time, **extra)

    def _log(self, lr: float) -> None:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))
        elapsed = time.monotonic() - self._log_start
        ips = (self.iteration - self._log_iteration) / max(elapsed, 1e-9)
        term_frac = sum(float(v) for v in self._stats["term"]) / max(sum(float(v) for v in self._stats["done"]), 1)
        metrics = {"wall_h": self.wall_time / 3600, "sim_steps": self.sim_steps, "wm_loss": mean(self._agg["wm"]),
                   "wm_err8": mean(self._agg["wm8"]), "pi_loss": mean(self._agg["pi"]), "v_loss": mean(self._agg["v"]),
                   "imag_rew": mean(self._agg["ir"]), "pi_gradnorm": mean(self._agg["gn"]), "imag_survival": mean(self._agg["surv"]),
                   "sim_rew": mean(self._stats["r"]), "ep_len": mean(self._stats["ep_len"]), "ep_ret_norm": mean(self._stats["ep_ret"]),
                   "term_frac": term_frac, "it_per_s": ips, "lr": lr}
        path = self.run_dir / "train_log.csv"
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a") as f:
            if new:
                f.write("iteration," + ",".join(metrics) + "\n")
            f.write(str(self.iteration) + "," + ",".join(f"{v:.9g}" for v in metrics.values()) + "\n")
        self.emit("training", **metrics)
        self._stats = {k: [] for k in self._stats}
        self._agg = {k: [] for k in self._agg}
        self._log_start, self._log_iteration = time.monotonic(), self.iteration

    def run(self, verify_iterations: int = 0, stop_requested: Callable[[], bool] = lambda: False) -> str:
        if verify_iterations < 0:
            raise ValueError("verify_iterations must be nonnegative")
        if self.iteration >= self.args.iterations:
            raise ValueError("Set a larger --iterations target to resume")
        self._status("bootstrap_replay")
        # This is unconditional: upstream skips bootstrap when start_it > 0 and
        # immediately samples an empty buffer.  No replay is serialized here.
        self.collect(self.args.warmup_steps)
        self.counters["bootstrap_vector_steps"] += self.args.warmup_steps
        self.counters["replay_rebuilds"] += 1
        self.emit("resume" if self.resumed else "initialized", replay_steps=self.buffer.size,
                  replay_resume_policy="rebuild replay and physical episodes")
        # A crash during the first long compilation still leaves a usable state.
        self.checkpoint("bootstrap_complete", numbered=False)
        initial_iteration = self.iteration
        self._log_start, self._log_iteration = time.monotonic(), self.iteration
        if stop_requested():
            self.checkpoint("interrupted")
            return "interrupted"
        self._status("training")
        while self.iteration < self.args.iterations:
            self._in_iteration = True
            it = self.iteration
            tick = time.monotonic()
            lr = self.lr_at(it)
            for optimizer in (self.opt_wm, self.opt_pi, self.opt_v):
                for group in optimizer.param_groups:
                    group["lr"] = lr
            self.step_acc += 1.0 / self.args.utd
            n = int(self.step_acc)
            self.step_acc -= n
            self.collect(n)
            for _ in range(self.args.wm_batches):
                loss, e8 = self.wm_update()
            self._agg["wm"].append(loss)
            self._agg["wm8"].append(e8)
            if it >= self.args.wm_only_iters:
                pl, vl, ir, gn, surv = self.policy_update()
                for name, value in zip(("pi", "v", "ir", "gn", "surv"), (pl, vl, ir, gn, surv)):
                    self._agg[name].append(value)
            self.iteration += 1
            self._in_iteration = False
            self._status("training", iteration_seconds=time.monotonic() - tick)
            bounded = bool(verify_iterations and self.iteration - initial_iteration >= verify_iterations)
            stopping = bool(stop_requested())
            final = self.iteration == self.args.iterations
            if self.iteration % self.args.log_every == 0 or bounded or stopping or final:
                self._log(lr)
            if self.iteration % self.args.ckpt_every == 0 or bounded or stopping or final:
                self.checkpoint("interrupted" if stopping else "verification_complete" if bounded else "training_complete" if final else "periodic")
            if stopping:
                return "interrupted"
            if bounded:
                return "verification_complete"
        return "training_complete"


class _GlobalDriftAccumulator:
    """Frame-weighted global tracking errors, with one small XY history for p95."""

    def __init__(self, motion: MotionLib, mdp: MDP, max_steps: int):
        self.motion, self.mdp = motion, mdp
        self.count = len(motion.names)
        self.device = motion.root_p.device
        self.xy_history = torch.full((self.count, max(max_steps, 1)), float("nan"), device=self.device)
        self.n = torch.zeros(self.count, device=self.device)
        self.sum_xy = torch.zeros(self.count, device=self.device)
        self.sum_xyz = torch.zeros(self.count, device=self.device)
        self.sum_yaw = torch.zeros(self.count, device=self.device)
        self.sum_body = torch.zeros(self.count, device=self.device)
        self.exceed = torch.zeros(self.count, device=self.device)
        self.final_xy = torch.zeros(self.count, device=self.device)
        self.max_xy = torch.zeros(self.count, device=self.device)
        self.crossed = torch.zeros(self.count, dtype=torch.bool, device=self.device)
        self.first_cross_s = torch.zeros(self.count, device=self.device)

    @torch.no_grad()
    def update(self, S1, f1: torch.Tensor, active: torch.Tensor) -> None:
        """Record a poststep state against its same-frame reference for active clips."""
        p, R = S1[0], S1[1]
        starts = self.motion.clip_start
        local_frame = f1 - starts
        local_step = local_frame - 1
        valid = active & (local_step >= 0) & (local_step < self.xy_history.shape[1])
        if not bool(valid.any()):
            return

        rp, rR = self.motion.root_p[f1], self.motion.root_R[f1]
        e_xy = torch.linalg.vector_norm(p[..., :2] - rp[..., :2], dim=-1)
        e_xyz = torch.linalg.vector_norm(p - rp, dim=-1)
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        ref_yaw = torch.atan2(rR[..., 1, 0], rR[..., 0, 0])
        yaw_error = torch.atan2(torch.sin(yaw - ref_yaw), torch.cos(yaw - ref_yaw)).abs() * (180.0 / math.pi)
        body_p = self.mdp.kin.forward(*S1)[0]
        body_error = torch.linalg.vector_norm(body_p - self.motion.body_p[f1], dim=-1).mean(-1)

        ids = valid.nonzero(as_tuple=False).squeeze(-1)
        step_ids = local_step[ids]
        self.xy_history[ids, step_ids] = e_xy[ids]
        self.n += valid.float()
        self.sum_xy += torch.where(valid, e_xy, 0.0)
        self.sum_xyz += torch.where(valid, e_xyz, 0.0)
        self.sum_yaw += torch.where(valid, yaw_error, 0.0)
        self.sum_body += torch.where(valid, body_error, 0.0)
        is_over = valid & (e_xy > 0.3)
        self.exceed += is_over.float()
        self.final_xy = torch.where(valid, e_xy, self.final_xy)
        self.max_xy = torch.maximum(self.max_xy, torch.where(valid, e_xy, 0.0))
        first = is_over & ~self.crossed
        self.first_cross_s = torch.where(first, local_frame.float() * CONTROL_DT, self.first_cross_s)
        self.crossed |= is_over

    @torch.no_grad()
    def summary(self) -> tuple[dict, list[dict]]:
        totals = self.n.sum().clamp(min=1)
        observed = self.xy_history[torch.isfinite(self.xy_history)]
        per_clip = []
        for i in range(self.count):
            n = int(self.n[i].item())
            xy_values = self.xy_history[i, :].reshape(-1)
            xy_values = xy_values[torch.isfinite(xy_values)]
            p95 = torch.quantile(xy_values, 0.95) if n else torch.zeros((), device=self.device)
            per_clip.append({
                "mean_root_xy_error_m": float((self.sum_xy[i] / max(n, 1)).item()),
                "mean_root_xyz_error_m": float((self.sum_xyz[i] / max(n, 1)).item()),
                "final_root_xy_error_m": float(self.final_xy[i].item()),
                "max_root_xy_error_m": float(self.max_xy[i].item()),
                "p95_root_xy_error_m": float(p95.item()),
                "mean_abs_yaw_error_deg": float((self.sum_yaw[i] / max(n, 1)).item()),
                "first_root_xy_error_over_0_3m_s": float(self.first_cross_s[i].item()) if self.crossed[i] else None,
                "fraction_root_xy_error_over_0_3m": float((self.exceed[i] / max(n, 1)).item()),
                "mean_tracked_body_error_m": float((self.sum_body[i] / max(n, 1)).item()),
            })
        aggregate_first = self.first_cross_s[self.crossed]
        aggregate = {
            "mean_root_xy_error_m": float((self.sum_xy.sum() / totals).item()),
            "mean_root_xyz_error_m": float((self.sum_xyz.sum() / totals).item()),
            "final_root_xy_error_m": float(self.final_xy.mean().item()),
            "max_root_xy_error_m": float(observed.max().item()) if observed.numel() else 0.0,
            "p95_root_xy_error_m": float(torch.quantile(observed, 0.95).item()) if observed.numel() else 0.0,
            "mean_abs_yaw_error_deg": float((self.sum_yaw.sum() / totals).item()),
            "mean_first_root_xy_error_over_0_3m_s": float(aggregate_first.mean().item()) if aggregate_first.numel() else None,
            "clips_crossing_root_xy_0_3m": int(aggregate_first.numel()),
            "fraction_root_xy_error_over_0_3m": float((self.exceed.sum() / totals).item()),
            "mean_tracked_body_error_m": float((self.sum_body.sum() / totals).item()),
        }
        return aggregate, per_clip


@torch.no_grad()
def evaluate_policy(env, motion: MotionLib, mdp: MDP, payload: dict, device: str,
                    stop_requested: Callable[[], bool] = lambda: False,
                    progress_callback: Callable[[dict], None] | None = None) -> dict:
    """Upstream Appendix F.1 evaluation, one environment per complete motion.

    When supplied, ``progress_callback`` receives a progress dictionary about
    every five seconds and once all clips finish. The default keeps existing
    caller arguments and adds root/global tracking drift metrics to the result.
    """
    validate_checkpoint(payload)
    config = TrainerConfig(**payload["config"])
    networks.AMP_DTYPE = torch.bfloat16 if config.amp == "bf16" else None
    count = len(motion.names)
    if env.N != count:
        raise ValueError("Evaluation requires one environment per motion")
    pi = Policy(OBS_DIM, goal_dim(config.goal_frames), hist=config.hist).to(device)
    pi.load_state_dict(payload["pi"])
    pi.eval()
    ids = torch.arange(count, device=device)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start.clone())
    if hasattr(env, "refresh"):
        env.refresh()
    clip_end = motion.clip_end.clone()
    ret = torch.zeros(count, device=device)
    steps = torch.zeros(count, device=device)
    total_steps = max(int(motion.clip_len.max().item()) - 1, 0)
    drift = _GlobalDriftAccumulator(motion, mdp, total_steps)
    history = None
    eval_started = time.monotonic()
    last_progress = eval_started
    # A finite guard avoids hanging if a simulator adapter fails to finish clips.
    for step in range(int(motion.clip_len.max().item()) + 1):
        if bool(env.done_eval.all()):
            break
        if stop_requested():
            raise InterruptedError("Evaluation interrupted")
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi, env.f)
        history = o.unsqueeze(1).repeat(1, config.hist, 1) if history is None else torch.cat((history[:, 1:], o.unsqueeze(1)), 1)
        action = pi(history, mdp.policy_goal(S, env.f, config.goal_frames, noise=False))
        VibedTrainer._finite(action, "evaluation action")
        alive = ~env.done_eval.clone()
        out = env.step(action)
        VibedTrainer._finite(out["r"], "evaluation reward")
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        # `step` returns the pretransition frame in out['f']; S1 is at f + 1.
        # Mask with the pre-step active set so completed clips contribute their
        # final transition once and never contribute later simulator drift.
        f1 = torch.minimum(out["f"] + 1, clip_end)
        drift.update(unflatten_state(out["s1"]), f1, alive)
        env.f = torch.minimum(env.f, clip_end - 1)
        now = time.monotonic()
        all_done = bool(env.done_eval.all())
        if progress_callback is not None and (all_done or now - last_progress >= 5.0):
            completed = env.done_eval
            normalized = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
            completed_count = int(completed.sum().item())
            progress_callback({
                "iteration": payload["iteration"],
                "steps_completed": step + 1,
                "steps_total": total_steps,
                "motions_completed": completed_count,
                "motion_count": count,
                "elapsed_seconds": now - eval_started,
                "completed_norm_return_mean": float(normalized[completed].mean().item()) if completed_count else None,
            })
            last_progress = now
    if not bool(env.done_eval.all()):
        raise RuntimeError("Evaluation exceeded full motion lengths without finishing")
    norm = ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)
    drift_aggregate, drift_per_clip = drift.summary()
    per_clip = {}
    for i, name in enumerate(motion.names):
        per_clip[name] = {"normalized_return": float(norm[i]), "steps": int(steps[i]),
                          "planned_steps": int(motion.clip_len[i] - 1),
                          "failed": bool(env.failed_eval[i]), **drift_per_clip[i]}
    return {"protocol": "all motions once from first frame; full reference length; no noise or randomization",
            "iteration": payload["iteration"], "wall_time": payload["wall_time"], "saved_at": payload["saved_at"],
            "evaluated_at": utc_now(), "motion_count": count, "norm_return": norm.mean().item(),
            "norm_return_framew": (ret.sum() / ((motion.clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
            "n_failed": int(env.failed_eval.sum().item()),
            "failed": [motion.names[i] for i in env.failed_eval.nonzero().flatten().tolist()],
            **drift_aggregate, "per_clip": per_clip}
