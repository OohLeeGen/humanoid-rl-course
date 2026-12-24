"""Hyperparameters from the position-feedback training run."""

import dataclasses
import math

@dataclasses.dataclass(frozen=True)
class TrainerConfig:
    num_envs: int = 4096
    iterations: int = 320_000
    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    goal_frames: int = 10
    hist: int = 10
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    no_critic: bool = False
    warmup_steps: int = 64
    wm_only_iters: int = 500
    lr_decay_iters: int = 250_000
    ckpt_every: int = 2000
    log_every: int = 50
    seed: int = 0
    amp: str = "bf16"
    compile: bool = True

    def validate(self) -> None:
        positive = ("num_envs", "iterations", "buffer_steps", "horizon", "goal_frames", "hist", "wm_window",
                    "wm_batches", "wm_batch", "pi_batch", "critic_epochs", "critic_minibatches", "warmup_steps",
                    "lr_decay_iters", "ckpt_every", "log_every")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.wm_only_iters < 0 or self.seed < 0:
            raise ValueError("wm_only_iters and seed must be nonnegative")
        if not math.isfinite(self.utd) or self.utd <= 0:
            raise ValueError("utd must be finite and positive")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not 0 < self.gamma < 1 or not 0 <= self.lam <= 1:
            raise ValueError("gamma must be in (0,1), lambda in [0,1]")
        if not math.isfinite(self.action_noise) or self.action_noise < 0:
            raise ValueError("action_noise must be finite and nonnegative")
        if self.amp not in ("none", "bf16"):
            raise ValueError("amp must be none or bf16")
        if min(self.buffer_steps, self.warmup_steps) < max(self.hist, self.wm_window):
            raise ValueError("buffer_steps and warmup_steps must be at least max(hist, wm_window)")
        if self.horizon * self.pi_batch < self.critic_minibatches:
            raise ValueError("critic_minibatches exceeds the imagined transition count")


def add_training_arguments(parser) -> None:
    """Add the original CLI hyperparameters, accepting both spelling conventions."""
    defaults = TrainerConfig()
    for field in dataclasses.fields(defaults):
        name, default = field.name, getattr(defaults, field.name)
        if name == "compile":
            parser.add_argument("--no-compile", "--no_compile", dest="compile", action="store_false", default=True,
                                help="Debug only: run the upstream functions without torch.compile")
            continue
        flags = ["--" + name]
        if "_" in name:
            flags.append("--" + name.replace("_", "-"))
        if isinstance(default, bool):
            parser.add_argument(*flags, dest=name, action="store_true", default=default)
        elif name == "amp":
            parser.add_argument(*flags, choices=("none", "bf16"), default=default)
        else:
            parser.add_argument(*flags, dest=name, type=type(default), default=default)


def config_from_args(args) -> TrainerConfig:
    config = TrainerConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(TrainerConfig)})
    config.validate()
    return config
