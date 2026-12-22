"""Register the position-feedback Tienkung tracking task."""

import gymnasium as gym

TASK_ID = "Isaac-SuperMimic-Direct-v0"

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.supermimic_env:SuperMimicEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.supermimic_env_cfg:SuperMimicEnvCfg",
        "supermimic_cfg_entry_point": f"{__name__}.agents:TrainerConfig",
    },
)
