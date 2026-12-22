"""List this project's Gymnasium task."""

import gymnasium as gym

import _project
from supermimic.tasks.direct.supermimic import TASK_ID


if __name__ == "__main__":
    spec = gym.spec(TASK_ID)
    print(f"{spec.id}\n{spec.entry_point}\n{spec.kwargs['env_cfg_entry_point']}")
