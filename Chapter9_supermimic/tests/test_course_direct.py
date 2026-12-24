"""CPU checks for the dataset, clip boundaries and world model replay masks."""
from pathlib import Path
import torch
import numpy as np
from supermimic.paths import PROJECT_ROOT
from supermimic.tasks.direct.supermimic import TASK_ID
from supermimic.tasks.direct.supermimic.kinematics import TienkungKinematics
from supermimic.tasks.direct.supermimic.motion import MotionLib
from supermimic.tasks.direct.supermimic.buffer import ReplayBuffer


def test_course_materials():
    assert TASK_ID == "Isaac-SuperMimic-Direct-v0"
    assert len(list((PROJECT_ROOT / "data/motions").glob("*.csv"))) == 40
    asset = PROJECT_ROOT / "data/assets/Tienkung2Pro"
    assert (asset / "Tienkung2Pro.usd").is_file()
    for name in ("base", "physics", "robot", "sensor"):
        assert (asset / "configuration" / f"Tienkung2Pro_{name}.usd").is_file()


def test_one_second_has_fifty_transitions(tmp_path: Path):
    raw = np.zeros((31, 37))
    raw[:, 6] = 1.
    raw[:, 0] = np.arange(31) / 30.
    np.savetxt(tmp_path / "one.csv", raw, delimiter=",")
    m = MotionLib.from_dir(str(tmp_path), TienkungKinematics("cpu"), "cpu")
    assert m.clip_len.tolist() == [51] and m.bin_start.tolist() == [0]
    goal = m.goal(torch.tensor([49]), 2).reshape(2, 75)
    torch.testing.assert_close(goal[0, 9], torch.tensor(1.0))
    assert not goal[1, 9:15].count_nonzero() and not goal[1, 45:].count_nonzero()


def test_replay_keeps_terminal_transition_before_reset():
    b = ReplayBuffer(4, 1, "cpu")
    b.data["done"][:, 0] = torch.tensor([False, True, False, False])
    b.size = 4
    assert b.sample_windows(1, 4)["mask"].tolist() == [[1., 1., 0., 0.]]
