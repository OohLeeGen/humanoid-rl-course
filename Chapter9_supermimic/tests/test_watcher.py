import json
from pathlib import Path
import sys


import watch as watcher


def test_watch_evaluation_argv_preserves_training_motion_directory(tmp_path):
    root = tmp_path / "project root"
    motion_dir = root / "custom motion set"
    checkpoint = root / "runs" / "train" / "ckpt_000100.pt"

    argv = watcher._evaluation_argv(sys.executable, root, "train_eval_000100", checkpoint, motion_dir)

    assert argv == [
        sys.executable,
        str(root / "scripts/supermimic/evaluate.py"),
        "--root", str(root),
        "--run-id", "train_eval_000100",
        "--resume", str(checkpoint),
        "--headless",
        "--motion-dir", str(motion_dir),
    ]


def test_watch_evaluation_argv_can_omit_default_motion_directory(tmp_path):
    argv = watcher._evaluation_argv(sys.executable, tmp_path, "run_eval_000001", tmp_path / "last.pt", None)

    assert "--motion-dir" not in argv


def test_watcher_resolves_saved_relative_motion_directory(tmp_path):
    provenance = tmp_path / "run" / "provenance.json"
    provenance.parent.mkdir()
    provenance.write_text(json.dumps({"motion_directory": "data/raw/custom motion"}))

    result = watcher._saved_motion_directory(tmp_path, provenance)

    assert result == (tmp_path / "data/raw/custom motion").resolve()


def test_watcher_preserves_saved_absolute_motion_directory(tmp_path):
    motion_dir = tmp_path / "mounted motion set"
    provenance = tmp_path / "run" / "provenance.json"
    provenance.parent.mkdir()
    provenance.write_text(json.dumps({"motion_directory": str(motion_dir)}))

    assert watcher._saved_motion_directory(tmp_path, provenance) == motion_dir.resolve()
