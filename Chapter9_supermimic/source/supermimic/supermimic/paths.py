"""Paths shared by the SuperMimic task and script entry points."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CORRECTED_MOTIONS = PROJECT_ROOT / "data/motions"
