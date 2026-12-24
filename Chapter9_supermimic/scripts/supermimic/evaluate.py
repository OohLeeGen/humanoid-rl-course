"""Evaluate one checkpoint with the position-feedback task."""

import sys

from train import cli


if __name__ == "__main__":
    cli([*sys.argv[1:], "--evaluate"])
