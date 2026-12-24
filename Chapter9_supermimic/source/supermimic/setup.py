"""Editable package metadata for the Isaac Lab extension."""

from pathlib import Path
import tomllib

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
with (root / 'config/extension.toml').open('rb') as stream:
    metadata = tomllib.load(stream)['package']

setup(
    name='supermimic',
    version=metadata['version'],
    description=metadata['description'],
    packages=find_packages(),
    python_requires='>=3.11',
    zip_safe=False,
)
