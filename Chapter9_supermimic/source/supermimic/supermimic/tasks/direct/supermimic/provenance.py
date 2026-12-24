"""Fingerprint the simulator assets, reference motions, and training implementation."""

import hashlib
import json
from pathlib import Path

from supermimic.paths import PROJECT_ROOT

CHECKPOINT_IDENTITY_FIELDS = ('upstream_commit', 'dataset_sha256', 'implementation_sha256', 'backend')

# The Tienkung rename changed the asset paths, USD names, and file hashes.
# Allow the exact earlier checkpoint identity for each audited motion dataset.
_RENAMED_UPSTREAM_COMMIT = 'ee0608f917d08a591356b9bdc7d94bd949157341'
_RENAMED_IMPLEMENTATION = '6f6c4375d27f9d6908cc07c1810c1a03c56a024bfdf71940099cbbc699131777'
_PRE_RENAME_CHECKPOINTS = {
    '38beeca2a3c5aa5ea2d44d74420b953a98dd3639b8ab3928694ad82d7c925763':
        '62f65937d24aaae0065f9459d095963d453d0ecbc03b2c8bfaa69f133cd93ed6',
    '135c9930eadcf80171c7b2ac460516f661b3adbb193355f727c9bfa7e01819af':
        'c4add9c8c9c8105987ad3d537fa7434fc0ca8e700cea10db14d689557d1f0718',
}


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def manifest_hash(manifest: dict) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_identity(provenance: dict) -> str:
    return manifest_hash({key: provenance.get(key) for key in CHECKPOINT_IDENTITY_FIELDS})


def motion_hashes(directory: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in sorted(directory.glob('*.csv'))}


def select_motion_directory(root: Path, explicit: str | Path | None = None, checkpoint: dict | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    corrected = root / 'data/motions'
    if checkpoint is None:
        return corrected

    provenance = checkpoint['provenance']
    previous = Path(provenance['motion_directory']).expanduser()
    for directory in dict.fromkeys((corrected, previous)):
        if directory.is_dir() and motion_hashes(directory) == provenance['motions_sha256']:
            return directory.resolve()
    raise FileNotFoundError('The checkpoint reference motions are unavailable. Supply the original files using --motion-dir.')


def implementation_hashes(project: Path = PROJECT_ROOT) -> dict[str, str]:
    task = project / 'source/supermimic/supermimic/tasks/direct/supermimic'
    scripts = project / 'scripts/supermimic'
    paths = [path for path in task.rglob('*.py') if path.name != 'provenance.py']
    paths.extend(scripts.glob('*.py'))
    paths.append(project / 'source/supermimic/supermimic/paths.py')
    return {str(path.relative_to(project)): sha256(path) for path in sorted(paths)}


def provenance_for_run(root: Path, motion_dir: Path, upstream_commit: str) -> dict:
    motions = motion_hashes(motion_dir)
    if not motions:
        raise ValueError(f'No raw reference CSV motions found in {motion_dir}')
    asset_dir = root / 'data/assets/Tienkung2Pro'
    robot_dir = root / 'data/raw/robot_description/Tienkung2Pro'
    required = (
        asset_dir / 'Tienkung2Pro.usd',
        asset_dir / 'kinematic_spec.json',
        robot_dir / 'urdf/Tienkung2.0_pro_urdf.urdf',
        robot_dir / 'source_manifest.json',
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Required Tienkung2Pro provenance input missing: {path}')
    assets = {str(path.relative_to(root)): sha256(path) for path in sorted(asset_dir.rglob('*')) if path.is_file()}
    assets.update({str(path.relative_to(root)): sha256(path) for path in required[2:]})
    sources = implementation_hashes()
    implementation = manifest_hash(sources)
    dataset = manifest_hash({'motions': motions, 'assets': assets})
    previous_checkpoint = None
    if upstream_commit == _RENAMED_UPSTREAM_COMMIT and implementation == _RENAMED_IMPLEMENTATION:
        previous_checkpoint = _PRE_RENAME_CHECKPOINTS.get(dataset)
    return {
        'upstream_repository': 'https://github.com/zita-ch/supermimic_vibed',
        'upstream_commit': upstream_commit,
        'backend': 'Isaac Lab 2.3 Tienkung2Pro / PhysX adaptation',
        'motion_directory': str(motion_dir),
        'motion_count': len(motions),
        'motions_sha256': motions,
        'assets_sha256': assets,
        'dataset_sha256': dataset,
        'source_sha256': sources,
        'implementation_sha256': implementation,
        'compatible_checkpoint_sha256': [previous_checkpoint] if previous_checkpoint else [],
        'algorithm': 'Position-feedback SuperMimic with actor-relative pelvis tracking error',
        'resume_policy': 'Restore learner, sampler and RNG state; rebuild replay and physical episodes',
    }
