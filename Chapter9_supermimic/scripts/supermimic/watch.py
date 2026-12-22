"""Evaluate numbered Tienkung2Pro checkpoints in a separate process."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import _project
from supermimic.paths import PROJECT_ROOT


def _evaluation_argv(python_executable: str, root: Path, eval_id: str, checkpoint: Path,
                     motion_dir: Path | None) -> list[str]:
    argv = [python_executable, str(root / 'scripts/supermimic/evaluate.py'),
            '--root', str(root), '--run-id', eval_id, '--resume', str(checkpoint),
            '--headless']
    if motion_dir is not None:
        argv += ['--motion-dir', str(motion_dir)]
    return argv


def _saved_motion_directory(root: Path, provenance_path: Path) -> Path:
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Training provenance is missing: {provenance_path}")
    provenance = json.loads(provenance_path.read_text())
    saved_motion_dir = provenance.get('motion_directory')
    if not isinstance(saved_motion_dir, str) or not saved_motion_dir:
        raise ValueError(f"Training provenance has no motion_directory: {provenance_path}")
    motion_dir = Path(saved_motion_dir).expanduser()
    return motion_dir.resolve() if motion_dir.is_absolute() else (root / motion_dir).resolve()


def _update_best_tracking(run: Path, checkpoint: Path, result: dict) -> bool:
    """Select minimum mean XY drift only among full, zero-termination evaluations."""
    clips = result.get('per_clip', {})
    error = result.get('mean_root_xy_error_m')
    if (result.get('n_failed') != 0 or not clips or len(clips) != result.get('motion_count')
            or error is None or not math.isfinite(error)
            or any(c.get('failed') or c.get('steps') != c.get('planned_steps') for c in clips.values())):
        return False
    path = run / 'best_tracking_evaluation.json'
    if path.exists():
        old = json.loads(path.read_text())
        if (error, -result['norm_return']) >= (old['mean_root_xy_error_m'], -old['norm_return']):
            _sync_tracking_link(run, old)
            return False
    record = dict(result, checkpoint=str(checkpoint), selection='minimum mean_root_xy_error_m among fully completed zero-failure evaluations; return breaks ties')
    temp = run / '.best_tracking_evaluation.json.tmp'
    temp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(temp, path)
    _sync_tracking_link(run, record)
    return True


def _sync_tracking_link(run: Path, record: dict) -> None:
    winner = Path(record['checkpoint']).name
    if not (run / winner).is_file():
        raise FileNotFoundError(f"Selected tracking checkpoint missing: {run / winner}")
    target = run / 'best_tracking.pt'
    if target.is_symlink() and target.resolve() == (run / winner).resolve():
        return
    link = run / '.best_tracking.pt.tmp'
    link.unlink(missing_ok=True)
    link.symlink_to(winner)
    os.replace(link, target)


def _repair_tracking_selection(run: Path) -> None:
    """Recover pointer/metadata after interruption and include cached evaluations."""
    record = run / 'best_tracking_evaluation.json'
    if record.exists():
        _sync_tracking_link(run, json.loads(record.read_text()))
    for sidecar in sorted(run.glob('ckpt_*.evaluation.json')):
        checkpoint = sidecar.with_suffix('').with_suffix('.pt')
        if checkpoint.is_file():
            _update_best_tracking(run, checkpoint, json.loads(sidecar.read_text()))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(PROJECT_ROOT))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--poll-seconds', type=float, default=30.)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id:
        parser.error('run-id must be a single path component')
    root = Path(args.root).resolve()
    run = root / 'runs' / args.run_id
    provenance_path = run / 'provenance.json'
    motion_dir = _saved_motion_directory(root, provenance_path)
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (run / '.evaluation-watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(str(run / 'tensorboard'))
    _repair_tracking_selection(run)
    stop = False
    child = None

    def halt(signum, frame):
        nonlocal stop
        stop = True
        if child is not None and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, halt)
    signal.signal(signal.SIGINT, halt)
    best_path = run / 'best_evaluation.json'
    best = json.loads(best_path.read_text()).get('norm_return', -float('inf')) if best_path.exists() else -float('inf')
    failures = set()
    try:
        while not stop:
            for checkpoint in sorted(run.glob('ckpt_*.pt')):
                if stop:
                    break
                result_path = checkpoint.with_suffix('.evaluation.json')
                if result_path.exists() or checkpoint.name in failures:
                    continue
                iteration = int(checkpoint.stem.split('_')[1])
                eval_id = f'{args.run_id}_eval_{iteration:06d}'
                target = root / 'runs' / eval_id
                # Never reuse an existing incomplete run directory.
                if target.exists() and not (target / 'evaluation.json').exists():
                    eval_id += '_' + datetime.datetime.now().strftime('%H%M%S')
                    target = root / 'runs' / eval_id
                if not (target / 'evaluation.json').exists():
                    with (run / f'eval_{iteration:06d}.log').open('a') as log:
                        child = subprocess.Popen(_evaluation_argv(sys.executable, root, eval_id,
                            checkpoint, motion_dir), cwd=root, stdout=log, stderr=subprocess.STDOUT)
                        rc = child.wait()
                        child = None
                    if stop:
                        break
                    if rc or not (target / 'evaluation.json').exists():
                        failures.add(checkpoint.name)
                        print(json.dumps({'event': 'evaluation_failed', 'iteration': iteration, 'exit_code': rc}), flush=True)
                        continue
                result = json.loads((target / 'evaluation.json').read_text())
                result.update(iteration=iteration, checkpoint=str(checkpoint))
                temp = result_path.with_suffix('.tmp')
                temp.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                os.replace(temp, result_path)
                for key, value in result.items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in ('iteration', 'wall_time', 'motion_count') and math.isfinite(value):
                        writer.add_scalar('evaluation/' + key, value, iteration)
                writer.flush()
                if result['norm_return'] > best:
                    best = result['norm_return']
                    temp = best_path.with_suffix('.tmp')
                    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False))
                    os.replace(temp, best_path)
                    # Numbered checkpoints are retained; best.pt is an atomic relative link.
                    link = run / '.best.pt.tmp'
                    if link.is_symlink():
                        link.unlink()
                    link.symlink_to(checkpoint.name)
                    os.replace(link, run / 'best.pt')
                _update_best_tracking(run, checkpoint, result)
                print(json.dumps({'event': 'evaluation_complete', **result}, ensure_ascii=False), flush=True)
            if args.once:
                break
            # Responsive signal handling without spinning while awaiting checkpoints.
            time.sleep(args.poll_seconds)
    finally:
        writer.close()
        lock.close()


if __name__ == '__main__':
    main()
