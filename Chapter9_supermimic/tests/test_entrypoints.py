import json

import play
import pytest
import watch


def result(xy, failed=0, steps=10):
    return {'mean_root_xy_error_m':xy,'norm_return':.7,'n_failed':failed,'motion_count':1,
            'per_clip':{'walk':{'steps':steps,'planned_steps':10,'failed':bool(failed)}}}

def test_tracking_selection_rejects_incomplete_or_failed_then_selects_lower_drift(tmp_path):
    w=watch
    a=tmp_path/'ckpt_002000.pt';a.touch()
    b=tmp_path/'ckpt_004000.pt';b.touch()
    assert not w._update_best_tracking(tmp_path,a,result(.01,failed=1))
    assert not w._update_best_tracking(tmp_path,a,result(.01,steps=9))
    assert w._update_best_tracking(tmp_path,a,result(.5))
    assert not w._update_best_tracking(tmp_path,b,result(.6))
    assert (tmp_path/'best_tracking.pt').resolve()==a
    assert w._update_best_tracking(tmp_path,b,result(.2))
    assert (tmp_path/'best_tracking.pt').resolve()==b

def test_player_finds_checkpoint_in_template_run_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        play._default_checkpoint(tmp_path)
    directory = tmp_path / 'runs' / 'position_feedback'
    directory.mkdir(parents=True)
    checkpoint = directory / 'best.pt'
    checkpoint.touch()
    assert play._default_checkpoint(tmp_path) == checkpoint


def test_tracking_selection_repairs_pointer_after_restart(tmp_path):
    w=watch
    ckpt=tmp_path/'ckpt_002000.pt';ckpt.touch()
    r=result(.2)
    ckpt.with_suffix('.evaluation.json').write_text(json.dumps(r))
    assert w._update_best_tracking(tmp_path,ckpt,r)
    (tmp_path/'best_tracking.pt').unlink()
    w._repair_tracking_selection(tmp_path)
    assert (tmp_path/'best_tracking.pt').resolve()==ckpt
    (tmp_path/'best_tracking.pt').unlink()
    assert not w._update_best_tracking(tmp_path,ckpt,r)
    assert (tmp_path/'best_tracking.pt').resolve()==ckpt
