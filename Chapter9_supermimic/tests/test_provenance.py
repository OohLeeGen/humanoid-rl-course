import json

from supermimic.tasks.direct.supermimic.provenance import provenance_for_run, select_motion_directory


def test_provenance_hashes_implementation_and_robot_asset_inputs(tmp_path):
    asset_dir = tmp_path / "data/assets/Tienkung2Pro"
    (asset_dir / "configuration").mkdir(parents=True)
    (asset_dir / "Tienkung2Pro.usd").write_bytes(b"main USD")
    (asset_dir / "configuration/arm_mesh.usd").write_bytes(b"dependency USD")
    (asset_dir / "kinematic_spec.json").write_text("{}")
    robot_source = tmp_path / "data/raw/robot_description/Tienkung2Pro"
    (robot_source / "urdf").mkdir(parents=True)
    (robot_source / "urdf/Tienkung2.0_pro_urdf.urdf").write_text("original URDF")
    (robot_source / "source_manifest.json").write_text("{}")
    motion_dir = tmp_path / "data/motions"
    motion_dir.mkdir(parents=True)
    (motion_dir / "walk.csv").write_text("0,0,0,0,0,0,1\n")

    provenance = provenance_for_run(tmp_path, motion_dir, "pinned-commit")

    paths = provenance["source_sha256"]
    assert 'source/supermimic/supermimic/tasks/direct/supermimic/trainer.py' in paths
    assert 'scripts/supermimic/train.py' in paths
    assert set(provenance["assets_sha256"]) == {
        "data/assets/Tienkung2Pro/Tienkung2Pro.usd",
        "data/assets/Tienkung2Pro/configuration/arm_mesh.usd",
        "data/assets/Tienkung2Pro/kinematic_spec.json",
        "data/raw/robot_description/Tienkung2Pro/urdf/Tienkung2.0_pro_urdf.urdf",
        "data/raw/robot_description/Tienkung2Pro/source_manifest.json",
    }
    assert provenance["motion_directory"] == str(motion_dir)
    assert provenance["motion_count"] == 1
    assert json.loads(json.dumps(provenance))["backend"].startswith("Isaac Lab 2.3")

    checkpoint = {"provenance": provenance}
    assert select_motion_directory(tmp_path, checkpoint=checkpoint) == motion_dir
