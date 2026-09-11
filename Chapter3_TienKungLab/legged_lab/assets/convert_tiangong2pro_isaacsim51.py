# -*- coding: utf-8 -*-
"""将天工 2 Pro URDF 转换为 Isaac Sim 5.1 自包含 USD。"""
import os
import re
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.kit.app
import omni.kit.commands
import omni.usd
from isaacsim.asset.importer.urdf import _urdf

ext_mgr = omni.kit.app.get_app().get_extension_manager()
for ext in ["isaacsim.asset.importer.urdf", "omni.physx"]:
    print("[EXT]", ext, "enabled =", ext_mgr.set_extension_enabled(ext, True))

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSET_DIR = os.path.join(REPO, "legged_lab", "assets", "tiangong2pro_urdf")
SOURCE_URDF = os.path.join(ASSET_DIR, "urdf", "tiangong2.0_pro_urdf.urdf")
URDF = os.path.join(ASSET_DIR, "urdf", "tiangong2.0_pro_train.urdf")
DST = os.path.join(ASSET_DIR, "usd_standalone2", "tiangong2.0_pro.usd")
os.makedirs(os.path.dirname(DST), exist_ok=True)

# 原始 Pro URDF 有 30 个 revolute DOF，而当前 TienKungEnv 的观测、AMP 数据
# 和奖励接口固定使用 20 个关节。保留原始 URDF 不动，生成一个训练子集：
# 腰部、头部、elbow_yaw 和 wrist 关节冻结为 fixed，仍保留它们的 link/mesh。
freeze_joints = {
    "body_yaw_joint", "head_yaw_joint", "head_pitch_joint", "head_roll_joint",
    "elbow_yaw_l_joint", "elbow_yaw_r_joint",
    "wrist_pitch_l_joint", "wrist_pitch_r_joint", "wrist_roll_l_joint", "wrist_roll_r_joint",
}
source_text = open(SOURCE_URDF, encoding="utf-8").read()
for joint_name in freeze_joints:
    pattern = rf'(<joint\s+name="{re.escape(joint_name)}"\s+)type="revolute"'
    source_text, count = re.subn(pattern, r'\1type="fixed"', source_text, count=1)
    if count != 1:
        raise RuntimeError(f"未找到待冻结关节: {joint_name}")
open(URDF, "w", encoding="utf-8", newline="\n").write(source_text)
print("[PREPARE] training URDF", URDF, "freeze_joints =", len(freeze_joints))

cfg = _urdf.ImportConfig()
cfg.merge_fixed_joints = True
cfg.fix_base = False
cfg.make_default_prim = True
cfg.self_collision = False
cfg.import_inertia_tensor = True
cfg.density = 0.0

ok, robot_path = omni.kit.commands.execute("URDFParseAndImportFile", urdf_path=URDF, import_config=cfg)
print("[IMPORT]", ok, robot_path)
stage = omni.usd.get_context().get_stage()

from pxr import Sdf, UsdPhysics

for prim in list(stage.Traverse()):
    if prim.GetTypeName() == "PhysicsScene":
        print("[DEL] 删除", prim.GetPath())
        stage.RemovePrim(prim.GetPath())

root_path = Sdf.Path(str(robot_path))
root_prim = stage.GetPrimAtPath(root_path)
if root_prim and root_prim.IsValid() and root_path != Sdf.Path("/Robot"):
    layer = stage.GetRootLayer()
    edit = Sdf.BatchNamespaceEdit()
    edit.Add(Sdf.NamespaceEdit.Rename(root_path, "Robot"))
    print("[RENAME]", layer.Apply(edit))
    stage.SetEditTarget(layer)
    for prim in stage.Traverse():
        if prim.GetTypeName().startswith("Physics") and "Joint" in prim.GetTypeName():
            joint = UsdPhysics.Joint(prim)
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                targets = rel.GetTargets()
                if targets:
                    rel.SetTargets([Sdf.Path(str(t)).ReplacePrefix(root_path, Sdf.Path("/Robot")) for t in targets])

layer = stage.GetRootLayer()
layer.defaultPrim = "Robot"
print("[DEFAULTPRIM]", layer.defaultPrim)
print("[EXPORT]", stage.Export(DST, addSourceFileComment=False), DST, os.path.getsize(DST))
simulation_app.close()
