# -*- coding: utf-8 -*-
"""walker_tienkung URDF → 自包含 USD（适配 Isaac Sim 5.1，含物理）。

与 convert_urdf_isaacsim51.py 相同的流程：启用扩展 → 导入到舞台 →
删 /physicsScene → 根 prim 改名 /Robot → 直接导出根层（勿用 Flatten）。

对应文档: §3.2.1 安装 TienKung-Lab（Windows / IsaacSim 5.1 适配步骤）
"""
import os

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.kit.app
import omni.kit.commands
import omni.usd
from isaacsim.asset.importer.urdf import _urdf
from pxr import Sdf, UsdPhysics

ext_mgr = omni.kit.app.get_app().get_extension_manager()
for ext in ["isaacsim.asset.importer.urdf", "omni.physx"]:
    ok = ext_mgr.set_extension_enabled(ext, True)
    print("[EXT]", ext, "enabled =", ok)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSET_DIR = os.path.join(REPO, "legged_lab", "assets", "walker_tienkung")
URDF = os.path.join(ASSET_DIR, "urdf", "walker_tienkung.urdf")
DST = os.path.join(ASSET_DIR, "usd_standalone2", "walker_tienkung.usd")
os.makedirs(os.path.dirname(DST), exist_ok=True)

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

from collections import Counter

apis = Counter()
for prim in stage.Traverse():
    for a in prim.GetAppliedSchemas():
        apis[a.split(":")[-1]] += 1
print("[API]", dict(list(apis.most_common(6))))

for prim in stage.Traverse():
    if prim.GetTypeName() == "PhysicsScene":
        print("[DEL]", prim.GetPath())
        stage.RemovePrim(prim.GetPath())

layer = stage.GetRootLayer()

# 第一步：根 prim 改名 /Robot
edit = Sdf.BatchNamespaceEdit()
edit.Add(Sdf.NamespaceEdit.Rename(Sdf.Path(robot_path), "Robot"))
print("[RENAME]", layer.Apply(edit))

# 第二步：改名不会自动重写关节的 body0/body1 关系目标，
# 仍指向旧路径（如 /humanoid/pelvis）→ 导致 PhysX 无法组装铰接体（dof_names 为空）。
# 手动把关系目标中的旧前缀替换为新前缀。
old_prefix = Sdf.Path(str(robot_path))
new_prefix = Sdf.Path("/Robot")
stage.SetEditTarget(layer)  # 确保改写落到根层（否则进会话层，导出丢失）
for prim in stage.Traverse():
    if prim.GetTypeName().startswith("Physics") and "Joint" in prim.GetTypeName():
        joint = UsdPhysics.Joint(prim)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            new_targets = [Sdf.Path(str(t)).ReplacePrefix(old_prefix, new_prefix) for t in rel.GetTargets()]
            if new_targets:
                rel.SetTargets(new_targets)
print("[REWRITE-TARGETS] done")

layer.defaultPrim = "Robot"
print("[DEFAULTPRIM]", layer.defaultPrim)

ok = stage.Export(DST, addSourceFileComment=False)
print("[EXPORT]", ok, DST, os.path.getsize(DST))

simulation_app.close()
