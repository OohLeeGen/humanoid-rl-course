# -*- coding: utf-8 -*-
"""URDF → 完全自包含 USD（适配 Isaac Sim 5.1，含物理）。

关键：headless 模式下需显式启用 URDF 导入器与 PhysX 扩展，
否则 URDFParseAndImportFile 只生成视觉部分（无刚体/关节）。

对应文档: §3.2.1 安装 TienKung-Lab（Windows / IsaacSim 5.1 适配步骤）
"""
import os

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": True})

import omni.kit.app
import omni.kit.commands
import omni.usd
from isaacsim.asset.importer.urdf import _urdf

# 启用 URDF 导入器与 PhysX 扩展（headless 默认不加载）
ext_mgr = omni.kit.app.get_app().get_extension_manager()
for ext in ["isaacsim.asset.importer.urdf", "omni.physx"]:
    ok = ext_mgr.set_extension_enabled(ext, True)
    print("[EXT]", ext, "enabled =", ok)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSET_DIR = os.path.join(REPO, "legged_lab", "assets", "tienkung2_lite")
URDF = os.path.join(ASSET_DIR, "urdf", "tienkung2_lite.urdf")
DST = os.path.join(ASSET_DIR, "usd_standalone2", "tienkung2_lite.usd")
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

# 统计刚体/关节数量，确认物理已导入
from collections import Counter
apis = Counter()
for prim in stage.Traverse():
    for a in prim.GetAppliedSchemas():
        apis[a.split(":")[-1]] += 1
for k, v in apis.most_common(10):
    print("[API]", k, v)

# 删除 /physicsScene（IsaacLab 会自建）
for prim in stage.Traverse():
    if prim.GetTypeName() == "PhysicsScene":
        print("[DEL] 删除", prim.GetPath())
        stage.RemovePrim(prim.GetPath())

# 把机器人根 prim 从导入器命名（含 EVT 标记）改名为 /Robot：
# 训练应用内以 EVT 命名的资产路径可能被 URDF 导入器拦截，导致刚体丢失。
from pxr import Sdf, UsdPhysics

layer = stage.GetRootLayer()
edit = Sdf.BatchNamespaceEdit()
edit.Add(Sdf.NamespaceEdit.Rename(Sdf.Path("/tienkung2_EVT_V4_urdf"), "Robot"))
ok = layer.Apply(edit)
print("[RENAME]", ok)
# 改名不会自动重写关节的 body0/body1 关系目标（仍指向旧路径，如 /tienkung2_EVT_V4_urdf/pelvis），
# 导致 PhysX 无法组装铰接体。手动替换前缀并确保改写落入根层。
stage.SetEditTarget(layer)
for prim in stage.Traverse():
    if prim.GetTypeName().startswith("Physics") and "Joint" in prim.GetTypeName():
        joint = UsdPhysics.Joint(prim)
        for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
            new_targets = [
                Sdf.Path(str(t)).ReplacePrefix(Sdf.Path(str(robot_path)), Sdf.Path("/Robot"))
                for t in rel.GetTargets()
            ]
            if new_targets:
                rel.SetTargets(new_targets)
print("[REWRITE-TARGETS] done")

layer.defaultPrim = "Robot"
print("[DEFAULTPRIM]", layer.defaultPrim)

# 直接导出根层
ok = stage.Export(DST, addSourceFileComment=False)
print("[EXPORT]", ok, DST, os.path.getsize(DST))

simulation_app.close()
