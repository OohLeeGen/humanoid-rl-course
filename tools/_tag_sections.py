# -*- coding: utf-8 -*-
"""给教程项目全部代码文件添加统一的章节标记注释（口径：对应文档 §2.3.x）。"""
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "JetbotTutorial"

# 文件 → (标记行, 插入方式)
# insert=='docstring': 在首个模块 docstring 内追加标记行；insert=='top': 文件顶部（编码声明之后）
TASKS = [
    (r"source\jetbot_tutorial\jetbot_tutorial\robots\jetbot.py",
     "对应文档: §2.3.4 环境设计 - 定义机器人（JETBOT_CONFIG）", "docstring"),
    (r"source\jetbot_tutorial\jetbot_tutorial\tasks\direct\jetbot_nav\__init__.py",
     "对应文档: §2.3.2 项目结构 - 任务注册（gymnasium.register）", "docstring"),
    (r"source\jetbot_tutorial\jetbot_tutorial\tasks\direct\jetbot_nav\jetbot_nav_env_cfg.py",
     "对应文档: §2.3.3 环境的类和配置 / §2.3.4 环境配置（JetbotNavEnvCfg）", "docstring"),
    (r"source\jetbot_tutorial\jetbot_tutorial\tasks\direct\jetbot_nav\jetbot_nav_env.py",
     "对应文档: §2.3.4-2.3.6 环境类最终版（指令 / 可视化 / 观测 / 奖励）", "docstring"),
    (r"scripts\random_agent.py",
     "对应文档: §2.3.4 环境设计 - 运行验证（随机策略）", "docstring"),
    (r"scripts\run_gui.py",
     "对应文档: §2.3.5 训练Jetbot（指令与可视化）- 手工控制器 GUI 演示", "docstring"),
    (r"scripts\list_envs.py",
     "对应文档: §2.3.1 创建新项目 - 列出任务", "top"),
    (r"scripts\rl_games\train.py",
     "对应文档: §2.3.6 观测和奖励 - 开始训练（自 Isaac Lab 模板复制）", "top"),
    (r"scripts\rl_games\play.py",
     "对应文档: §2.3.6 观测和奖励 - 训练后推理（自 Isaac Lab 模板复制）", "top"),
]

for rel, tag, mode in TASKS:
    path = ROOT / Path(rel)
    with io.open(path, encoding="utf-8") as f:
        content = f.read()
    mark = "# " + tag + "\n"
    if mark in content:
        print("跳过（已有标记）:", rel)
        continue
    if mode == "top":
        # 在首行后插入（保留可能的 shebang/编码声明）
        first, rest = content.split("\n", 1)
        content = first + "\n" + mark + rest
    else:
        # 在第一个 docstring 的结束引号前插入
        pos = content.find('"""', 3)
        if pos == -1:
            # 无 docstring：在文件顶部插入
            content = mark + content
        else:
            # pos 是结束三引号位置；找到其所在行首
            line_start = content.rfind("\n", 0, pos) + 1
            content = content[:line_start] + mark + content[line_start:]
    with io.open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print("已标记:", rel)
