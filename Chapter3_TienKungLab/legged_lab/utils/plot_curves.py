# -*- coding: utf-8 -*-
"""从训练日志的 TensorBoard 事件文件提取指标，绘制真实训练曲线图。

对应文档: §3.4.3 查看指标曲线 - 本机实际训练数据的曲线图（图 3-2 / 图 3-3）
用法:
    python plot_curves.py <logs/stand/运行文件夹> <输出目录>      # 指定运行文件夹
    python plot_curves.py <logs/stand> <输出目录>                # 自动取最新一次运行
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# 中文字体（Windows 下避免中文乱码/方框）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

RUN_DIR = sys.argv[1]
OUT_DIR = sys.argv[2]
TASK_LABEL = sys.argv[3] if len(sys.argv) > 3 else "stand"  # 图中显示的任务名与迭代数
if os.path.isdir(RUN_DIR) and not any(f.startswith("events.out.tfevents") for f in os.listdir(RUN_DIR)):
    # 传入的是 logs/stand 父目录：自动取最新一次运行
    RUN_DIR = max(glob.glob(os.path.join(RUN_DIR, "*")), key=os.path.getmtime)
print("读取事件文件目录:", RUN_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

ea = EventAccumulator(RUN_DIR)
ea.Reload()
tags = ea.Tags()["scalars"]
print("可用标量:", sorted(tags))


def get(tag):
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def ema(values, alpha=0.08):
    """指数滑动平均：让曲线趋势更清晰（保留原始数据同图淡色绘制）。"""
    out = []
    s = None
    for v in values:
        s = v if s is None else alpha * v + (1 - alpha) * s
        out.append(s)
    return out


def plot(tag, ax, label, ylabel, color, smooth=True):
    steps, values = get(tag)
    if not steps:
        print("无数据:", tag)
        return
    if smooth and len(values) > 8:
        ax.plot(steps, values, color=color, alpha=0.25, linewidth=0.8)
        ax.plot(steps, ema(values), color=color, linewidth=1.8, label=f"{label}（滑动平均）")
    else:
        ax.plot(steps, values, color=color, linewidth=1.8, label=label)
    ax.set_xlabel("迭代次数 (Iteration)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


# 图 3-2：Train 指标组（平均奖励 + 平均回合长度）
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
plot("Train/mean_reward", axes[0], "mean_reward", "平均奖励 (Mean Reward)", "#1f77b4")
plot("Train/mean_episode_length", axes[1], "mean_episode_length", "平均回合长度 (步)", "#2ca02c")
fig.suptitle(f"Train 指标组（本机实际训练：{TASK_LABEL} 任务，500 次迭代）", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "图3-2_Train指标组.png"), dpi=150)
plt.close(fig)

# 图 3-3：Loss 指标组（熵 + 价值损失 + 替代损失）
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.2))
plot("Loss/entropy", axes[0], "entropy", "熵 (Entropy)", "#d62728")
plot("Loss/value_function", axes[1], "value loss", "价值函数损失", "#9467bd")
plot("Loss/surrogate", axes[2], "surrogate loss", "替代损失", "#8c564b")
fig.suptitle(f"Loss 指标组（本机实际训练：{TASK_LABEL} 任务，500 次迭代）", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "图3-3_Loss指标组.png"), dpi=150)
plt.close(fig)

print("已输出:", sorted(os.listdir(OUT_DIR)))
