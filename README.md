# 人形机器人强化学习课程 · 代码资产

面向《人形机器人强化学习实践》教程的代码与资产集合，围绕天工（TienKung）人形机器人、
在 Isaac Sim / Isaac Lab 上完成从环境搭建、站立与行走训练、奖励塑形、超参数调试，
到资产导入、Sim2Sim 和全身动作跟踪的完整实践链路。

## 目录结构

| 目录 | 内容 |
|---|---|
| `Chapter2_EnvironmentSetup/` | 第 2 章：Windows 环境安装与课程项目自检脚本 |
| `Chapter3_TienKungLab/` | 第 3 章：TienKung-Lab 运控框架（环境、算法、机器人资产、训练/回放/Sim2Sim 脚本） |
| `Chapter4_RewardShaping/` | 第 4 章：观测/动作空间与奖励函数塑形的体检脚本 |
| `Chapter5_Hyperparams/` | 第 5 章：PPO/PD/域随机化/TensorBoard 的诊断脚本 |
| [`Chapter9_supermimic/`](Chapter9_supermimic/) | 第 9 章：天工 2 Pro 全身动作跟踪（Isaac Lab Direct 环境、世界模型、策略训练、评测与回放） |
| `tools/` | 文档生成与截图辅助脚本（非运行依赖） |

### Chapter3_TienKungLab 关键内容

- `legged_lab/envs/walker_tienkung/`：行走环境实现与配置（`tienkung_env.py`、`walk_cfg.py` 等）
- `legged_lab/envs/tienkung/`：站立/下蹲等任务配置
- `legged_lab/mdp/rewards.py`、`commands.py`：奖励项与命令实现
- `legged_lab/assets/`：机器人资产
  - `tienkung2_lite/`：天工 2 Lite（URDF / MJCF / USD / 自包含 USD）
  - `walker_tienkung/`：Walker 资产
  - `tiangong2pro_urdf/`：天工 2 Pro（URDF + meshes + 转换后 USD）
  - `convert_*_isaacsim51.py`：URDF → USD 转换脚本
- `legged_lab/scripts/`：`train.py`、`play.py`、`sim2sim.py`、资产体检脚本
- `rsl_rl/`：PPO 算法与训练 runner

### Chapter9_supermimic 快速开始

- 第 9 章的项目名为 `supermimic`。在 [第九章工程目录](Chapter9_supermimic/README.md) 下独立运行，无需安装第 3 章的训练框架。
- 先用 Git LFS 拉取机器人 USD，再按照章节说明在本地准备 40 段天工参考动作。仓库提供文件清单与校验工具。
- 建议先完成物理预检与两轮短训，再进行正式训练、独立评测和单动作回放。

## 环境依赖

- conda 环境 `isaaclab`：Isaac Sim 5.1.0 + Isaac Lab 2.3.2 + `torch 2.7.0+cu128`
- `tensordict==0.8.3`（与 torch 2.7 ABI 兼容）
- `legged_lab` 与 `rsl-rl-lib` 以可编辑安装方式指向 `Chapter3_TienKungLab`

## 大文件（Git LFS）

机器人 USD / STL 等大资产通过 **Git LFS** 跟踪（见 `.gitattributes`）。
克隆前请先安装 Git LFS：

```bash
git lfs install
git clone <repo-url>
```

## 训练日志

训练日志（`logs/`）体量大且含本机绝对路径，**未纳入版本库**；需要时在本地运行训练重新生成。

## 版权与来源

`Chapter3_TienKungLab` 派生自开源项目
[`tienkungrobotics/TienKung-Lab`](https://github.com/tienkungrobotics/TienKung-Lab)，
并包含 RSL-RL、Isaac Lab 相关代码，按 BSD-3-Clause 许可分发；
原始许可与上游说明见 `Chapter3_TienKungLab/LICENSE`、`Chapter3_TienKungLab/README.upstream.md`。

第 9 章的学习器来源、Isaac Lab 模板许可和动作数据说明见 [Chapter9_supermimic/licenses](Chapter9_supermimic/licenses/README.md)。
