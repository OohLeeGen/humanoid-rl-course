# Chapter4_RewardShaping —— 第 4 章「奖励函数塑形」代码资产

本目录是《人形机器人强化学习实践》**第 4 章**的代码资产（对应文档章节见下方映射表）。
第 4 章围绕天工 2 Lite 站立/下蹲任务展开，环境与算法底座复用第 3 章的
`Chapter3_TienKungLab`（TienKung-Lab 的 Windows/IsaacSim 5.1 适配版），本目录只维护
第 4 章**新增**的代码与资产，各章互不混杂。

## 目录结构

```
Chapter4_RewardShaping/
├── README.md                    # 本文件：项目结构与运行方式
├── scripts/
│   ├── inspect_obs_action.py    # §4.1 观测/动作空间体检脚本（headless 验证 + GUI 演示）
│   ├── inspect_rewards.py       # §4.2 奖励函数体检脚本（headless 验证 + GUI 演示）
│   ├── inspect_reward_layers.py # §4.3 奖励项权重分层体检脚本（headless 验证）
│   └── inspect_squat_rewards.py # §4.4 蹲起奖励体检脚本（headless 验证 + GUI 演示）
└── 效果图_GUI运行.png           # §4.1 GUI 演示截图（运行后生成，已嵌入文档）
```

## 章节映射

| 文档章节 | 内容 | 代码资产 |
| §4.1 观测空间和动作空间 | 观测 78/80 维布局、噪声、历史堆叠、动作链路（裁剪/缩放/PD/解耦/延迟） | `scripts/inspect_obs_action.py`（已复验：2026-08-27 headless 体检完整通过 + GUI 演示，截图已嵌入文档） |
| §4.2 奖励函数塑形的原理和过程 | 奖励塑形定义、奖励/观测/动作的信息边界、设计三原则、设计流程、量级诊断与 TensorBoard 调参 | `scripts/inspect_rewards.py`（✅ headless 验证通过：27 个奖励项全部解析；随机动作 10 步加权项和 -2.738131，经 dt=0.02 后单步奖励 -0.054763） |
| §4.3 关键奖励项分层设计 | RewTerm 的 `func`/`weight`/`params`、LiteRewardCfg 四层权重设计、`base_height_target_l2` 的候选函数边界 | `scripts/inspect_reward_layers.py`（✅ headless 验证通过：四层 1/14/7/5 项，共 27 项） |
| §4.4 下蹲动作的奖励函数设计 | SquatRewardCfg 五大类 22 项、SquatHeightCmdCfg、squat 任务注册与训练 | `scripts/inspect_squat_rewards.py`（✅ headless 验证通过：22 项奖励、79/81 维观测）；任务代码在 `../Chapter3_TienKungLab/legged_lab/envs/tienkung/squat_cfg.py`；✅ 2 迭代训练跑通（logs/squat/... model_0/1.pt） |

## 环境依赖

- conda 环境 `isaaclab`（Isaac Lab 2.3.2 + Isaac Sim 5.1.0，Windows 11 + RTX 4060 Laptop 8 GB）；
- `legged_lab`（LeggedLab 0.1.0）与 `rsl-rl-lib`（2.3.1）以**可编辑安装**指向
  `../Chapter3_TienKungLab`（见该目录 README 的安装步骤）；
- 脚本运行前会自动把工作目录切换到 legged_lab 仓库根目录（其配置含相对路径资产）。

## 运行方式

在任意目录（推荐本目录）下，使用 isaaclab 环境执行：

```bash
# 无头验证：打印全部体检项（观测/动作维度、噪声、PD、动作链路逐项核对）
python -u scripts/inspect_obs_action.py --headless --num_envs 4 --steps 5

# GUI 演示：机器人以零动作保持默认站立位姿，窗口保持打开 60 秒供观察/截图
python -u scripts/inspect_obs_action.py --num_envs 1 --steps 3 --action 0 --hold 60
```

奖励函数体检（§4.2）：

```bash
# 无头验证：打印 walk_short 全部奖励项清单、分类映射、随机动作几步后的单步奖励量级
python -u scripts/inspect_rewards.py --headless --num_envs 4 --steps 10

# GUI 演示：机器人随机动作，窗口保持打开 60 秒供观察/截图
python -u scripts/inspect_rewards.py --num_envs 1 --steps 5 --hold 60
```

奖励项权重分层（§4.3）与蹲起奖励体检（§4.4）：

```bash
# 无头验证：按 |weight| 打印 walk_short 四层奖励（1/14/7/5；生存底线/核心/微调/能效）
python -u scripts/inspect_reward_layers.py --headless --num_envs 2

# 无头验证：打印 squat 高度指令、22 项奖励、随机动作量级与 79/81 维观测
python -u scripts/inspect_squat_rewards.py --headless --num_envs 4 --steps 10

# GUI 演示：squat 机器人随机动作，窗口保持打开 60 秒供观察/截图
python -u scripts/inspect_squat_rewards.py --num_envs 1 --steps 5 --hold 60
```

奖励函数体检报告分 4 节：①奖励项清单（名称/权重/实现函数）②奖励项分类映射
③随机动作几步后的奖励量级 ④奖励项依赖的环境状态、观测与动作信息。所有数据直接读取
运行中的 `env.reward_manager`。注意：RewardManager 的加权项和会再乘控制步长 dt 才进入 `reward_buf`；
奖励函数可以读取仿真内部状态，而只有供 Actor 决策的量才必须进入 Actor 观测。

§4.1 观测/动作空间体检报告分 8 节：①动作空间 ②PD 分组 ③单帧观测布局 ④观测噪声
⑤历史堆叠后维度 ⑥动作链路验证 ⑦动作延迟演示 ⑧随机动作后的观测统计。报告中每个数字都直接读取
运行中的环境对象（`env.*`），与文档 §4.1 所述逐项对应，可用于核对教材内容。
GUI 演示在保持阶段会持续调用渲染，保证画面实时可观察。

## Windows 注意事项（Ubuntu 无）

- GUI 模式已在脚本顶部 `import h5py` 预加载，避免与 Isaac Sim 自带 hdf5.dll 冲突；
- 重定向输出建议加 `-u`（Python 无缓冲），规避 Windows 缓冲与 kit 日志线程的写入竞争；
- 关闭 GUI 窗口时 Isaac Sim 偶尔卡在退出阶段，若长时间无响应可 `taskkill /F /IM python.exe`；
- 训练环境（Chapter3_TienKungLab）依赖 `tensordict==0.8.3`（torch 2.7 ABI 兼容），升级需谨慎。

