# Chapter5_Hyperparams —— 第 5 章「超参数调试」代码资产

本目录是《人形机器人强化学习实践》**第 5 章**的代码资产（对应文档章节见下方映射表）。
第 5 章的超参数定义与 PPO 实现位于第 3 章的
`Chapter3_TienKungLab`（`rsl_rl/rsl_rl/algorithms/ppo.py` 与各 `*_cfg.py` 中的
`RslRlPpoAlgorithmCfg` / `RslRlPpoActorCriticCfg`），本目录只维护第 5 章**新增**的
代码与资产，各章互不混杂。

## 目录结构

```
Chapter5_Hyperparams/
├── README.md                        # 本文件：项目结构与运行方式
└── scripts/
    ├── inspect_ppo_hyperparams.py       # §5.1 PPO 超参数体检脚本（headless）
    ├── inspect_pd_gains.py              # §5.2 PD 增益体检脚本（headless + GUI 可选）
    ├── inspect_domain_randomization.py  # §5.3 域随机化配置体检脚本（headless）
    └── inspect_tensorboard_tags.py      # §5.4 TensorBoard 实际标签体检脚本
```

## 章节映射

| 文档章节 | 内容 | 代码资产 |
| §5.1 PPO 超参数调试 | 一次迭代数据流、clip/学习率/KL/gamma/lam/epoch/mini-batch/损失系数/网络结构 | `scripts/inspect_ppo_hyperparams.py`（headless 已验证）；实际参数在 `../Chapter3_TienKungLab/legged_lab/envs/*/*_cfg.py`，算法实现于 `../Chapter3_TienKungLab/rsl_rl/rsl_rl/algorithms/ppo.py` |
| §5.2 关节 PD 参数调试 | 动作链路、PD 三组增益、Kp/Kd 调节原则、与 action_scale/奖励项的耦合 | `scripts/inspect_pd_gains.py`（headless 已验证）；增益定义在 `../Chapter3_TienKungLab/legged_lab/assets/tienkung2_lite/tienkung.py` |
| §5.3 域随机化 | startup/reset/interval 事件、实际随机化范围、动作延迟开关与课程化边界 | `scripts/inspect_domain_randomization.py`（headless 已验证）；正式配置在 `../Chapter3_TienKungLab/legged_lab/envs/walker_tienkung/walk_cfg.py` |
| §5.4 实验跟踪工具 | TensorBoard 当前实际写入的损失、训练、性能和逐项奖励标签 | `scripts/inspect_tensorboard_tags.py`（已验证现有 walk 日志）；标签由 `../Chapter3_TienKungLab/rsl_rl/rsl_rl/runners/on_policy_runner.py` 与环境 episode 信息写入 |

## 运行方式

```bash
# 无头验证：打印数据流、walk/squat 超参数对照、与 ppo.py 的对应关系
python -u scripts/inspect_ppo_hyperparams.py --headless

# 无头验证：打印 PD 动作链路、三组增益、量级检查、随机动作后的关节跟踪误差
python -u scripts/inspect_pd_gains.py --headless --num_envs 2 --steps 3

# 无头验证：打印 walk/squat 已配置的域随机化事件、范围和动作延迟开关
python -u scripts/inspect_domain_randomization.py --headless

# 分析一个已有训练 run 的真实 TensorBoard 标签（不启动训练）
python -u scripts/inspect_tensorboard_tags.py --log_dir ../Chapter3_TienKungLab/logs/walk/<run目录>
```

## 环境依赖

- conda 环境 `isaaclab`（Isaac Lab 2.3.2 + Isaac Sim 5.1.0）；
- `legged_lab` 与 `rsl-rl-lib` 可编辑安装指向 `../Chapter3_TienKungLab`。

## Windows 注意事项（Ubuntu 无）

- Isaac Sim 体检脚本顶部已 `import h5py` 预加载；
- 所有中文报告脚本显式使用 UTF-8 stdout，避免 Windows GBK 控制台因数学符号中断；
- 关闭 Isaac Sim 时若卡住可 `taskkill /F /IM python.exe`。
