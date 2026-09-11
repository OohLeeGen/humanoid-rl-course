# Chapter3_TienKungLab —— 第 3 章「强化学习策略训练」配套代码（3.2 节）

本目录是《人形机器人强化学习实践》第 3.2 节（TienKung-Lab 运控框架）的配套代码，
即开源项目 [TienKung-Lab](https://github.com/tienkungrobotics/TienKung-Lab) 在本书工程路径下的克隆，
已完成 **Windows 11 + Isaac Sim 5.1.0 + IsaacLab 2.3.2** 平台的适配并通过训练验证。
（上游项目原始说明见 `README.upstream.md`。）

## 一、本目录与文档的对应关系

| 文档小节 | 对应内容 |
|---|---|
| 3.2.1 安装 TienKung-Lab | 本目录（`pip install -e .` 与 `rsl_rl` 子目录）+ 两处适配修改（见下） |
| 3.2.2 TienKung-Lab 项目结构 | `legged_lab/`（assets / envs / mdp / scripts / sensors / terrains / utils） |
| 3.2.3 rsl_rl 模块结构 | `rsl_rl/rsl_rl/`（algorithms / env / modules / networks / runners / storage / utils） |
| 3.3.1 任务配置 | `legged_lab/envs/tienkung/stand_cfg.py`（新增：站立任务三配置类） |
| 3.3.2 任务注册 | `legged_lab/envs/__init__.py`（新增 `task_registry.register("stand", ...)`） |
| 3.3.3 任务执行 | `legged_lab/scripts/train.py`（`--task stand`）、`legged_lab/scripts/sim2sim.py`（已支持 stand） |
| 3.3.4 日志保存 | 运行后生成 `logs/stand/<时间戳>_PPO_Stand/model_N.pt` |
| 3.4.1 环境逻辑测试 | `walk_short` 任务（平地+修正出生高度的测试变体）+ `--max_iterations 10 --max_episode_length_s 5.0` |
| 3.4.2 智能体短期训练 | 同一训练命令（500 次迭代，save_interval=100 存档，本机约 70 分钟） |
| 3.4.3 查看指标曲线 | `tensorboard --logdir logs/walk` + `legged_lab/utils/plot_curves.py`（从事件文件绘曲线） |
| 3.4.4 智能体长期训练 | 恢复默认参数 + `--headless` 长时间训练 |
| 4.4 下蹲动作的奖励函数设计 | `legged_lab/envs/tienkung/squat_cfg.py`（SquatRewardCfg + 高度指令）、`legged_lab/mdp/commands.py`（SquatHeightCommand）、`legged_lab/mdp/rewards.py` 新增蹲起奖励函数、`envs/__init__.py` 注册 `squat` 任务 |

## 二、安装（跟随 3.2.1 节）

```bash
conda activate isaaclab
cd Chapter3_TienKungLab
python -m pip install -e .               # 安装 LeggedLab 及依赖（mujoco 等）
cd rsl_rl && python -m pip install -e .  # 安装 rsl-rl-lib 2.3.1
cd ..
```

> 首次运行验证命令前，请确认已按文档 3.2.1 节「本机适配步骤」完成三项操作：
> ① `pip install tensordict==0.8.3`；② 运行两个资产转换脚本；③ walk 任务关闭调试可视化。
> 本目录中这三项均已执行完毕；若重新克隆上游仓库，需重新执行。

## 三、本机适配清单（Windows / IsaacSim 5.1；Ubuntu / 4.5 无需）

| # | 适配项 | 涉及文件 | 说明 |
|---|---|---|---|
| 1 | tensordict 降级为 0.8.3 | 环境依赖 | 新版与 torch 2.7 ABI 不兼容，启动即崩溃 |
| 2 | 机器人资产重转换 | `legged_lab/assets/convert_walker_isaacsim51.py`、`convert_urdf_isaacsim51.py` | 仓库 USD 为 4.5 管线产物（EVT 中间引用），5.1 无法解析；脚本启用 URDF 导入器 + PhysX、导入 → 改名 /Robot → 重写 body0/body1 关系目标 → 导出 `usd_standalone2/` 自包含 USD |
| 3 | 资产路径指向新 USD | `legged_lab/assets/walker_tienkung/tienkung.py`、`tienkung2_lite/tienkung.py` | `usd_path` 已改为 `usd_standalone2/`（文件内注释标注） |
| 4 | 关闭指令调试可视化 | `legged_lab/envs/walker_tienkung/walk_cfg.py` | `debug_vis=False`（箭头资产需联网下载） |

## 四、运行方式

```bash
# 3.2.1 验证命令（无头快速验证：2 个迭代）
python legged_lab/scripts/train.py --task walk --num_envs 32 --headless --max_iterations 2

# 完整训练（去掉 --headless 弹出 GUI 窗口；任务可选 walk / run）
python legged_lab/scripts/train.py --task walk --num_envs 4096 --headless

# 用训练好的模型运行
python legged_lab/scripts/play.py --task walk --num_envs 32

# 3.3 站立任务（配置继承 walk 并覆盖奖励/网络/算法）
python legged_lab/scripts/train.py --task stand --headless --num_envs 64

# 4.4 下蹲任务（蹲起高度指令 + SquatRewardCfg，标准 PPO）
python legged_lab/scripts/train.py --task squat --headless --num_envs 32
```

本机验证结果：
- 3.2.1：`walk` 任务 `--max_iterations 2` 训练正常完成，日志目录生成
  `model_0.pt / model_1.pt`、TensorBoard 事件与配置快照；
- 3.3：`stand` 任务流程跑通（OnPolicyRunner + 标准 PPO），日志结构为
  `logs/stand/<时间戳>_PPO_Stand/model_N.pt`；3.4 复验时发现并修复了 stand 任务的
  三处问题：`StandRewardCfg` 缺 `@configclass`（奖励项未注册，奖励恒为 0）、
  指令未清零、无生存奖励（详见 stand_cfg.py 注释）；
- 3.4：逻辑测试（10 迭代）与短期训练（500 迭代，`walk_short` 变体，约 70 分钟）完成，
  检查点按 save_interval=100 保存；`plot_curves.py` 从真实事件文件绘制的指标曲线见
  图 3-2 / 图 3-3（`图3-2_Train指标组.png`、`图3-3_Loss指标组.png`）；
  TensorBoard 服务验证可用（http://localhost:6006 返回 200）。
- 4.4：`squat` 任务注册、奖励体检与 2 迭代训练均跑通，日志目录为
  `logs/squat/<时间戳>_PPO_Squat/`（含 `model_0.pt / model_1.pt`、TensorBoard 事件、配置快照）。
  蹲起 PPO 超参数已按 §5.1 对齐：`entropy_coef=0.01`（行走为 0.005）、`init_noise_std=1.0`、
  网络 [256,128,64]、标准 PPO（OnPolicyRunner）。

## 五、注意事项

- 任务名 `walk` 注册自 `legged_lab/envs/__init__.py`（task_registry），所用机器人资产为
  `walker_tienkung`；仓库内另有一个 `tienkung2_lite` 资产，供后续 3.3 节站立训练使用，
  两者均已完成适配转换。
- 训练日志默认输出到本目录 `logs/` 下（已加入 .gitignore）。
- 首次启动 Isaac Sim 需要几分钟加载；人形机器人训练 GPU 显存占用较高
  （4096 环境约需 8GB 显存，不足时请调小 `--num_envs`）。
