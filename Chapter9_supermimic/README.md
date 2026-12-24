# 第 9 章 · supermimic

本章用天工 2 Pro 跟踪参考动作，学习怎样用真实物理转移训练世界模型，并在模型预测的轨迹上更新策略。任务 ID 为 `Isaac-SuperMimic-Direct-v0`。

官方 Isaac Lab v2.3.0 外部工程模板，运行环境为 Isaac Lab 2.3.2.post1、Isaac Sim 5.1.0.0、Python 3.11、Torch 2.7.0+cu128。天工资产、参考动作和 SuperMimic 学习器来自教学版。新任务由 DirectRLEnv 负责仿真和自动重置。入口指向本目录的源码，无需覆盖系统安装。

## 1. 取回机器人资产，准备动作数据

从课程仓库根目录开始。下列命令在 Bash 中执行。切换目录后，所有相对路径都以 `Chapter9_supermimic/` 为起点。

```bash
git lfs install --local
git lfs pull --include="Chapter9_supermimic/data/assets/**"
cd Chapter9_supermimic
```

先激活 Python 3.11 环境。准备好有权使用的天工 2 Pro 轨迹文件后，将下方路径替换成存放 40 个 CSV 文件的本地目录。已有课程实验资料时，可直接使用其中的 `supermimic/data/motions/`。脚本不联网，只复制和校验文件，不覆盖已有的不同内容。

```bash
python scripts/prepare_motions.py /path/to/supermimic/data/motions
python scripts/prepare_motions.py
```

看到 `Verified 40 motions` 后再开始训练。每行包含根位置 3 列、四元数 xyzw 4 列和按天工关节顺序排列的 30 个角度。原始人体 BVH 需要先重定向并校准。公开仓库只保存 [文件清单和 SHA-256](data/motions/manifest.json)，不分发重定向轨迹。来源和使用条件见 [数据说明](licenses/README.md)。

## 2. 预检与两轮短训

每次打开新终端，先进入本章目录并激活环境。示例服务器已安装上述组件，本机请按实际路径加载 Conda。用户已阅读并接受 NVIDIA Omniverse 许可时，才可在该终端设置以下许可变量。普通用户无需设置允许 root 运行的变量。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate isaaclab
export OMNI_KIT_ACCEPT_EULA=YES
if [ "$(id -u)" = 0 ]; then export OMNI_KIT_ALLOW_ROOT=1; fi
export TORCHINDUCTOR_COMPILE_THREADS=2
python scripts/list_envs.py
python -m pytest -q
python scripts/preflight.py --headless
```

短训先跳过 500 轮预训练，确认世界模型、策略和价值网络都能更新。每次新训练、评测或分支都换一个尚未用过的目录名。已在服务器运行过的样例使用 course_smoke、course_resume、course_batch 和 course_eval。

```bash
RUN=lab_$(date +%Y%m%d_%H%M%S)
python scripts/supermimic/train.py --run-id "$RUN" --headless \
  --num-envs 16 --wm-batch 32 --pi-batch 32 --wm-only-iters 0 \
  --verify-iterations 2 --no-compile --action-noise 0
cat "runs/$RUN/verification.json"
CKPT="runs/$RUN/last.pt"
python scripts/supermimic/evaluate.py --run-id "${RUN}_eval" --resume "$CKPT" --headless
python scripts/supermimic/play.py --checkpoint "$CKPT" --motion dance1_subject3 --steps 5 --headless --no-ghost
python scripts/supermimic/train.py --run-id "${RUN}_resume" --resume "$CKPT" --verify-iterations 1 --headless
```

服务器实测 19 项测试通过。16 个环境的两轮短训采集了 1,104 条转移，世界模型、策略、价值网络分别更新 20、2、40 次。该策略在 40 段动作上均提前终止。这一步只检查软件流程。评测结果保存在 `runs/${RUN}_eval/evaluation.json`，先查看每段的完成步数和失败标记，再看回报和水平误差。

## 3. 正式实验

下面的命令会启动长时间训练。请确认剩余计算时间和磁盘空间。日志、权重和评测写入 runs/。开始时先不要同时启动其他大显存任务。

```bash
RUN=direct_100k
python scripts/supermimic/train.py --run-id "$RUN" --headless \
  --iterations 100000 --action-noise 0 --no-tensorboard-launch
```

在另外的终端激活相同环境。训练完成后可用下列命令评测最终版本、按轮次依次评测所有已保存权重或查看曲线。最后一条命令只在有窗口的机器上使用。

```bash
RUN=direct_100k
python scripts/supermimic/evaluate.py --run-id "${RUN}_final" --resume "runs/$RUN/last.pt" --headless
python scripts/supermimic/watch.py --run-id "$RUN" --once
python scripts/supermimic/launch_tensorboard.py --run-id "$RUN"
python scripts/supermimic/play.py --checkpoint "runs/$RUN/last.pt" --motion dance1_subject3 --loop
```

只对未达到目标轮数的中断训练，使用同一运行名与其最新 last.pt 恢复。选择旧权重时创建新运行名。不要在续训或评测前改动受指纹校验的文件。只加载来源可信的权重。旧教学版的第 94,000 轮和第 100,000 轮权重无法通过本章 Direct 版的兼容性检查。请使用本章训练得到的权重。

## 4. 阅读路线

从 source/supermimic/supermimic/tasks/direct/supermimic 进入，按以下顺序阅读。

1. __init__.py、supermimic_env_cfg.py 和 supermimic_env.py 完成注册、配置与 Direct 回调。
2. robot.py、kinematics.py、rotations.py、motion.py 和 mdp.py 定义关节、参考帧和跟踪目标。
3. env.py 的 TrackingState 保存每个环境的游标、域随机化和终止前的转移。
4. buffer.py、networks.py、trainer.py 依次实现回放、动力学模型和想象更新。
5. scripts/supermimic/ 提供训练、评测、回放与监控。来源和授权见 licenses/。

仓库不附带训练权重。两轮短训只验证程序流程。历史长训指标不能当作这次运行的成绩。
