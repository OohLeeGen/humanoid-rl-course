# Chapter2_EnvironmentSetup：2.2 Windows 环境配置资产

> 本节脚本采用可迁移路径：请先将终端当前目录切换到本项目的工程根目录，再执行命令。脚本会根据自身位置寻找各章节目录，不依赖固定用户目录。

本目录对应第 2.2 节，面向 **Windows 11 + NVIDIA RTX GPU** 读者。课程已验证基线：Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2、PyTorch 2.7.0+cu128、tensordict 0.8.3。

## 使用顺序

在 PowerShell 中进入工作区后执行：

```powershell
Set-Location <项目根目录>
& .\Chapter2_EnvironmentSetup\scripts\Test-IsaacLabWindows.ps1
```

全部检查通过后，验证课程项目的最小训练：

```powershell
& .\Chapter2_EnvironmentSetup\scripts\Test-CourseProject.ps1
```

该命令会运行 `walk` 任务 32 个环境、2 次迭代；成功时在 `Chapter3_TienKungLab\logs\walk\` 生成时间戳运行目录、参数 YAML、TensorBoard 事件文件和 checkpoint。

## 前置条件

1. Windows 11、支持 CUDA 的 NVIDIA RTX GPU 和最新 NVIDIA Windows 驱动；用 `nvidia-smi` 验证驱动。
2. 已安装 Miniconda/Anaconda，并创建 `isaaclab` 环境。
3. 已安装 Isaac Sim 5.1.0 和 Isaac Lab 2.3.2；Windows 长路径支持应已开启。
4. 已完成本课程提供的本地 USD 资产转换。课程项目不依赖在线 Nucleus 资产。

> `nvidia-smi` 中的 CUDA Version 是驱动可兼容的最高 CUDA 版本，不等同于本机安装的 CUDA Toolkit；PyTorch wheel 不要求与该数值完全相同。以 `torch.version.cuda`、`torch.cuda.is_available()` 和实际 Isaac Lab 验证结果为准。

## 本机验证记录

2026-08-17 已在 Windows 11、RTX 4060 Laptop GPU 上通过：Python 3.11.15、PyTorch 2.7.0+cu128、CUDA 可用、tensordict 0.8.3；`walk --num_envs 32 --headless --max_iterations 2` 生成了 `model_0.pt`、`model_1.pt`、参数快照与 TensorBoard 事件文件。

## Windows 注意事项

- Isaac Sim 脚本使用 `python.exe -u` 直接调用，避免 `conda run` 启动阶段卡死。
- 训练前设置 `GIT_PYTHON_GIT_EXECUTABLE`；脚本已设置课程默认路径。若 Git 安装位置不同，请修改脚本变量。
- 训练后 Kit 可能无法退出。确认日志和 checkpoint 已写入后，再使用 `taskkill /IM python.exe /F`。
- GUI 脚本需预加载 `h5py`；PrintWindow 截图前应持续渲染，否则可能截图全黑。
