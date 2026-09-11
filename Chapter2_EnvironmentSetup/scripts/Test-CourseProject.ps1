# 对应文档: §2.2 仿真环境配置方法 - Isaac Lab 最小验证
# 在 PowerShell 中运行：& .\scripts\Test-CourseProject.ps1
[CmdletBinding()]
param(
    [int]$NumEnvs = 32,
    [int]$MaxIterations = 2,
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$chapter3Root = Join-Path $projectRoot "Chapter3_TienKungLab"
$python = $PythonPath
if ([string]::IsNullOrWhiteSpace($python)) {
    $pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pythonCommand) {
        $python = $pythonCommand.Source
    }
}

if (-not (Test-Path $python)) {
    throw "Cannot find Python. Activate the Isaac Lab environment or pass -PythonPath <path-to-python.exe>."
}
if (-not (Test-Path (Join-Path $chapter3Root "legged_lab\scripts\train.py"))) {
    throw "Cannot find Chapter3_TienKungLab. Keep this script under the Project workspace."
}

$gitCommand = Get-Command git.exe -ErrorAction SilentlyContinue
if ($gitCommand) {
    $env:GIT_PYTHON_GIT_EXECUTABLE = $gitCommand.Source
}
Set-Location $chapter3Root
& $python -u legged_lab/scripts/train.py --task walk --num_envs $NumEnvs --headless --max_iterations $MaxIterations
if ($LASTEXITCODE -ne 0) {
    throw "The minimum walk training command failed with exit code $LASTEXITCODE."
}
