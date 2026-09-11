# 对应文档: §2.2 仿真环境配置方法 - Windows 环境诊断
# 在 PowerShell 中运行：& .\scripts\Test-IsaacLabWindows.ps1
[CmdletBinding()]
param(
    [string]$CondaEnv = "isaaclab"
)

$ErrorActionPreference = "Stop"
$results = [System.Collections.Generic.List[object]]::new()

function Add-Check {
    param([string]$Name, [bool]$Passed, [string]$Detail)
    $results.Add([PSCustomObject]@{ Check = $Name; Passed = $Passed; Detail = $Detail })
}

try {
    $os = Get-CimInstance Win32_OperatingSystem
    Add-Check "Windows" ($os.Caption -like "*Windows 11*") "$($os.Caption) ($($os.Version))"
} catch {
    Add-Check "Windows" $false $_.Exception.Message
}

try {
    $gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match "NVIDIA" } | Select-Object -First 1
    Add-Check "NVIDIA GPU" ($null -ne $gpu) ($(if ($gpu) { $gpu.Name } else { "No NVIDIA GPU found" }))
} catch {
    Add-Check "NVIDIA GPU" $false $_.Exception.Message
}

$nvidiaSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
    $summary = & $nvidiaSmi.Source --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
    Add-Check "NVIDIA driver" ($LASTEXITCODE -eq 0) ($summary -join "; ")
} else {
    Add-Check "NVIDIA driver" $false "nvidia-smi.exe is not on PATH. Install or repair the NVIDIA Windows driver."
}

$conda = Get-Command conda.exe -ErrorAction SilentlyContinue
if (-not $conda) {
    Add-Check "Conda" $false "conda.exe is not on PATH. Open Anaconda Prompt or initialize Conda for PowerShell."
} else {
    $python = & $conda.Source run -n $CondaEnv python -c "import sys; print(sys.executable); print(sys.version.split()[0])" 2>$null
    Add-Check "Conda environment" ($LASTEXITCODE -eq 0) ($python -join "; ")
}

if ($conda) {
    $packages = & $conda.Source run -n $CondaEnv python -c "import torch, tensordict; print('torch=' + torch.__version__); print('torch_cuda=' + str(torch.version.cuda)); print('cuda_available=' + str(torch.cuda.is_available())); print('tensordict=' + tensordict.__version__)" 2>$null
    Add-Check "PyTorch and tensordict" ($LASTEXITCODE -eq 0) ($packages -join "; ")
}

$projectRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$isaacLabRoot = Join-Path $projectRoot "IsaacLab"
$chapter3Root = Join-Path $projectRoot "Chapter3_TienKungLab"
Add-Check "IsaacLab source" (Test-Path (Join-Path $isaacLabRoot "isaaclab.bat")) $isaacLabRoot
Add-Check "Course project" (Test-Path (Join-Path $chapter3Root "legged_lab\scripts\train.py")) $chapter3Root

$results | Format-Table -AutoSize
if ($results.Passed -contains $false) {
    Write-Error "One or more checks failed. Review the Detail column before continuing."
}

Write-Host "`nNotes:" -ForegroundColor Cyan
Write-Host "- nvidia-smi reports the driver-supported CUDA compatibility level, not necessarily an installed CUDA Toolkit." 
Write-Host "- This course baseline is Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2, torch 2.7.0+cu128, tensordict 0.8.3."
