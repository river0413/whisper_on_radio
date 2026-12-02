param(
    [string]$BasePython = 'python',
    [string]$MainEnv = 'G:\Python\venv-whisper-radio',
    [string]$QwenEnv = 'G:\Python\venv-qwen-asr',
    [string]$TorchIndexUrl
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

foreach ($envPath in @($MainEnv, $QwenEnv)) {
    $python = Join-Path $envPath 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (Test-Path -LiteralPath $envPath) {
            throw "目标目录已存在但没有 Python，未覆盖: $envPath"
        }
        & $BasePython -m venv $envPath
        if ($LASTEXITCODE) { throw "创建虚拟环境失败: $envPath" }
    }
}

$mainPython = Join-Path $MainEnv 'Scripts\python.exe'
$qwenPython = Join-Path $QwenEnv 'Scripts\python.exe'
& $mainPython -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE) { throw '主环境依赖安装失败' }
if ($TorchIndexUrl) {
    & $qwenPython -m pip install torch --no-deps --index-url $TorchIndexUrl
    if ($LASTEXITCODE) { throw 'Qwen 环境 PyTorch 安装失败' }
}
& $qwenPython -m pip install -r (Join-Path $root 'requirements.txt') -r (Join-Path $root 'requirements-qwen-asr.txt')
if ($LASTEXITCODE) { throw 'Qwen 环境依赖安装失败' }
Write-Host "环境安装完成: $MainEnv ; $QwenEnv"
