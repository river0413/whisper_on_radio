param(
    [Parameter(Mandatory = $true)][string]$Audio,
    [string]$PromptFile,
    [string]$TermsFile,
    [string]$ReferenceFile,
    [string]$LyricsReferenceFile,
    [string]$ProofreadThinking,
    [ValidateSet("whisper", "qwen3")][string]$AsrBackend,
    [switch]$NoQwenAssist,
    [string]$MainPython,
    [string]$QwenPython,
    [switch]$OfflineQwen,
    [switch]$Diarize,
    [int]$NumSpeakers = 2,
    [double]$DiarizeMergeThreshold = 0.80,
    [switch]$SaveGallery,
    [string]$SpeakerCast,
    [switch]$NoSpeakerLabels,
    [switch]$SkipProofread
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

# 让 Python 的中文进度与错误信息在本控制台正确显示
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
if (-not $env:PYTHONIOENCODING) { $env:PYTHONIOENCODING = 'utf-8' }

# Python 侧会自动读 .env；PowerShell 侧也读同样的值，避免默认值覆盖用户配置
function Get-DotEnvValue([string]$Name) {
    $envFile = Join-Path $root '.env'
    if (-not (Test-Path -LiteralPath $envFile)) { return $null }
    foreach ($line in Get-Content -LiteralPath $envFile -Encoding UTF8) {
        if ($line -match "^\s*$([regex]::Escape($Name))\s*=\s*(.*)$") {
            return $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return $null
}

# 解释器优先级：命令行参数 > 当前环境变量 > .env > 默认路径
function Resolve-Python([string]$Explicit, [string]$Name, [string]$Default) {
    if ($Explicit) { return $Explicit }
    $value = [Environment]::GetEnvironmentVariable($Name)
    if (-not $value) { $value = Get-DotEnvValue $Name }
    if (-not $value) { return $Default }
    return $value
}

$MainPython = Resolve-Python $MainPython 'MAIN_PYTHON' `
    'G:\Python\venv-whisper-radio\Scripts\python.exe'
$QwenPython = Resolve-Python $QwenPython 'QWEN_PYTHON' `
    'G:\Python\venv-qwen-asr\Scripts\python.exe'

# 推理默认开启（推理 token 计入 PROOFREAD_MAX_TOKENS，默认 384k）；
# 可用 -ProofreadThinking disabled 或环境变量 / .env 的 PROOFREAD_THINKING 关闭。
if (-not $ProofreadThinking) {
    $resolvedThinking = $env:PROOFREAD_THINKING
    if (-not $resolvedThinking) { $resolvedThinking = Get-DotEnvValue 'PROOFREAD_THINKING' }
    if (-not $resolvedThinking) { $resolvedThinking = 'auto' }
    $ProofreadThinking = $resolvedThinking
}
$proofreadLines = Get-DotEnvValue 'PROOFREAD_LINES'
if (-not $env:PROOFREAD_LINES -and $proofreadLines) { $env:PROOFREAD_LINES = $proofreadLines }
$proofreadMaxTokens = Get-DotEnvValue 'PROOFREAD_MAX_TOKENS'
if ($proofreadMaxTokens) { $env:PROOFREAD_MAX_TOKENS = $proofreadMaxTokens }
Write-Host ("校对设置: 推理={0}，分批={1} 条，输出上限={2} tokens" -f `
    $ProofreadThinking, $(if ($env:PROOFREAD_LINES) { $env:PROOFREAD_LINES } else { '默认' }), `
    $(if ($env:PROOFREAD_MAX_TOKENS) { $env:PROOFREAD_MAX_TOKENS } else { '默认' }))
if ($PromptFile -and -not (Test-Path $PromptFile)) {
    Write-Error "找不到辅助文档: $PromptFile"
    exit 1
}
if ($TermsFile -and -not (Test-Path $TermsFile)) {
    Write-Error "找不到术语表文件: $TermsFile"
    exit 1
}
if ($ReferenceFile -and -not (Test-Path $ReferenceFile)) {
    Write-Error "找不到 Hy-MT 参考文档: $ReferenceFile"
    exit 1
}
if ($LyricsReferenceFile -and -not (Test-Path $LyricsReferenceFile)) {
    Write-Error "找不到歌词参考文件: $LyricsReferenceFile"
    exit 1
}
if (-not (Test-Path -LiteralPath $MainPython -PathType Leaf)) {
    throw "找不到主环境 Python: $MainPython。请先运行 .\setup_environments.ps1，或在 .env 中设置 MAIN_PYTHON，或使用 -MainPython 指定路径。"
}
if (-not $Diarize -and $env:DIARIZE_SPEAKERS -eq '1') { $Diarize = $true }
if (-not $env:DIARIZE_NUM_SPEAKERS) { $env:DIARIZE_NUM_SPEAKERS = "$NumSpeakers" }
if (-not $env:DIARIZE_MERGE_THRESHOLD) { $env:DIARIZE_MERGE_THRESHOLD = "$DiarizeMergeThreshold" }
if ($Diarize -and -not (Test-Path -LiteralPath $QwenPython -PathType Leaf)) {
    throw "说话人分析依赖 PyTorch + speechbrain，需要 Qwen 环境 Python: $QwenPython。请先运行 .\setup_environments.ps1，或使用 -QwenPython 指定路径。"
}
if ($SpeakerCast -and -not $Diarize) {
    throw "-SpeakerCast 需要同时启用 -Diarize（说话人复核依赖声学分析结果）。"
}
$wav = & $MainPython "$root\scripts\01_get_audio.py" $Audio
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$tempDir = [System.IO.Path]::GetFullPath((Join-Path $root "work\temp"))
$speakersJson = $null
try {
    if ($Diarize) {
        # 说话人分析（Silero VAD + ECAPA-TDNN）在 Qwen 环境（PyTorch）中运行，结果 JSON 存入 work\diarization\json
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($wav)
        $speakersJson = Join-Path $root "work\diarization\json\$stem.speakers.json"
        $diarizeArgs = @("$root\scripts\01b_diarize_speakers.py", $wav, "-o", $speakersJson,
            "--num-speakers", "$NumSpeakers", "--merge-threshold", "$DiarizeMergeThreshold")
        if ($SaveGallery) { $diarizeArgs += "--save-gallery" }
        & $QwenPython @diarizeArgs
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        if (-not (Test-Path -LiteralPath $speakersJson)) {
            throw "说话人分析完成但未找到输出文件: $speakersJson"
        }
    }
    $resolvedAsrBackend = $AsrBackend
    if (-not $resolvedAsrBackend) { $resolvedAsrBackend = $env:ASR_BACKEND }
    if (-not $resolvedAsrBackend) { $resolvedAsrBackend = Get-DotEnvValue 'ASR_BACKEND' }
    if (-not $resolvedAsrBackend) { $resolvedAsrBackend = 'whisper' }
    $transcriptionArgs = @($wav, "--backend", $resolvedAsrBackend)
    if ($NoQwenAssist) { $transcriptionArgs += "--no-qwen-assist" }
    # Whisper 在主环境运行，Qwen3 后端在独立环境运行；两者不互相导入对方的依赖
    $transcribePython = $MainPython
    if ($resolvedAsrBackend -eq 'qwen3') {
        if (-not (Test-Path -LiteralPath $QwenPython -PathType Leaf)) {
            throw "找不到 Qwen 环境 Python: $QwenPython。请先运行 .\setup_environments.ps1，或在 .env 中设置 QWEN_PYTHON，或使用 -QwenPython 指定路径。"
        }
        $transcribePython = $QwenPython
    }
    $previousOffline = $env:HF_HUB_OFFLINE
    try {
        if ($OfflineQwen) { $env:HF_HUB_OFFLINE = '1' }
        $ja = & $transcribePython "$root\scripts\02_transcribe_srt.py" @transcriptionArgs
        $transcribeExitCode = $LASTEXITCODE
    } finally {
        if ($null -eq $previousOffline) {
            Remove-Item Env:\HF_HUB_OFFLINE -ErrorAction SilentlyContinue
        } else {
            $env:HF_HUB_OFFLINE = $previousOffline
        }
    }
    if ($transcribeExitCode) { exit $transcribeExitCode }
    # 临时 WAV 仅用于说话人分析与转录，用完立即删除
    if ($wav -and (Test-Path -LiteralPath $wav) -and ([System.IO.Path]::GetFullPath($wav)).StartsWith($tempDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $wav -Force -ErrorAction SilentlyContinue
    }
    $translationArgs = @($ja)
    if ($TermsFile) {
        $translationArgs += @("--terms-file", $TermsFile)
    }
    if ($ReferenceFile) {
        $translationArgs += @("--reference-file", $ReferenceFile)
    }
    $zh = & $MainPython "$root\scripts\03_translate_srt.py" @translationArgs
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    $proofreadArgs = @($ja, "--zh-srt", $zh, "--proofread-thinking", $ProofreadThinking, "--cleanup-temp")
    if ($ReferenceFile) {
        $proofreadArgs += @("--reference-file", $ReferenceFile)
    }
    if ($PromptFile) {
        $proofreadArgs += @("--proofread-prompt-file", $PromptFile)
    }
    if ($TermsFile) {
        $proofreadArgs += @("--terms-file", $TermsFile)
    }
    if ($LyricsReferenceFile) {
        $proofreadArgs += @("--lyrics-reference", $LyricsReferenceFile)
    }
    if ($speakersJson) {
        $proofreadArgs += @("--speakers-json", $speakersJson)
        if ($SpeakerCast) { $proofreadArgs += @("--speaker-cast", $SpeakerCast) }
        if ($NoSpeakerLabels) { $proofreadArgs += "--no-speaker-labels" }
    }
    if ($SkipProofread) {
        # 跳过 DeepSeek 校对：日文转录 + 中文初译直接合成双语字幕并删除中间 SRT
        & $MainPython "$root\scripts\04b_merge_bilingual.py" $ja --zh-srt $zh --cleanup-temp
        exit $LASTEXITCODE
    }
    & $MainPython "$root\scripts\04_proofread_srt.py" @proofreadArgs
    exit $LASTEXITCODE
} finally {
    if ($wav -and (Test-Path -LiteralPath $wav) -and ([System.IO.Path]::GetFullPath($wav)).StartsWith($tempDir, [System.StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $wav -Force -ErrorAction SilentlyContinue
    }
}
