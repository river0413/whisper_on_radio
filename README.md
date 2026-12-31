# 日语广播转录与中日双语字幕
一套面向日语广播音频的 Windows 命令行工具：将音频转成日文字幕，使用本地模型生成中文初译，再按需调用 DeepSeek 校对，输出中日双语 SRT。脚本可单独运行，也可通过 PowerShell 一键完成整个流程。

## 工作流程

```text
音频
  -> 16 kHz 单声道 WAV
  -> faster-whisper 或 Qwen3-ASR + ForcedAligner 日文转录（.ja.srt）
  -> Ollama / Hy-MT 中文初译（.zh.srt）
  -> DeepSeek 校对（.zh-ja.srt）
```

音频转 WAV、ASR 转录和 Hy-MT 初译都在本机运行。默认 ASR 是 faster-whisper；可选安装 Qwen3-ASR-0.6B 与 Qwen3-ForcedAligner-0.6B 后切换后端。Whisper 模式默认会把低置信度片段交给 Qwen 重新识别；校对步骤会调用 DeepSeek API；一键流程默认校对全部字幕，因此会产生 API 用量。也可以选择只把质量门控标记为可疑或疑难的字幕发送给 API。

## 环境要求

- Windows 10/11 和 PowerShell
- Python 3.10 或更高版本
- [FFmpeg](https://ffmpeg.org/)；安装后确认 `ffmpeg` 可在终端中运行
- [Ollama](https://ollama.com/)；用于运行 Hy-MT 中文初译模型
- DeepSeek API 密钥；用于字幕校对

首次转录时，faster-whisper 会下载所选模型。默认模型为 `large-v3-turbo`，缓存到项目的 `models\` 目录；模型文件较大，不会提交到 Git。

Qwen3 是可选依赖；一键流程将主程序和 Qwen 放在两个独立的虚拟环境中，避免 PyTorch/Transformers 依赖冲突。

```powershell
.\setup_environments.ps1
```

默认目录为 `G:\Python\venv-whisper-radio` 和 `G:\Python\venv-qwen-asr`，可用安装脚本的 `-MainEnv`、`-QwenEnv` 和 `-BasePython` 修改；一键流程从 `.env` 的 `MAIN_PYTHON`、`QWEN_PYTHON` 读取对应的 `Scripts\python.exe`，安装到其他位置时请同步修改这两项。需 CUDA 版 PyTorch 时，可按本机驱动情况显式指定安装源，例如 `.\setup_environments.ps1 -TorchIndexUrl https://download.pytorch.org/whl/cu128`；默认安装源不保证 CUDA 支持。

Qwen 模型在首次运行时自动下载到 Hugging Face 缓存。默认使用 `Qwen/Qwen3-ASR-0.6B` 和 `Qwen/Qwen3-ForcedAligner-0.6B`；两者均可在 `.env` 中通过 `QWEN3_ASR_MODEL`、`QWEN3_ALIGNER_MODEL` 指定本地目录或其他模型标签。虚拟环境无法解决 Hugging Face 连接超时：如果两个模型已完整缓存，可在一键流程中传入 `-OfflineQwen`，禁止联网并使用缓存；缓存不完整时需要先联网下载或指定完整本地模型目录。Qwen 后端默认自动选择设备和精度，可通过 `QWEN3_DTYPE`、`WHISPER_DEVICE` 调整。完整 Qwen 流程需要 FFmpeg/ffprobe；长音频会拆成不超过 4 分钟的片段并使用少量重叠，以适配对齐器时长限制。

## 安装与配置

在 PowerShell 中克隆项目并安装 Python 依赖：

```powershell
git clone https://github.com/river0413/whisper-on-radio.git
cd whisper-on-radio
.\setup_environments.ps1
```

复制环境变量模板并编辑 `.env`，至少填写 `DEEPSEEK_API_KEY`：

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env` 包含密钥，只保存在本机，不要提交或分享。其他常用设置包括 Whisper 模型、Ollama 服务地址和 Hy-MT 模型标签；默认值见 [.env.example](.env.example)。

翻译时脚本会先检查 Ollama 服务；本机默认服务未运行时，会自动执行 `ollama serve` 并等待服务就绪。请先安装 Ollama、将 `ollama` 命令加入 `PATH`，并确保 `.env` 中指定的模型已下载。默认单次上下文上限为 1800 tokens，低于 2048；可用 `.env` 的 `OLLAMA_NUM_CTX` 或 `--num-ctx` 调整，范围为 1–2047。

初译请求会复用脚本 05 的字符启发式估算实际系统提示词、术语/参考资料和字幕内容，默认每次请求最多 900 个估算输入 tokens（`OLLAMA_MAX_INPUT_TOKENS` 或 `--max-input-tokens`）。超过上限时自动拆成更小的字幕组；每次请求的 `num_ctx` 则按估算输入、预期输出和 64-token 余量动态设置，且不超过 `OLLAMA_NUM_CTX`。估算不是模型 tokenizer 的精确值；减小上下文可以降低显存需求，但如果模型权重本身无法放入显存，仍可能由 Ollama 部分分配到 CPU。

Ollama 返回 500 等临时错误或连接超时时，初译会最多尝试 3 次，并显示服务端错误信息。每完成一批字幕会在输出旁保存 `*.zh.srt.translation-checkpoint.json`；失败后使用相同输入和配置重新运行翻译脚本即可续译，成功生成字幕后删除进度文件。若原字幕、模型、术语表或参考资料等发生变化，程序会拒绝使用旧进度，需检查并移走进度文件或指定其他输出路径。进度文件包含译文，请按字幕文件同样保护。改动前已经中断的运行没有进度文件，无法恢复此前未保存的翻译。若 Ollama 持续返回 500，请根据显示的服务端错误检查 Ollama 日志和内存/显存；重试无法修复持续性的服务故障。

例如，续译已有的日文字幕（如原运行使用了术语表、参考资料或自定义输出，也要传入相同参数）：

```powershell
& G:\Python\venv-whisper-radio\Scripts\python.exe scripts\03_translate_srt.py ".\work\radio.ja.srt"
```

```powershell
ollama pull hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M
```

如果你使用其他 Ollama 模型，请将 `.env` 中的 `HY_MT_MODEL` 改为对应标签。

### 可选：说话人分析

说话人分析依赖 PyTorch，建议复用 Qwen 虚拟环境，并将 ECAPA-TDNN 模型放在 `models\speechbrain`。先安装与现有 PyTorch 版本及 CUDA 构建匹配的 `torchaudio`，再安装可选依赖。当前 `venv-qwen-asr` 使用 `torch 2.11.0+cu128`，对应命令为：

```powershell
$qwenPython = 'G:\Python\venv-qwen-asr\Scripts\python.exe'
& $qwenPython -m pip install --index-url https://download.pytorch.org/whl/cu128 "torchaudio==2.11.0+cu128"
& $qwenPython -m pip install -r requirements-diarization.txt
```

转换音频后可单独运行说话人分析。默认按 2 位说话人聚类；用 `--num-speakers` 指定人数（三人节目传 3），`--save-gallery` 会把未能匹配到声纹库的新说话人以 `SPEAKER_xx` 存入默认的 `work\diarization\json\voiceprints.json`：

```powershell
& $qwenPython scripts\01b_diarize_speakers.py ".\work\temp\radio.wav" `
  --model-dir ".\models\speechbrain" `
  --num-speakers 3 `
  --save-gallery
```

结果 JSON 默认输出到 `work\diarization\json\<音频名>.speakers.json`（若传入 `--save-binary-cache`，二进制中间文件 `*.npy` 会存入 `work\diarization\bin\`），包含每段语音的起止时间、说话人（匹配到声纹库时为人名，否则为 `SPEAKER_xx`）和置信度。可用 `--match-threshold`（默认 0.55）调整簇质心与声纹库的余弦相似度阈值，`--window-sec` / `--step-sec` 调整子窗时长与步长，`--merge-threshold` / `--min-cluster-sec` 控制簇合并与吸收。

也可使用 `--enroll "姓名=音频.wav"` 将已知说话人的干净语音注册到声纹库。

#### 说话人分析算法

ECAPA-TDNN 对输入长度敏感，短片段补零会显著拉低同一人相邻片段之间的相似度，因此脚本只送入原长片段、不补零：

1. Silero VAD 切出语音段，丢弃短于 `--min-segment-sec`（默认 0.6 s）的段；
2. 每个语音段切成 3 s 子窗（步长 1.5 s，子窗不跨越段边界，不补零），每个子窗单独取一个 ECAPA-TDNN 嵌入——长段里换人时，前后子窗会落入不同簇；
3. 对全部子窗做 complete-linkage 层次聚类（余弦距离），固定 `k = --num-speakers`；质心相似度高于 `--merge-threshold`（默认 0.80）的簇合并（同一人被拆成两簇），总时长不足 `--min-cluster-sec`（默认 30 s）的簇并入最近邻；最后按总发言时长重排簇编号；
4. 段内连续同簇子窗合并为 run，不足 1 s 的 run 丢弃，再跨段合并相邻同说话人片段；
5. 每个簇的质心与声纹库做一次贪心匹配（一个簇只能对应一个已注册说话人），未匹配的簇命名为 `SPEAKER_xx`。

该流程适合 2～4 人的广播/对谈节目，不适用于人数很多或频繁抢话的场景。若两位说话人被合并为一簇，可提高 `--num-speakers`（允许大于实际人数，多余的簇会被合并或吸收）；若 minority 说话人的短语音仍被并入多数簇，可提高 `--min-segment-sec` 只保留较长片段。

#### 在一键流程中启用说话人分析

```powershell
.\run_all.ps1 -Audio ".\radio.mp3" -Diarize -NumSpeakers 3
```

`-Diarize` 会在音频转换后、转录前运行说话人分析（需要 Qwen 环境中的 PyTorch + speechbrain），生成 `<音频名>.speakers.json`；校对步骤会读取该文件，在每条日文字幕前加上 `【说话人】` 标签供 DeepSeek 判断人称、语气与换人，最终双语字幕也会保留该标签。加 `-NoSpeakerLabels` 可让标签只用于校对、不出现在最终字幕中；`-SaveGallery` 等价于单独运行时的 `--save-gallery`。也可在 `.env` 中设置 `DIARIZE_SPEAKERS=1` 默认启用。

#### 用对话内容复核说话人（推荐）

声纹聚类对音色接近的两位说话人（例如两位女声）经常分不开：它只看音色，不看"谁在回答谁"。节目嘉宾已知时，把出演名单告诉校对步骤，DeepSeek 会结合对话内容重新判断每条字幕是谁说的：

```powershell
.\run_all.ps1 -Audio ".\radio.mp3" -Diarize -NumSpeakers 2 `
  -SpeakerCast "進藤あまね,西尾夕香"
```

`-SpeakerCast` 接受逗号分隔的出演名单，按"主持人、嘉宾"的顺序填写（名单第一位会作为主持人提示给模型）。流程变为：

1. 声纹聚类先给每条字幕打一个**可能出错的**声学标签（`SPEAKER_00` 等，或声纹库匹配到的人名）；
2. 校对前另发一次请求，把每条字幕的"编号、声学标签、日文原文"连同出演名单交给 DeepSeek，让它结合上下文（自我介绍、接话关系、称呼）判断说话人；模型只能从"出演名单 + 声学标签"中选择，缺号会重试一次；
3. **最终字幕以 DeepSeek 的判断为准**；校对请求本身仍带着声学标签，只用它来辅助判断人称与语气。若复核请求失败或未启用 `-SpeakerCast`，则回退到声学标签。

单独运行校对脚本时对应 `--speaker-cast "進藤あまね,西尾夕香"`（需同时提供 `--speakers-json`）。复杂数人节目里，最终结果仍建议对照音频人工抽查几个换人点。

## 一键生成双语字幕

```powershell
.\run_all.ps1 -Audio ".\radio.mp3"
```

脚本按顺序执行音频转换、（可选）说话人分析、日语转录、本地中文初译和 DeepSeek 全量校对。Whisper 后端使用主环境（`MAIN_PYTHON`），Qwen3 后端和说话人分析使用独立环境（`QWEN_PYTHON`），两个环境互不导入对方的依赖。解释器路径按“命令行参数 > 当前环境变量 > `.env` > 默认路径”的顺序解析：可在 `.env` 中设置 `MAIN_PYTHON`、`QWEN_PYTHON`，也可用 `-MainPython`、`-QwenPython` 临时覆盖。已缓存 Qwen 模型且网络不可用时可运行 `.\run_all.ps1 -Audio ".\radio.mp3" -OfflineQwen`。可选参数：

```powershell
.\run_all.ps1 -Audio ".\radio.mp3" `
  -TermsFile ".\terms.json" `
  -ReferenceFile ".\program-notes.md" `
  -PromptFile ".\proofreading.md"
```

需要标注说话人时加 `-Diarize -NumSpeakers 3`（详见下文“说话人分析”），最终字幕的日文行会带上 `【说话人】` 前缀。

ASR 后端默认是 Whisper。可以在本次运行中切换到 Qwen：

```powershell
.\run_all.ps1 -Audio ".\radio.mp3" -AsrBackend qwen3
```

也可以在 `.env` 中设置 `ASR_BACKEND=qwen3` 作为默认值；命令行 `-AsrBackend` 优先级更高。单独运行转录脚本时同样支持 `--backend qwen3` 或 `ASR_BACKEND=qwen3`：

```powershell
& G:\Python\venv-qwen-asr\Scripts\python.exe scripts\02_transcribe_srt.py ".\work\radio.wav" --backend qwen3
```

若使用默认 Whisper 后端但不想自动调用 Qwen 辅助，可在一键流程中传入 `-NoQwenAssist`，或单独运行时传入 `--no-qwen-assist`。

### 转录判定状态机

Whisper 的逐片段取舍集中在 [scripts/transcribe_fsm.py](scripts/transcribe_fsm.py)，不再散落在转录脚本里：

```text
SANITIZE     空文本 / 压缩比超限           -> DROP_NOISE
SPEECH_GATE  疑似歌曲（需显式启用）        -> DROP_MUSIC
MUSIC_JUDGE  幻觉短语 / 短句低置信         -> DROP_NOISE
CONF_JUDGE   低置信且可修复（需重试开启）  -> REPAIR -> 重新判定
CONF_JUDGE   其余                          -> ACCEPT（低置信只做标记）
```

`REPAIR` 是过渡状态：转录脚本在同一段音频窗口上重新解码，选中的候选带着新的 `avg_logprob` 回到 `CONF_JUDGE`；没有合格候选时保留原文。

每个片段恰好进入一个终态，`DROP_*` 与 `ACCEPT` 均带 `reason`；默认阈值与抽取前完全一致，因此行为不变。开启 `--drop-music` 或设置 `WHISPER_DROP_MUSIC=1` 后，`no_speech_prob` 很高的片段会被判为 `DROP_MUSIC` 而不出字幕。需要调参时加 `--asr-trace asr.jsonl`，可得到逐片段的特征与判定原因（记录的是合并前的原始片段）。

歌曲判定目前只用 Whisper 自带的 `no_speech_prob` 作为代理特征：纯音乐、被识别成“音楽”一类单字、且 `no_speech_prob` 很低的段落仍可能漏过，此时只会被标记为低置信。要覆盖这类片段，需要在片段上附加基于音频的音乐分数（`music_score`），状态机已预留该字段，阈值由 `music_score_threshold` 与 `music_no_speech` 控制。

Qwen3 仍是可选的修复后端：`--backend qwen3` 直接整体使用它，Whisper 模式下的低置信度辅助也仍由它完成；其依赖、模型或推理不可用时会显示警告并保留 Whisper 原文。

Qwen 后端仍输出标准 `.ja.srt`，可继续用于中文翻译和校对。ForcedAligner 提供的是转录文本的时间戳，不是 Whisper 的 `avg_logprob` 置信度；因此 Qwen 生成的字幕不会带 Whisper 置信度元数据，基于低置信度自动筛选的流程不会将其识别为低置信度字幕。切换模型也不会保证识别结果与 Whisper 相同。

Whisper 后端默认启用低置信度辅助：当单个 Whisper 片段的 `avg_logprob <= ln(0.85) ≈ -0.1625` 时，脚本会用 Qwen3-ASR + ForcedAligner 重识别该片段；模型只在首次遇到此类片段时加载。该辅助与 Whisper 在同一个解释器内运行，因此需要在该环境中同时装有 Qwen 依赖；主环境默认只装 `requirements.txt`，此时会提示 Qwen 依赖缺失并保留 Whisper 原文。Qwen 返回有效文本时替换该片段，Qwen 依赖、模型或推理不可用时会显示警告并保留 Whisper 原文。替换后保留的置信度仍是 Whisper 对原片段的评分，不代表 Qwen 置信度。可用 `--no-qwen-assist` 或 `-NoQwenAssist` 关闭本次运行，也可设 `QWEN3_LOW_CONF_ASSIST=0`；阈值与后续低置信度标记共用 `WHISPER_CONFIDENCE_THRESHOLD`，默认等效 0.85。

### 低置信片段多次解码修复

除 Qwen 辅助外，Whisper 后端还可以对低置信片段做有限次重新解码并择优：

```powershell
python scripts/02_transcribe_srt.py input.wav --retry-low-confidence 2 --asr-trace asr.jsonl
```

每次尝试都在同一段音频窗口（原片段两端各留 `--retry-padding` 秒）上解码，依次使用 `beam5`、`beam5+上文提示`、`beam8+上文提示`。只有候选同时满足以下条件才会替换原片段：

- `avg_logprob` 比原片段高出 `--retry-min-gain`（默认 0.02）；
- 压缩比不过高、`no_speech_prob` 不超过 0.8；
- 文本长度与原片段相差在 0.6～1.8 倍之间，且字速合理（避免靠截断文本刷分）。

修复发生在状态机判定之前；被替换片段的新分数就是所选解码的真实 `avg_logprob`，每次尝试的分数与淘汰原因会写入 `--asr-trace`。没有合格候选、片段过短（<0.2s）、`no_speech_prob >= 0.85` 或解码失败时保留原文。该选项默认关闭，可用 `WHISPER_RETRY_ATTEMPTS` 设置默认次数；重试不改变时间轴，只影响文本与置信度标注。注意：`avg_logprob` 是同一窗口不同解码之间的相对分数，不是校准过的概率，阈值过小容易把“换了一种说法”误当成“更可信”。

- `-TermsFile`：UTF-8 JSON 术语表，统一节目名、人名等译法，例如 `{"番組名":"节目名称"}`。
- `-ReferenceFile`：UTF-8 Markdown 背景资料，供初译和校对参考。
- `-PromptFile`：UTF-8 Markdown 校对补充要求。
- `-LyricsReferenceFile`：带时间戳、日文和中文译文的 LRC 歌词文件。启用后会用 LRC 的时间轴重建字幕，不再合并短歌词片段，适合歌曲识别修正。
- `-ProofreadThinking disabled`：关闭校对推理；也可在 `.env` 中设置 `PROOFREAD_THINKING=disabled`。

默认开启校对推理，且模板的 `PROOFREAD_MAX_TOKENS` 上限较高。请根据模型能力和 API 预算调整 `.env` 中的 `PROOFREAD_THINKING`、`PROOFREAD_LINES` 和 `PROOFREAD_MAX_TOKENS`。关闭推理时，可从每批 50 条、`PROOFREAD_MAX_TOKENS=8192` 开始。

默认按类型分类输出到 `work\` 子目录，并在完成后自动清理中途临时文件（`.wav`、`.ja.srt`、`.zh.srt` 等）：

| 目录 / 文件 | 内容 |
|---|---|
| `work\temp\` | 临时 16 kHz WAV 及中途日文/中文中间稿（用完即删） |
| `work\subtitles\<名称>.zh-ja.srt` | 最终中日双语字幕，每条先日文后中文 |
| `work\subtitles\<名称>.zh-ja-romaji.srt` | 附带罗马音的双语校对字幕 |
| `work\diarization\json\` | 说话人识别结果 JSON（`*.speakers.json` 与 `voiceprints.json`） |
| `work\diarization\bin\` | 说话人识别二进制中间文件（`*.npy`） |
| `work\live\` | 实时翻译输出的 `.zh-ja.srt` 与 `.json`（GUI 未导出/打开时关闭会提示删除） |

`work\`、`models\`、音频文件和 `.env` 均已加入 `.gitignore`，不会随源码提交。首次下载模型或处理长音频时，运行时间和磁盘占用可能较大。

## 分步运行

如果需要检查或重复执行某个阶段，可以单独运行脚本：

```powershell
# 转换音频；默认输出 work\temp\radio.wav
python scripts\01_get_audio.py ".\radio.mp3"

# 日语转录；work 内音频默认生成 work\temp\radio.ja.srt
python scripts\02_transcribe_srt.py ".\work\temp\radio.wav"

# Ollama / Hy-MT 本地初译；work 内字幕默认生成 work\temp\radio.zh.srt
python scripts\03_translate_srt.py ".\work\temp\radio.ja.srt"

# 校对初译；默认生成 work\subtitles\radio.zh-ja.srt 与 radio.zh-ja-romaji.srt，并清理 temp 中间稿
python scripts\04_proofread_srt.py ".\work\temp\radio.ja.srt" `
  --zh-srt ".\work\temp\radio.zh.srt"
```

只精修质量门控标记的可疑/疑难字幕，可加 `--suspects-only`，减少发送给 DeepSeek 的内容：

```powershell
python scripts\04_proofread_srt.py ".\work\radio.ja.srt" `
  --zh-srt ".\work\radio.zh.srt" `
  --suspects-only
```

这种模式仍需要 DeepSeek API 密钥；若没有字幕被标记，则不会发送精修请求。门控使用启发式规则筛选，不代表自动确认翻译正确。省略 `--suspects-only` 则执行全量校对；校对过程中模型也可修正日文转录、合并字幕或删除确认无效的条目。

需要在调用 API 前估算输入和字幕输出的 token 数，可单独运行 `scripts\05_token_counter.py`。该工具不发送 API 请求，也不需要 API 密钥：

```powershell
# 估算日文字幕直接翻译
python scripts\05_token_counter.py ".\work\radio.ja.srt"

# 估算日文原文与中文初译的校对
python scripts\05_token_counter.py ".\work\radio.ja.srt" `
  --zh-srt ".\work\radio.zh.srt" `
  --proofread-lines 100 `
  --terms-file ".\terms.json" `
  --reference-file ".\program-notes.md" `
  --prompt-file ".\proofreading.md"
```

输入估算包括系统提示词、字幕批次和提供的参考内容；输出估算按原字幕/初译长度推算。计数基于字符启发式，并非模型 tokenizer 的精确结果；不会包含 API 重试或推理 token。

转录生成的 `.ja.srt` 会在字幕行尾保存 Whisper `avg_logprob` 元数据，例如 `<-0.75->`。启用低置信度 Qwen 辅助时，Qwen 替换文本仍保留原 Whisper 置信度元数据，方便后续复核；元数据表示 Whisper 对原片段的评分，不是 Qwen 的评分。中文初译不会把该标记发送给本地模型；使用 `--suspects-only` 时，低于或等于默认阈值 85%（`avg_logprob <= ln(0.85) ≈ -0.1625`）的行也会进入精修，并把置信度作为单独提示及相邻日文上下文提供给 DeepSeek。可用 `--confidence-threshold` 调整阈值。最终双语字幕会在低置信度行的日文后紧接百分比标注，例如 `【low conf：75.2%（概率近似）】`；该百分比是 `exp(avg_logprob) × 100%` 的模型概率近似值，不是经校准的识别正确率。最终双语 SRT 中，超过 50 个字符的字幕行会自动换行，优先在置信度标签前断行，其次在顿号等标点后断行。

可用 `--max-duration 300` 只转录音频开头五分钟，便于评估置信度阈值；例如：

```powershell
python scripts\02_transcribe_srt.py ".\work\INT_20261021013000_20261021020000.wav" `
  --max-duration 300
```

Whisper 支持注入专有名词，帮助识别节目名或人名：

```powershell
python scripts\02_transcribe_srt.py ".\work\radio.wav" `
  --initial-prompt "节目名、主持人名等日语专有名词" `
  --hotwords "节目名,主持人名"
```

各脚本的完整参数可通过 `--help` 查看，例如：

```powershell
python scripts\02_transcribe_srt.py --help
python scripts\03_translate_srt.py --help
python scripts\04_proofread_srt.py --help
```

## 实时翻译与透明悬浮字幕

除离线批处理外，可在 `gui.py` 的“实时翻译 (Live)”页边播边译，使用 `.env` 中的 `HY_MT_MODEL_FAST`（当前为 `hf.co/tencent/Hy-MT3-1.8B-GGUF`）低延迟输出中日双语字幕，并可开启置顶半透明/纯透明悬浮字幕窗。也可直接运行命令行：

```powershell
# 系统播放音频 (--source-type loopback) 回环采集与本地文件/网络流/设备采集
python scripts\07_live_translate.py --source-type loopback default

# ASR 与翻译 LLM 同时指定在 GPU 上运行（8GB 显存实测合计约 3.7GB）
python scripts\07_live_translate.py --source-type loopback default `
  --device cuda --ollama-num-gpu 99

# 仅 CPU 运行
python scripts\07_live_translate.py --source-type loopback default `
  --device cpu --ollama-num-gpu 0

# 回放 ASR/字幕 JSON（缺少中文的条目会自动翻译）
python scripts\07_live_translate.py ".\work\asr.json" --source-type json `
  --ollama-num-gpu 99 --emit-events

# 列出可用的系统播放输出设备
python scripts\07_live_translate.py --list-loopback

# 本地文件按实时倍速模拟播放
python scripts\07_live_translate.py ".\radio.mp3" --source-type file --pace 1.0
```

- **系统播放音频 (`--source-type loopback`)**：在 Windows 上通过 `soundcard` 的 WASAPI Loopback 录制所选播放设备的输出，只包含系统播放的声音，不会采集麦克风。依赖已列入 `requirements.txt`（`pip install -r requirements.txt`）。
- **本地文件 / 网络流 / DirectShow 录音设备**：仍通过 FFmpeg 采集（`--source-type file|stream|device`）。
- **ASR 与 LLM 同卡 GPU**：实时页的“GPU 加速”勾选 `ASR (Whisper) 使用 GPU` 与 `翻译 LLM (Ollama) 使用 GPU` 后，会分别传入 `--device cuda` 与 `--ollama-num-gpu 99`。右侧“实际运行”显示真实位置：ASR 读取 `model.device`，LLM 通过 Ollama `/api/ps` 的 `size_vram / size` 判断；若显存不足自动回退 CPU 或部分图层，会以橙色提示。也可用 `.env` 的 `WHISPER_DEVICE`（`auto|cuda|cpu`）和 `OLLAMA_NUM_GPU`（`auto|99|0`）设置默认值。
- **JSON 对应（ASR ↔ 实时字幕）**：实时流程统一用 `cue_id` 将 ASR 结果与字幕绑定。`--emit-events` 输出 JSONL 事件（`draft` / `final` 含 `cue` 对象 / `translation_delta` / `translation` / `saved`）；结束时原子写出 `<前缀>.json`，包含 `cues`、`asr`、`subtitles` 三组数组，通过 `cue_id` 一一对应。GUI 的实时字幕与透明悬浮窗均按同一份 JSON 事件更新。也支持用 `--source-type json <asr.json>` 回放已有 ASR/字幕 JSON（GUI 实时页选择“ASR JSON 回放”）。JSON 字段兼容 `cue_id/id/index`、`start/start_ts`、`end/end_ts`、`ja/text`、`zh/chinese/translation`。
- **翻译延迟优化**：实时翻译默认单句流式（`--stream`、`--translate-batch 1`），启动时后台预热模型（`--warmup`），并保持 `num_ctx`、`num_gpu`、采样参数完全固定，避免 Ollama 因 runner 参数变化反复重载模型；模型常驻时间由 `--keep-alive`（或 `OLLAMA_KEEP_ALIVE`，默认 `30m`）控制；相同日文句会直接命中译文缓存。本机 RTX 5060 8GB 实测首字约 30–80ms，单句完成约 60–150ms（此前每次 5–6 秒主要来自 `num_ctx` 动态变化触发模型重载）。
- **ASR 提速**：实时页默认使用 6 秒滑动窗口 + 2 秒重叠（更新间隔约 4 秒），`Beam` 默认 1（greedy，最快；精度优先可设 5），`temperature=0` 避免低置信回退多次解码。命令行对应 `--window-seconds 6 --beam-size 1 --temperature 0`。本机 RTX 5060 实测 `large-v3-turbo` 单窗推理：6 秒音频 beam1 约 0.47–0.88 秒，beam5 约 0.56–1.0 秒；首次出字幕从约 10 秒提前到约 7 秒。原始推理已接近该模型在 GPU 上的下限（约 0.5 秒/窗），若要进一步降低识别延迟，可减少 `--window-seconds`（如 4 秒，但句子上下文更短）或换更小的 Whisper 模型；在 RTX 5060 上 `int8_float16` 会触发 `CUBLAS_STATUS_NOT_SUPPORTED`，请继续使用 `float16`。
- GUI 的实时模式默认选中“系统播放音频 (仅系统声音)”，可在下拉框切换“跟随系统默认输出”或具体扬声器/耳机；`gui.py` 的悬浮字幕按钮可随时开关透明字幕窗。
- GUI 会启用 Windows Per-Monitor DPI 感知，随系统缩放自动调整窗口、字体和控件间距；长工具栏在窄窗口中自动换行，标签页过高时可滚动。实时悬浮字幕也会跟随当前显示器的 DPI 与工作区动态调整，跨屏后重新计算字体、工具栏行数和窗口位置。所有选择框统一使用黑色实心方块作为选中标记。

## 合成带字幕的视频

`scripts\06_mux_video.ps1` 用 FFmpeg 把音频、SRT 字幕和封面图合成为可直接分享的视频。默认输出 MP4，字幕烧进画面；加 `-Soft` 则输出 MKV，字幕作为可开关的字幕轨道。

```powershell
.\scripts\06_mux_video.ps1 -Audio ".\work\radio.wav" -Image ".\cover.jpg"
```

脚本会自动在音频所在目录、`work\subtitles\` 和 `work\` 中查找同名字幕，依次尝试 `.zh-ja.srt`（中日双语）、`.zh-ja-romaji.srt`、`.zh.srt`、`.ja.srt`；`-Image` 省略时查找 `cover.jpg`、`封面.png` 等，都找不到则使用纯色背景。

常用参数：

- `-Out`：输出路径，默认是音频同目录的 `<音频名>.mp4`（`-Soft` 时为 `.mkv`）。
- `-Size 1280x720`：输出分辨率，默认 `1920x1080`。
- `-Fit`：裁剪填满画面；默认等比缩放并补黑边，图片不变形。
- `-SrtShift -0.5`：字幕整体提前 0.5 秒，正数则延后。
- `-FontName`、`-FontSize 22`、`-MarginV 40`：字幕字体、字号与底边距。
- `-Crf 23`、`-Preset medium`、`-Fps 10`：画质、编码速度与帧率；静态封面用较低帧率即可。
- `-PreviewSeconds 30`：只编码前 30 秒，用来快速确认排版。
- `-NoSubtitle`：不合成字幕；`-Soft`：字幕作为独立轨道而非烧进画面。
- `-Force`：覆盖已存在的输出文件。

字幕文件名含中文或空格都可以直接使用；输出目录不存在时会自动创建。

## 测试

安装依赖后，在项目根目录运行：

```powershell
python -m pytest tests
```
