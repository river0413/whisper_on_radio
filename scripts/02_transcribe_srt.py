"""Step 2: transcribe Japanese audio with a local ASR model -> Japanese SRT."""
import argparse
import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcribe_fsm  # noqa: E402
import transcribe_separation  # noqa: E402
from common import (Cue, ROOT, WORK_DIR, WORK_TEMP_DIR, env, fail, format_ts,
                    is_within, load_env, timestamp_seconds, write_srt)  # noqa: E402

MAX_CUE_DURATION = 5.0
DEFAULT_QWEN_ASSIST_THRESHOLD = math.log(0.85)
SHORT_CUE_MAX_GAP = 0.3


def _ends_sentence(text):
    return text.rstrip("」』”’\"')]}）>").endswith(("。", "！", "？", "!", "?"))


def _split_long_cue(cue, max_duration):
    """Split long Whisper segments proportionally when no word timings are available."""
    start = timestamp_seconds(cue.start)
    end = timestamp_seconds(cue.end)
    duration = end - start
    text = cue.text.strip()
    part_count = max(1, math.ceil(duration / max_duration))
    part_count = min(part_count, len(text))
    if part_count <= 1 or duration <= max_duration:
        return [cue]

    parts = []
    previous_cut = 0
    for part in range(1, part_count):
        target_time = min(part * max_duration, duration)
        target = round(len(text) * target_time / duration)
        remaining_parts = part_count - part
        cut = min(max(target, previous_cut + 1), len(text) - remaining_parts)
        parts.append(text[previous_cut:cut])
        previous_cut = cut
    parts.append(text[previous_cut:])

    result = []
    for part, part_text in enumerate(parts):
        part_start = start + min(part * max_duration, duration)
        part_end = start + min((part + 1) * max_duration, duration)
        result.append(Cue(
            cue.index, format_ts(part_start), format_ts(part_end), part_text,
            cue.avg_logprob,
        ))
    return result


def _prepare_transcription_segments(segments, policy=None, trace_path=None):
    """Run each Whisper segment through the decision state machine."""
    policy = policy or transcribe_fsm.Policy()
    cues = []
    short_cue_indices = set()
    trace = []
    for segment in segments:
        decision = transcribe_fsm.classify(segment, policy)
        trace.append(transcribe_fsm.trace_record(len(trace) + 1, decision))
        if not decision.accepted and decision.state != transcribe_fsm.VOCAL_SEPARATION:
            continue
        features = decision.features
        cue = Cue(len(cues) + 1, format_ts(features.start),
                  format_ts(features.end), features.text, features.avg_logprob)
        cues.append(cue)
        if decision.short:
            short_cue_indices.add(cue.index)
    if trace_path:
        transcribe_fsm.write_trace(trace, trace_path)
    return cues, short_cue_indices


def _merge_sentence_cues(cues, max_gap=1.0, max_duration=MAX_CUE_DURATION,
                         short_cue_indices=None):
    """Join sentence fragments, limiting each output cue to five seconds."""
    merged = []
    current_text = ""
    current_start = current_end = None
    current_index = 0
    current_has_short_cue = False
    current_logprobs = []
    if short_cue_indices is None:
        short_cue_indices = set()

    def flush():
        if current_text:
            avg_logprob = min(current_logprobs) if current_logprobs else None
            merged.append(Cue(current_index, current_start, current_end,
                              current_text, avg_logprob))

    split_cues = (
        (part, cue.index in short_cue_indices)
        for cue in cues
        for part in _split_long_cue(cue, max_duration)
    )
    for cue, is_short_cue in split_cues:
        if current_text:
            gap = timestamp_seconds(cue.start) - timestamp_seconds(current_end)
            duration = timestamp_seconds(cue.end) - timestamp_seconds(current_start)
            allowed_gap = max_gap
            if current_has_short_cue or is_short_cue:
                allowed_gap = min(max_gap, SHORT_CUE_MAX_GAP)
            if (gap > allowed_gap or _ends_sentence(current_text)
                    or duration > max_duration):
                flush()
                current_text = ""
                current_has_short_cue = False
                current_logprobs = []
        if not current_text:
            current_index = cue.index
            current_start = cue.start
            current_text = cue.text.strip()
            current_has_short_cue = is_short_cue
        else:
            separator = " " if current_text[-1:].isascii() and cue.text[:1].isascii() else ""
            current_text += separator + cue.text.strip()
            current_has_short_cue = current_has_short_cue or is_short_cue
        if cue.avg_logprob is not None:
            current_logprobs.append(cue.avg_logprob)
        current_end = cue.end
    flush()
    return merged


_QWEN_BACKEND = None


def _load_qwen_backend():
    global _QWEN_BACKEND
    if _QWEN_BACKEND is not None:
        return _QWEN_BACKEND
    module_path = Path(__file__).with_name("021_qwenasr.py")
    spec = importlib.util.spec_from_file_location("qwen_asr_backend", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 Qwen ASR 模块：{module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _QWEN_BACKEND = module
    return module


def _transcribe_qwen(args, audio):
    return _load_qwen_backend().transcribe_full(
        args, audio, _merge_sentence_cues)


def _apply_vocal_separation(model, audio, segments, args):
    """Cut a 5-minute window, separate vocals with BS-RoFormer, and re-transcribe."""
    windows = transcribe_separation.windows_for_segments(
        segments, start=args.separation_start,
        window=args.separation_window)
    if not windows:
        print("未找到低置信片段，跳过 BS-RoFormer 人声分离", file=sys.stderr)
        return segments

    start, duration = windows[0]
    output_dir = (Path(args.separation_output_dir).resolve()
                  if args.separation_output_dir
                  else WORK_TEMP_DIR / "vocal-separation")
    output_dir.mkdir(parents=True, exist_ok=True)

    clip = output_dir / f"{audio.stem}-{start:.3f}-{duration:.3f}.wav"
    transcribe_separation.ffmpeg_cut(audio, start, duration, clip)
    vocals = transcribe_separation.separate_window(
        clip, output_dir / "separated",
        separation_python=args.separation_python)
    print(f"BS-RoFormer 分离结果: {vocals}", file=sys.stderr)

    separated_segments, _ = model.transcribe(
        str(vocals),
        language="ja",
        beam_size=5,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": args.vad_min_silence},
        condition_on_previous_text=False,
    )
    offset_segments = []
    for segment in separated_segments:
        offset_segments.append(SimpleNamespace(
            start=float(segment.start) + start,
            end=float(segment.end) + start,
            text=getattr(segment, "text", "").strip(),
            avg_logprob=getattr(segment, "avg_logprob", None),
            no_speech_prob=getattr(segment, "no_speech_prob", 0.0),
            compression_ratio=getattr(segment, "compression_ratio", 1.0),
            repair={"source": "bs_roformer", "window_start": start,
                    "window_duration": duration,
                    "vocals": str(vocals)},
        ))

    end = start + duration
    outside = [
        segment for segment in segments
        if float(segment.end) <= start or float(segment.start) >= end
    ]
    replaced = sorted(outside + offset_segments,
                      key=lambda segment: float(segment.start))
    if is_within(output_dir, WORK_TEMP_DIR):
        for temp_wav in (clip, vocals):
            try:
                Path(temp_wav).unlink(missing_ok=True)
            except OSError:
                pass
        sep_dir = output_dir / "separated"
        if sep_dir.is_dir():
            for leftover in sep_dir.glob("*.wav"):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
    else:
        manifest = transcribe_separation.build_manifest(
            clip, vocals, start, duration,
            "low_confidence_vocal_separation",
            output_dir / f"{audio.stem}-{start:.3f}-separation.json",
        )
        print(f"人声分离窗口已合并，清单: {manifest}", file=sys.stderr)
    return replaced


def main(argv=None):
    load_env()
    p = argparse.ArgumentParser(description="本地模型转录日语 -> 日文 SRT")
    p.add_argument("audio", help="WAV/音频文件（可用 01_get_audio.py 的输出）")
    p.add_argument("-o", "--output", help="输出 SRT，默认与音频同名 .ja.srt")
    p.add_argument("--backend", choices=("whisper", "qwen3"),
                   default=env("ASR_BACKEND", "whisper"),
                   help="ASR 后端（默认 whisper；也可设 ASR_BACKEND=qwen3）")
    p.add_argument("--model", default=env("WHISPER_MODEL", "large-v3-turbo"),
                   help="模型名或本地模型目录")
    p.add_argument("--qwen-asr-model",
                   default=env("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-0.6B"),
                   help="Qwen3 ASR 模型标签或本地目录")
    p.add_argument("--qwen-aligner-model",
                   default=env("QWEN3_ALIGNER_MODEL", "Qwen/Qwen3-ForcedAligner-0.6B"),
                   help="Qwen3 ForcedAligner 模型标签或本地目录")
    p.add_argument("--qwen-dtype", choices=("auto", "bfloat16", "float16", "float32"),
                   default=env("QWEN3_DTYPE", "auto"),
                   help="Qwen 模型精度（默认自动选择）")
    p.add_argument("--qwen-max-new-tokens", type=int,
                   default=int(env("QWEN3_MAX_NEW_TOKENS", "2048")),
                   help="Qwen 每个音频片段的最大生成 token 数")
    assist_setting = env("QWEN3_LOW_CONF_ASSIST", "1").strip().lower()
    p.add_argument("--qwen-assist", action=argparse.BooleanOptionalAction,
                   default=assist_setting not in ("0", "false", "no", "off"),
                   help="Whisper 低置信度片段默认由 Qwen 重转录；可用 --no-qwen-assist 关闭")
    p.add_argument("--qwen-assist-threshold", type=float,
                   default=float(env("WHISPER_CONFIDENCE_THRESHOLD",
                                     str(DEFAULT_QWEN_ASSIST_THRESHOLD))),
                   help="低于或等于该 Whisper avg_logprob 时调用 Qwen（默认等效 0.85）")
    p.add_argument("--device", default=env("WHISPER_DEVICE", "auto"))
    p.add_argument("--compute-type", default=env("WHISPER_COMPUTE_TYPE", "auto"))
    p.add_argument("--model-dir", default=env("WHISPER_MODEL_DIR", str(ROOT / "models")),
                   help="模型下载/缓存目录（本地）")
    p.add_argument("--initial-prompt", default=env("WHISPER_INITIAL_PROMPT", ""),
                   help="给模型的开场提示，可写入节目名、专有名词以纠正识别")
    p.add_argument("--hotwords", default=env("WHISPER_HOTWORDS", ""),
                   help="热词列表（逗号分隔），仅偏置解码，不占开场提示")
    p.add_argument("--condition-on-previous-text", type=str, default="auto",
                   choices=("auto", "on", "off"),
                   help="是否把前文传给后续解码；off 可减少重复幻觉（默认 auto）")
    p.add_argument("--hallucination-silence-threshold", type=float,
                   default=float(env("WHISPER_HALLUCINATION_SILENCE", "0")),
                   help="静音超过该秒数时跳过疑似幻觉片段，0 为关闭（默认 0）")
    p.add_argument("--vad-min-silence", type=int,
                   default=int(env("WHISPER_VAD_MIN_SILENCE", "500")),
                   help="VAD 切分的最小静音毫秒数（默认 500）")
    p.add_argument("--sentence-gap", type=float, default=1.0,
                   help="合并同一句字幕允许的最大片段间隔秒数（默认 1.0）")
    p.add_argument("--max-duration", type=float,
                   help="仅转录音频开头指定秒数；用于短样本评估")
    music_setting = env("WHISPER_DROP_MUSIC", "0").strip().lower()
    p.add_argument("--drop-music", action=argparse.BooleanOptionalAction,
                   default=music_setting not in ("0", "false", "no", "off"),
                   help="把疑似歌曲/无语音片段判为 DROP_MUSIC 并不输出字幕")
    p.add_argument("--asr-trace",
                   help="将每个片段的判定状态与特征写入 JSONL")
    retry_setting = env("WHISPER_RETRY_ATTEMPTS", "0").strip()
    p.add_argument("--retry-low-confidence", type=int, default=int(retry_setting),
                   metavar="N",
                   help="对低置信片段做 N 次额外解码尝试并择优替换（默认 0 关闭）")
    p.add_argument("--retry-threshold", type=float,
                   default=float(env("WHISPER_RETRY_THRESHOLD",
                                     str(DEFAULT_QWEN_ASSIST_THRESHOLD))),
                   help="avg_logprob 低于或等于该值时触发重试（默认等效 0.85）")
    p.add_argument("--retry-min-gain", type=float,
                   default=float(env("WHISPER_RETRY_MIN_GAIN", "0.02")),
                   help="候选片段的 avg_logprob 至少要比原片段高多少才替换")
    p.add_argument("--retry-padding", type=float,
                   default=float(env("WHISPER_RETRY_PADDING", "0.35")),
                   help="重试时向片段两端扩展的秒数，避免切断首尾音")
    p.add_argument("--separate-low-confidence", action="store_true",
                   help="对低置信片段所在窗口运行 FFmpeg + BS-RoFormer 人声分离重转录")
    p.add_argument("--separation-start", type=float,
                   help="人声分离窗口起点秒数；默认取首个低置信片段起点")
    p.add_argument("--separation-window", type=float,
                   default=float(env("WHISPER_VOCAL_WINDOW", "300")),
                   help="人声分离窗口长度秒数（默认 300）")
    p.add_argument("--separation-output-dir",
                   default=env("WHISPER_VOCAL_OUTPUT", ""),
                   help="BS-RoFormer 分离结果目录（默认 work/temp/vocal-separation）")
    p.add_argument("--separation-python",
                   default=env("VOCAL_SEPARATION_PYTHON",
                              r"D:\audio\.venv\Scripts\python.exe"),
                   help="运行 BS-RoFormer 的 Python 环境解释器")
    args = p.parse_args(argv)
    if args.backend not in ("whisper", "qwen3"):
        fail(f"不支持的 ASR 后端: {args.backend}")
    if args.sentence_gap < 0:
        fail("--sentence-gap 不能小于 0")
    if args.max_duration is not None and (
            not math.isfinite(args.max_duration) or args.max_duration <= 0):
        fail("--max-duration 必须是有限且大于 0 的秒数")
    if args.qwen_max_new_tokens <= 0:
        fail("--qwen-max-new-tokens 必须大于 0")
    if not math.isfinite(args.qwen_assist_threshold):
        fail("--qwen-assist-threshold 必须是有限数字")
    if args.retry_low_confidence < 0:
        fail("--retry-low-confidence 不能小于 0")
    if not math.isfinite(args.retry_threshold):
        fail("--retry-threshold 必须是有限数字")
    if not math.isfinite(args.retry_min_gain) or args.retry_min_gain < 0:
        fail("--retry-min-gain 必须是有限且不小于 0 的数字")
    if not math.isfinite(args.retry_padding) or args.retry_padding < 0:
        fail("--retry-padding 必须是有限且不小于 0 的数字")
    if not math.isfinite(args.separation_window) or args.separation_window <= 0:
        fail("--separation-window 必须是有限且大于 0 的秒数")
    if args.separation_start is not None and (
            not math.isfinite(args.separation_start)
            or args.separation_start < 0):
        fail("--separation-start 必须是有限且不小于 0 的秒数")

    audio = Path(args.audio)
    if not audio.is_file():
        fail(f"找不到音频: {audio}")
    def _resolve_ja_out() -> Path:
        if args.output:
            return Path(args.output)
        if is_within(audio, WORK_DIR):
            return WORK_TEMP_DIR / f"{audio.stem}.ja.srt"
        return audio.with_suffix(".ja.srt")

    if args.backend == "qwen3":
        cues = _transcribe_qwen(args, audio)
        if not cues:
            fail("Qwen forced aligner 未生成可输出的字幕")
        out = _resolve_ja_out()
        out.parent.mkdir(parents=True, exist_ok=True)
        write_srt(cues, out)
        print(out)
        return
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fail("未安装 faster-whisper，请运行 pip install -r requirements.txt")

    def run(device, compute_type):
        print(f"加载模型 {args.model} ({device}/{compute_type}) ...", file=sys.stderr)
        model = WhisperModel(args.model, device=device, compute_type=compute_type,
                             download_root=args.model_dir)
        options = dict(
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": args.vad_min_silence},
            log_progress=args.max_duration is None,
            beam_size=5,
        )
        if args.initial_prompt:
            options["initial_prompt"] = args.initial_prompt
        if args.hotwords:
            options["hotwords"] = args.hotwords
        # 广播常穿插音乐/音效，前文条件易把噪声带成重复幻觉；off 更稳，auto 保持默认
        if args.condition_on_previous_text == "off":
            options["condition_on_previous_text"] = False
        if args.hallucination_silence_threshold > 0:
            options["hallucination_silence_threshold"] = args.hallucination_silence_threshold
        if args.max_duration is not None:
            options["clip_timestamps"] = [0, args.max_duration]
        segments, info = model.transcribe(str(audio), language="ja", **options)
        transcription_segments = []
        progress_duration = min(info.duration, args.max_duration) \
            if args.max_duration is not None else info.duration
        with tqdm(total=progress_duration, desc="Whisper 转录", unit="s",
                  file=sys.stderr) as progress:
            for s in segments:
                transcription_segments.append(s)
                progress_end = min(s.end, progress_duration)
                if progress_end > progress.n:
                    progress.update(progress_end - progress.n)
                progress.set_postfix_str(f"{len(transcription_segments)} 个片段")
            if progress_duration and progress.n < progress_duration:
                progress.update(progress_duration - progress.n)
        if args.retry_low_confidence > 0:
            repair_policy = transcribe_repair.RepairPolicy(
                threshold=args.retry_threshold,
                min_gain=args.retry_min_gain,
                padding=args.retry_padding,
            )
            transcription_segments, repair_report = \
                transcribe_repair.repair_segments(
                    model, audio, transcription_segments, repair_policy,
                    attempts=args.retry_low_confidence)
            transcribe_repair.print_report(repair_report)
        if args.separate_low_confidence:
            transcription_segments = _apply_vocal_separation(
                model, audio, transcription_segments, args)
        if args.qwen_assist:
            transcription_segments = _load_qwen_backend().assist_low_confidence(
                args, audio, transcription_segments, args.qwen_assist_threshold)
        policy = transcribe_fsm.Policy(
            enable_music=args.drop_music,
            enable_vocal_separation=args.separate_low_confidence,
        )
        cues, short_cue_indices = _prepare_transcription_segments(
            transcription_segments, policy, args.asr_trace)
        return _merge_sentence_cues(
            cues, max_gap=args.sentence_gap,
            short_cue_indices=short_cue_indices)

    try:
        gpu_type = "float16" if args.compute_type == "auto" else args.compute_type
        cues = run(args.device, gpu_type if args.device != "cpu" else args.compute_type)
    except RuntimeError as e:
        if args.device == "cpu":
            raise
        print(f"GPU 推理失败({e})，回退到 CPU", file=sys.stderr)
        cues = run("cpu", "int8" if args.compute_type == "auto" else args.compute_type)
    if not cues:
        fail("清洗后没有可输出的字幕")
    out = _resolve_ja_out()
    out.parent.mkdir(parents=True, exist_ok=True)
    write_srt(cues, out)
    print(out)


if __name__ == "__main__":
    main()
