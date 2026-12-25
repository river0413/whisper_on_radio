"""Transcribe Chinese audio with faster-whisper -> Chinese SRT.

Reuses the cleaning / merging helpers of 02_transcribe_srt.py but passes
language="zh" (the original script is hard-wired to Japanese).
"""
import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import transcribe_fsm  # noqa: E402
from common import ROOT, env, fail, load_env, write_srt  # noqa: E402
from importlib import import_module  # noqa: E402

_t = import_module("02_transcribe_srt")


def main(argv=None):
    load_env()
    p = argparse.ArgumentParser(description="本地模型转录中文 -> 中文 SRT")
    p.add_argument("audio")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--model", default=env("WHISPER_MODEL", "large-v3-turbo"))
    p.add_argument("--model-dir", default=env("WHISPER_MODEL_DIR", str(ROOT / "models")))
    p.add_argument("--device", default=env("WHISPER_DEVICE", "auto"))
    p.add_argument("--compute-type", default=env("WHISPER_COMPUTE_TYPE", "auto"))
    p.add_argument("--initial-prompt", default="")
    p.add_argument("--hotwords", default="")
    p.add_argument("--condition-on-previous-text", choices=("on", "off"), default="off")
    p.add_argument("--vad-min-silence", type=int, default=500)
    p.add_argument("--sentence-gap", type=float, default=1.0)
    p.add_argument("--drop-music", action="store_true")
    p.add_argument("--hallucination-silence-threshold", type=float, default=0.0)
    args = p.parse_args(argv)

    audio = Path(args.audio)
    if not audio.is_file():
        fail(f"找不到音频: {audio}")
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        device = "cuda" if WhisperModel is not None else "cpu"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() == 0:
                device = "cpu"
        except Exception:
            device = "cpu"
    compute_type = args.compute_type
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    print(f"加载模型 {args.model} ({device}/{compute_type}) ...", file=sys.stderr)
    model = WhisperModel(args.model, device=device, compute_type=compute_type,
                         download_root=args.model_dir)
    options = dict(
        language="zh",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": args.vad_min_silence},
        beam_size=5,
        condition_on_previous_text=args.condition_on_previous_text == "on",
    )
    if args.initial_prompt:
        options["initial_prompt"] = args.initial_prompt
    if args.hotwords:
        options["hotwords"] = args.hotwords
    if args.hallucination_silence_threshold > 0:
        options["hallucination_silence_threshold"] = args.hallucination_silence_threshold
    segments, info = model.transcribe(str(audio), **options)
    collected = []
    with tqdm(total=info.duration, desc="Whisper 转录", unit="s", file=sys.stderr) as progress:
        for s in segments:
            collected.append(s)
            if s.end > progress.n:
                progress.update(s.end - progress.n)
    policy = transcribe_fsm.Policy(enable_music=args.drop_music)
    cues, short_idx = _t._prepare_transcription_segments(collected, policy)
    merged = _t._merge_sentence_cues(cues, max_gap=args.sentence_gap,
                                     short_cue_indices=short_idx)
    if not merged:
        fail("清洗后没有可输出的字幕")
    write_srt(merged, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
