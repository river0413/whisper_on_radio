"""FFmpeg slice extraction and BS-RoFormer vocal-separation repair."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def resolve_separation_python(explicit=None):
    candidates = [
        explicit,
        os.environ.get("VOCAL_SEPARATION_PYTHON"),
        r"D:\audio\.venv\Scripts\python.exe",
        r"G:\Python\venv-bs-roformer\Scripts\python.exe",
    ]
    for candidate in candidates:
        if candidate:
            path = Path(candidate)
            if path.is_file():
                return path
    return None


def ffmpeg_cut(audio: Path, start: float, duration: float, output: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，请先安装并加入 PATH")
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-v", "error", "-y",
        "-ss", f"{start:.3f}", "-i", str(audio),
        "-t", f"{duration:.3f}",
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return output


def separate_window(
    audio_slice: Path,
    output_dir: Path,
    separation_python=None,
    mode: str = "single",
    overlap: int = 8,
) -> Path:
    python = resolve_separation_python(separation_python)
    if python is None:
        raise RuntimeError(
            "未找到 BS-RoFormer 环境；请设置 VOCAL_SEPARATION_PYTHON "
        )
    script = Path(__file__).with_name("separate_vocals.py")
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(python), str(script), str(audio_slice),
        "--mode", mode, "--overlap", str(overlap),
        "--output-dir", str(output_dir),
    ]
    result = subprocess.run(command, check=False, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(detail or f"BS-RoFormer 分离失败，退出码 {result.returncode}")

    vocals = [
        path for path in output_dir.glob("*")
        if path.is_file() and "vocals" in path.name.lower()
    ]
    if not vocals:
        raise FileNotFoundError(f"BS-RoFormer 未生成 vocals 文件：{output_dir}")
    return max(vocals, key=lambda path: path.stat().st_mtime)


def windows_for_segments(segments, start=None, window=300.0):
    if start is not None:
        return [(float(start), float(window))]
    starts = []
    for segment in segments:
        score = getattr(segment, "avg_logprob", None)
        if score is None:
            continue
        try:
            if float(score) <= -0.16251892949777494:
                starts.append(float(getattr(segment, "start")))
        except (TypeError, ValueError):
            pass
    if not starts:
        return []
    return [(min(starts), float(window))]


def build_manifest(clip: Path, vocals: Path, start: float, duration: float,
                   reason: str, path: Path) -> Path:
    record = {
        "state": "VOCAL_SEPARATION",
        "reason": reason,
        "source_start": start,
        "duration": duration,
        "clip": str(clip),
        "vocals": str(vocals),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path
