"""Real-time Japanese radio ASR + fast Chinese translation pipeline.

流水线：
  FFmpeg / WASAPI Loopback / JSON 采集
    -> 有界 PCM 队列
    -> 滑动窗 Whisper ASR + transcribe_fsm 过滤
    -> 临时结果(draft) / 稳定定稿(final, 带稳定 cue_id 的 JSON)
    -> 有界翻译队列 + HY_MT_MODEL_FAST (Ollama 流式、固定 llama runner 参数)
    -> JSONL 事件流 (--emit-events) + 原子重写双语 SRT 与 ASR/字幕 JSON
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import requests

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import transcribe_fsm  # noqa: E402
from common import (Cue, ROOT, complete_numbers, env, fail,
                    format_ts, load_env, merge_bilingual, write_srt)  # noqa: E402

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2
BYTES_PER_SEC = SAMPLE_RATE * BYTES_PER_SAMPLE
CHUNK_SECONDS = 0.5
CHUNK_BYTES = int(BYTES_PER_SEC * CHUNK_SECONDS)


def _load_translate_module():
    spec = importlib.util.spec_from_file_location(
        "translate_srt_mod", SCRIPTS_DIR / "03_translate_srt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_fast_model(cli_model: str | None = None) -> str:
    if cli_model and cli_model.strip():
        return cli_model.strip()
    fast = (env("HY_MT_MODEL_FAST", "") or "").strip()
    if fast:
        return fast
    return (env("HY_MT_MODEL", "hy-mt1.5:7b") or "hy-mt1.5:7b").strip()


@dataclass
class LiveCue:
    cue_id: int
    start: float
    end: float
    ja: str
    zh: str = ""
    avg_logprob: float | None = None

    def to_asr_dict(self) -> dict:
        return {
            "cue_id": self.cue_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.ja,
            "avg_logprob": self.avg_logprob,
            "source": "asr",
        }

    def to_subtitle_dict(self) -> dict:
        return {
            "cue_id": self.cue_id,
            "start_ts": format_ts(self.start),
            "end_ts": format_ts(self.end),
            "ja": self.ja,
            "zh": self.zh,
            "bilingual": f"{self.ja}\n{self.zh}" if self.zh else self.ja,
            "status": "translated" if self.zh else "pending",
        }

    def to_dict(self) -> dict:
        return {
            "cue_id": self.cue_id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "start_ts": format_ts(self.start),
            "end_ts": format_ts(self.end),
            "ja": self.ja,
            "zh": self.zh,
            "status": "translated" if self.zh else "pending",
            "avg_logprob": self.avg_logprob,
            "source": "asr",
        }


class SubtitleStore:
    """Thread-safe store of finalized cues with atomic SRT/JSON rewriting."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cues: list[LiveCue] = []
        self._by_id: dict[int, LiveCue] = {}
        self._next_id = 1

    def add_final(self, start: float, end: float, ja: str,
                  avg_logprob: float | None = None,
                  cue_id: int | None = None) -> LiveCue:
        with self._lock:
            if cue_id is None:
                resolved_id = self._next_id
                self._next_id += 1
            else:
                resolved_id = int(cue_id)
                if resolved_id in self._by_id:
                    raise ValueError(f"重复的 cue_id: {resolved_id}")
                self._next_id = max(self._next_id, resolved_id + 1)
            cue = LiveCue(
                cue_id=resolved_id,
                start=max(0.0, start),
                end=max(start + 0.05, end),
                ja=ja.strip(),
                avg_logprob=avg_logprob,
            )
            self._cues.append(cue)
            self._by_id[cue.cue_id] = cue
            return LiveCue(**cue.__dict__)

    def set_translation(self, cue_id: int, zh: str) -> LiveCue | None:
        with self._lock:
            cue = self._by_id.get(cue_id)
            if cue is None:
                return None
            cue.zh = zh.strip()
            return LiveCue(**cue.__dict__)

    def snapshot(self) -> list[LiveCue]:
        with self._lock:
            return [LiveCue(**c.__dict__) for c in self._cues]

    def flush_srt(self, output_prefix: Path,
                  final_pass: bool = False) -> dict[str, Path]:
        cues = self.snapshot()
        if not cues:
            return {}
        output_prefix.parent.mkdir(parents=True, exist_ok=True)
        ja_path = output_prefix.with_name(output_prefix.name + ".ja.srt")
        zh_path = output_prefix.with_name(output_prefix.name + ".zh.srt")
        bi_path = output_prefix.with_name(output_prefix.name + ".zh-ja.srt")
        json_path = output_prefix.with_name(output_prefix.name + ".json")

        ja_cues = [
            Cue(i, format_ts(c.start), format_ts(c.end), c.ja, c.avg_logprob)
            for i, c in enumerate(cues, 1)
        ]
        zh_texts = [
            c.zh if c.zh else ("" if final_pass else "[翻译中...]")
            for c in cues
        ]
        zh_cues = [
            Cue(i, format_ts(c.start), format_ts(c.end), t, c.avg_logprob)
            for i, (c, t) in enumerate(zip(cues, zh_texts), 1)
        ]
        bi_cues = merge_bilingual(ja_cues, zh_texts)
        payload = {
            "version": 1,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "cues": [c.to_dict() for c in cues],
            "asr": [c.to_asr_dict() for c in cues],
            "subtitles": [c.to_subtitle_dict() for c in cues],
        }

        _atomic_write_srt(ja_cues, ja_path, include_confidence=True)
        _atomic_write_srt(zh_cues, zh_path, include_confidence=False)
        _atomic_write_srt(bi_cues, bi_path, include_confidence=False)
        _atomic_write_json(payload, json_path)
        return {
            "ja": ja_path,
            "zh": zh_path,
            "bilingual": bi_path,
            "json": json_path,
        }


def _atomic_write_json(payload: dict, path: Path) -> None:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            tmp_path = temp_path
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _atomic_write_srt(cues: list[Cue], path: Path,
                      include_confidence: bool = True) -> None:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=path.name + ".", suffix=".tmp", delete=False) as handle:
            tmp_path = Path(handle.name)
        write_srt(cues, tmp_path, include_confidence=include_confidence)
        os.replace(tmp_path, path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _normalize_ja(text: str) -> str:
    return re.sub(r"[\s。、．，,.!！?？「」『』（）()]+", "", text.strip())


def _parse_time(value, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", ".")
    if not text:
        return default
    try:
        if ":" in text:
            parts = text.split(":")
            h = float(parts[-3]) if len(parts) >= 3 else 0.0
            m = float(parts[-2]) if len(parts) >= 2 else 0.0
            s = float(parts[-1])
            return h * 3600 + m * 60 + s
        return float(text)
    except (TypeError, ValueError):
        return default


def _first_value(item: dict, keys: tuple[str, ...], default=None):
    for key in keys:
        if key in item and item[key] not in (None, ""):
            return item[key]
    return default


def load_cues_json(path) -> list[dict]:
    """Load ASR/subtitle JSON into a normalized cue list linked by ``cue_id``.

    Accepts a JSON array or an object containing ``cues`` / ``asr`` / ``subtitles``
    / ``segments``. Common field aliases (id/cue_id, start/end, text/ja, zh) are
    mapped into a consistent structure so GUI subtitles and ASR results align.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = (
            data.get("cues")
            or data.get("subtitles")
            or data.get("asr")
            or data.get("segments")
            or []
        )
    else:
        raise ValueError("JSON 字幕必须是数组，或包含 cues/asr/subtitles/segments 的对象")
    if not isinstance(raw_items, list):
        raise ValueError("JSON 字幕列表格式无效")

    cues: list[dict] = []
    seen: set[int] = set()
    next_id = 1
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = _first_value(item, ("cue_id", "id", "index"))
        if raw_id is None:
            resolved_id = next_id
            while resolved_id in seen:
                resolved_id += 1
        else:
            try:
                resolved_id = int(raw_id)
            except (TypeError, ValueError):
                resolved_id = next_id
            while resolved_id in seen:
                resolved_id += 1
        next_id = max(next_id, resolved_id + 1)

        start = _parse_time(_first_value(item, ("start", "start_ts", "start_time", "begin"), 0.0))
        end_raw = _first_value(item, ("end", "end_ts", "end_time"), None)
        end = _parse_time(end_raw, start + 1.0) if end_raw is not None else start + 1.0
        ja = _first_value(item, ("ja", "text", "japanese", "source_text", "source"), "")
        zh = _first_value(item, ("zh", "chinese", "translation", "target", "target_text"), "")
        if not isinstance(ja, str) or not ja.strip():
            continue
        avg_logprob = item.get("avg_logprob")
        try:
            avg_logprob = float(avg_logprob) if avg_logprob is not None else None
        except (TypeError, ValueError):
            avg_logprob = None
        if end <= start:
            end = start + 1.0
        cues.append({
            "cue_id": resolved_id,
            "start": start,
            "end": end,
            "ja": ja.strip(),
            "zh": zh.strip() if isinstance(zh, str) else "",
            "avg_logprob": avg_logprob,
        })
        seen.add(resolved_id)
    return cues


def _is_duplicate_text(candidate: str, recent_texts: list[str]) -> bool:
    norm_cand = _normalize_ja(candidate)
    if not norm_cand:
        return True
    for prev in recent_texts[-3:]:
        norm_prev = _normalize_ja(prev)
        if not norm_prev:
            continue
        if norm_cand == norm_prev:
            return True
        if len(norm_cand) >= 4 and (norm_cand in norm_prev or norm_prev in norm_cand):
            return True
        if SequenceMatcher(None, norm_cand, norm_prev).ratio() >= 0.82:
            return True
    return False


class SlidingWindowStabilizer:
    """Convert overlapping ASR windows into draft previews and deduplicated final cues."""

    def __init__(self, commit_margin: float = 1.8,
                 policy: transcribe_fsm.Policy | None = None) -> None:
        self.commit_margin = max(0.0, commit_margin)
        self.policy = policy or transcribe_fsm.Policy()
        self.last_committed_end = 0.0
        self.recent_texts: list[str] = []

    def process_window(self, win_start: float, win_end: float, segments,
                       is_final_flush: bool = False):
        final_items: list[SimpleNamespace] = []
        draft_items: list[SimpleNamespace] = []
        stable_cutoff = win_end if is_final_flush else max(win_start, win_end - self.commit_margin)

        for seg in segments:
            decision = transcribe_fsm.classify(seg, self.policy)
            if not decision.accepted:
                continue
            f = decision.features
            abs_start = win_start + f.start
            abs_end = win_start + f.end
            if abs_end <= self.last_committed_end + 0.15:
                continue
            if abs_start < self.last_committed_end - 0.35 and _is_duplicate_text(
                    f.text, self.recent_texts):
                continue

            item = SimpleNamespace(
                start=abs_start,
                end=abs_end,
                text=f.text,
                avg_logprob=f.avg_logprob,
            )
            if abs_end <= stable_cutoff:
                if _is_duplicate_text(f.text, self.recent_texts) and abs_start < self.last_committed_end + 0.8:
                    continue
                final_items.append(item)
                self.last_committed_end = max(self.last_committed_end, abs_end)
                self.recent_texts.append(f.text)
                if len(self.recent_texts) > 8:
                    self.recent_texts.pop(0)
            else:
                draft_items.append(item)

        return final_items, draft_items


def build_ffmpeg_cmd(source: str, source_type: str) -> list[str]:
    base = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if source_type == "stream":
        base += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    elif source_type == "device":
        base += ["-f", "dshow"]
        source = f"audio={source}" if not source.startswith("audio=") else source
    base += ["-i", source, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"]
    return base


def list_dshow_audio_devices() -> list[str]:
    if not shutil.which("ffmpeg"):
        return []
    proc = subprocess.run(
        ["ffmpeg", "-list_devices", "true", "-f", "dshow", "-i", "dummy"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    devices: list[str] = []
    for line in proc.stderr.splitlines():
        m = re.search(r'"([^"]+)"\s+\(audio\)', line)
        if m:
            devices.append(m.group(1))
    return devices


def parse_ollama_num_gpu(value: object) -> int | None:
    """Parse Ollama num_gpu setting: auto/None/''=auto, all/gpu=99, 0=CPU, N=layers."""
    if value is None:
        return None
    if isinstance(value, int):
        return None if value < 0 else value
    text = str(value).strip().lower()
    if text in ("", "auto", "-1", "none", "default"):
        return None
    if text in ("all", "gpu", "full"):
        return 99
    if text in ("cpu", "off", "disable"):
        return 0
    try:
        number = int(text)
    except ValueError:
        return None
    return None if number < 0 else number


def pcm_bytes_to_float32(raw_bytes: bytes) -> np.ndarray:
    if not raw_bytes:
        return np.zeros(0, dtype=np.float32)
    usable = len(raw_bytes) - (len(raw_bytes) % BYTES_PER_SAMPLE)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(raw_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    if samples is None or len(samples) == 0:
        return b""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.clip(arr, -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16).tobytes()


def _import_soundcard():
    try:
        import soundcard as sc  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "系统播放音频回环采集需要 soundcard 库，请运行 pip install soundcard"
        ) from exc
    return sc


def _loopback_microphones() -> list:
    sc = _import_soundcard()
    try:
        all_mics = sc.all_microphones(include_loopback=True)
    except Exception as exc:
        raise RuntimeError(f"枚举系统音频回环设备失败: {exc}") from exc
    return [m for m in all_mics if getattr(m, "isloopback", False)]


def list_loopback_devices() -> list[str]:
    devices: list[str] = []
    seen: set[str] = set()
    for mic in _loopback_microphones():
        name = str(mic.name)
        if name not in seen:
            seen.add(name)
            devices.append(name)
    return devices


def resolve_loopback_microphone(source: str = ""):
    loopbacks = _loopback_microphones()
    if not loopbacks:
        raise RuntimeError("未找到系统音频回环设备；请确认 Windows 有可用的播放设备")

    wanted = (source or "").strip()
    is_default = (
        not wanted
        or wanted.lower() in ("default", "auto")
        or wanted.lower().startswith("default ")
        or "默认系统输出" in wanted
    )
    if is_default:
        try:
            speaker = _import_soundcard().default_speaker()
        except Exception as exc:
            raise RuntimeError(f"获取系统默认播放设备失败: {exc}") from exc
        if speaker is not None:
            speaker_id = getattr(speaker, "id", None)
            speaker_name = getattr(speaker, "name", "")
            if speaker_id:
                for mic in loopbacks:
                    if getattr(mic, "id", None) == speaker_id:
                        return mic
            if speaker_name:
                for mic in loopbacks:
                    if str(mic.name) == str(speaker_name):
                        return mic
        return loopbacks[0]

    for mic in loopbacks:
        if str(getattr(mic, "id", "")) == wanted or str(mic.name) == wanted:
            return mic
    lowered = wanted.lower()
    for mic in loopbacks:
        if lowered in str(mic.name).lower():
            return mic
    available = ", ".join(str(m.name) for m in loopbacks)
    raise RuntimeError(f"未找到系统播放回环设备: {wanted}；可用设备: {available}")


_LIVE_STREAM_SYSTEM_PROMPT = (
    "你是专业日语到简体中文字幕翻译员。只输出简体中文译文，不要解释、复述原文或添加编号；"
    "保留原意、语气和术语，译文自然、简洁，适合实时字幕阅读。"
)


class LiveTranslator:
    """Bounded-queue worker translating finalized Japanese cues via HY_MT_MODEL_FAST.

    Low-latency defaults:
    - single-sentence streaming requests (``stream=True``, ``max_batch=1``)
    - a fixed system prompt and fixed Ollama options (``num_ctx``/``num_gpu``) so
      Ollama keeps the loaded runner and prompt cache instead of reloading the model
    - background warmup overlap while Whisper loads
    - exact-text translation cache for repeated lines
    """

    def __init__(self, host: str, model: str, store: SubtitleStore,
                 emit_fn, terms: dict[str, str] | None = None,
                 reference_text: str = "", max_queue: int = 32,
                 max_batch: int = 1, num_ctx: int = 1200,
                 ollama_num_gpu: int | None = None,
                 stream: bool = True, keep_alive: str = "30m",
                 warmup: bool = True, max_predict: int = 128) -> None:
        self.host = host.rstrip("/")
        self.model = model
        self.store = store
        self.emit = emit_fn
        self.terms = terms or {}
        self.reference_text = reference_text.strip()
        self.queue: queue.Queue[LiveCue | None] = queue.Queue(maxsize=max_queue)
        self.max_batch = max(1, max_batch)
        self.num_ctx = num_ctx
        self.ollama_num_gpu = ollama_num_gpu
        self.stream = stream
        self.keep_alive = keep_alive
        self.warmup = warmup
        self.max_predict = max(16, max_predict)
        self._placement_reported = False
        self._history: list[tuple[str, str]] = []
        self._cache: dict[str, str] = {}
        self._stop_event = threading.Event()
        self._ollama_lock = threading.Lock()
        self._mod = _load_translate_module()
        self._single_prompt = self._build_system_prompt(numbered=False)
        self._batch_prompt = self._build_system_prompt(numbered=True)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _build_system_prompt(self, numbered: bool) -> str:
        prompt = (self._mod._TRANSLATION_SYSTEM_PROMPT if numbered
                  else _LIVE_STREAM_SYSTEM_PROMPT)
        if self.terms:
            prompt += (
                "\n固定术语译法（优先遵循）：\n"
                + json.dumps(self.terms, ensure_ascii=False, separators=(",", ":"))
            )
        if self.reference_text:
            reference = self.reference_text[:600]
            prompt += (
                "\n节目、人物及背景参考资料仅用于理解原文与统一专名译法，"
                "不得将参考资料内容当作待翻译字幕：\n" + reference
            )
        return prompt

    def _request_options(self) -> dict:
        options = {
            "num_ctx": self.num_ctx,
            "top_k": 20,
            "top_p": 0.6,
            "temperature": 0.1,
            "repeat_penalty": 1.05,
            "num_predict": self.max_predict,
        }
        if self.ollama_num_gpu is not None:
            options["num_gpu"] = self.ollama_num_gpu
        return options

    def start(self) -> None:
        self._mod.ensure_ollama(self.host)
        self._thread.start()
        if self.warmup:
            threading.Thread(target=self._warmup, daemon=True).start()

    def _warmup(self) -> None:
        self.emit({"type": "status", "stage": "warmup",
                   "message": f"预热翻译模型 {self.model} ..."})
        try:
            payload = {
                "model": self.model,
                "stream": False,
                "think": False,
                "keep_alive": self.keep_alive,
                "messages": [{"role": "user", "content": "你好"}],
                "options": self._request_options(),
            }
            with self._ollama_lock:
                self._mod._post_ollama(f"{self.host}/api/chat", payload)
            self.emit({"type": "status", "stage": "ready",
                       "message": f"翻译模型 {self.model} 预热完成（常驻 {self.keep_alive}）"})
        except Exception as exc:
            self.emit({"type": "status", "stage": "warning",
                       "message": f"翻译模型预热失败（首句可能较慢）: {exc}"})

    def enqueue(self, cue: LiveCue) -> bool:
        try:
            self.queue.put(cue, timeout=0.5)
            return True
        except queue.Full:
            self.emit({
                "type": "status",
                "stage": "warning",
                "message": f"翻译队列已满 ({self.queue.maxsize})，跳过过旧字幕 #{cue.cue_id} 防止积压",
            })
            return False

    def stop_and_drain(self, timeout: float = 30.0) -> None:
        self._stop_event.set()
        try:
            self.queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=timeout)

    def _stream_ollama_chat(self, payload: dict, on_delta=None):
        url = f"{self.host}/api/chat"
        last_error = None
        for attempt in range(3):
            try:
                t0 = time.monotonic()
                with requests.post(url, json=payload, stream=True,
                                   timeout=(10, 180)) as resp:
                    if resp.status_code >= 400:
                        detail = (resp.text[:1000] or "").strip()
                        raise RuntimeError(
                            f"Ollama 返回 HTTP {resp.status_code}: {detail}")
                    parts: list[str] = []
                    first_ms = None
                    for raw_line in resp.iter_lines():
                        if not raw_line:
                            continue
                        try:
                            chunk = json.loads(raw_line)
                        except (TypeError, ValueError):
                            continue
                        if chunk.get("error"):
                            raise RuntimeError(str(chunk["error"]))
                        delta = (chunk.get("message") or {}).get("content") or ""
                        if delta:
                            if first_ms is None:
                                first_ms = int((time.monotonic() - t0) * 1000)
                            parts.append(delta)
                            if on_delta is not None:
                                on_delta("".join(parts))
                    return "".join(parts), first_ms
            except RuntimeError:
                raise
            except requests.RequestException as exc:
                last_error = exc
                if attempt == 2:
                    break
                time.sleep(2 ** (attempt + 1))
        raise RuntimeError(f"Ollama 流式请求失败: {last_error}")

    def _translate_stream_single(self, cue: LiveCue):
        cached = self._cache.get(cue.ja)
        if cached is not None:
            return cached, 0, True
        messages = [{"role": "system", "content": self._single_prompt}]
        for ja, zh in self._history[-2:]:
            messages.append({"role": "user", "content": ja})
            messages.append({"role": "assistant", "content": zh})
        messages.append({
            "role": "user",
            "content": f"将以下日文字幕翻译为简体中文，只输出中文译文：\n{cue.ja}",
        })
        payload = {
            "model": self.model,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive,
            "messages": messages,
            "options": self._request_options(),
        }

        def on_delta(accumulated: str) -> None:
            self.emit({
                "type": "translation_delta",
                "cue_id": cue.cue_id,
                "ja": cue.ja,
                "zh": accumulated.strip(),
            })

        with self._ollama_lock:
            zh, first_ms = self._stream_ollama_chat(payload, on_delta)
        zh = zh.strip()
        if not zh:
            raise RuntimeError("翻译模型返回空译文")
        return zh, first_ms if first_ms is not None else 0, False

    def _translate_batch(self, batch: list[LiveCue]) -> list[str]:
        system_prompt = self._batch_prompt
        numbers = [c.cue_id for c in batch]

        def request(requested_nums: list[int]) -> str:
            source_lines = "\n".join(
                f"{c.cue_id}\t{c.ja.replace(chr(10), ' ')}"
                for c in batch if c.cue_id in requested_nums
            )
            user_prompt = (
                "将以下内容翻译为简体中文：\n"
                f"只处理编号 {', '.join(map(str, requested_nums))}，并严格按编号逐行返回。"
                "\n待翻译字幕：\n" + source_lines
            )
            resp = self._mod._post_ollama(f"{self.host}/api/chat", {
                "model": self.model,
                "stream": False,
                "think": False,
                "keep_alive": self.keep_alive,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "options": self._request_options(),
            })
            return resp.json()["message"]["content"]

        return complete_numbers(numbers, request, "实时翻译")

    def _report_placement(self) -> None:
        if self._placement_reported:
            return
        try:
            resp = requests.get(f"{self.host}/api/ps", timeout=2)
            resp.raise_for_status()
            models = resp.json().get("models", [])
        except Exception:
            return
        matched = None
        for item in models:
            name = str(item.get("name") or item.get("model") or "")
            if name == self.model or name.startswith(self.model.rstrip(":") + ":"):
                matched = item
                break
        if matched is None and len(models) == 1:
            matched = models[0]
        if matched is None:
            self.emit({
                "type": "gpu",
                "component": "llm",
                "device": "unknown",
                "message": f"翻译模型 {self.model} 未出现在 Ollama /api/ps 中",
            })
            return
        total = int(matched.get("size") or 0)
        vram = int(matched.get("size_vram") or 0)
        ratio = (vram / total) if total > 0 else 0.0
        if ratio >= 0.98:
            device = "gpu"
            desc = f"GPU 全量常驻（VRAM {vram / 1024 / 1024:.0f} MB）"
        elif vram > 0:
            device = "partial"
            desc = f"GPU {ratio * 100:.0f}%（VRAM {vram / 1024 / 1024:.0f}/{total / 1024 / 1024:.0f} MB）"
        else:
            device = "cpu"
            desc = f"CPU 运行（VRAM 0/{total / 1024 / 1024:.0f} MB）"
        self._placement_reported = True
        self.emit({
            "type": "gpu",
            "component": "llm",
            "device": device,
            "size": total,
            "size_vram": vram,
            "message": f"翻译模型 {self.model} 实际运行位置: {desc}",
        })

    def _remember(self, cue: LiveCue, zh: str) -> None:
        self.store.set_translation(cue.cue_id, zh)
        self._cache[cue.ja] = zh
        if len(self._cache) > 256:
            oldest = next(iter(self._cache))
            self._cache.pop(oldest, None)
        self._history.append((cue.ja, zh))
        if len(self._history) > 4:
            self._history.pop(0)

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                break
            batch = [item]
            if not (self.stream and self.max_batch == 1):
                while len(batch) < self.max_batch:
                    try:
                        nxt = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop_event.set()
                        break
                    batch.append(nxt)

            t0 = time.monotonic()
            try:
                if self.stream and len(batch) == 1:
                    cue = batch[0]
                    zh, first_ms, cached = self._translate_stream_single(cue)
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    self._remember(cue, zh)
                    self.emit({
                        "type": "translation",
                        "cue_id": cue.cue_id,
                        "ja": cue.ja,
                        "start": cue.start,
                        "end": cue.end,
                        "zh": zh,
                        "latency_ms": latency_ms,
                        "first_token_ms": first_ms,
                        "cached": cached,
                        "queue_depth": self.queue.qsize(),
                        "model": self.model,
                    })
                else:
                    translations = self._translate_batch(batch)
                    latency_ms = int((time.monotonic() - t0) * 1000)
                    for cue, zh in zip(batch, translations):
                        self._remember(cue, zh)
                        self.emit({
                            "type": "translation",
                            "cue_id": cue.cue_id,
                            "ja": cue.ja,
                            "start": cue.start,
                            "end": cue.end,
                            "zh": zh,
                            "latency_ms": latency_ms,
                            "first_token_ms": None,
                            "cached": False,
                            "queue_depth": self.queue.qsize(),
                            "model": self.model,
                        })
                self._report_placement()
            except Exception as exc:
                self.emit({
                    "type": "error",
                    "message": f"翻译失败 (#{batch[0].cue_id}): {exc}",
                })
            if self._stop_event.is_set() and self.queue.empty():
                break


def run_live_pipeline(args) -> int:
    terms = {}
    if args.terms_file:
        try:
            terms = json.loads(Path(args.terms_file).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            fail(f"术语表读取失败: {exc}")

    reference_text = ""
    if args.reference_file:
        try:
            reference_text = Path(args.reference_file).read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            fail(f"参考文档读取失败: {exc}")

    emit_events = bool(args.emit_events)
    emit_lock = threading.Lock()

    def emit(payload: dict) -> None:
        with emit_lock:
            if emit_events:
                print(json.dumps(payload, ensure_ascii=False), flush=True)
            else:
                kind = payload.get("type")
                if kind == "status":
                    print(f"[{payload.get('stage', 'info')}] {payload.get('message', '')}",
                          file=sys.stderr, flush=True)
                elif kind == "final":
                    ts = f"{format_ts(payload['start'])} --> {format_ts(payload['end'])}"
                    print(f"\n[{ts}] #{payload['cue_id']} JA: {payload['ja']}", flush=True)
                elif kind == "translation":
                    print(f"    -> ZH ({payload['latency_ms']}ms): {payload['zh']}", flush=True)
                elif kind == "error":
                    print(f"[错误] {payload.get('message', '')}", file=sys.stderr, flush=True)

    fast_model = resolve_fast_model(args.ollama_model)
    out_prefix = Path(args.output_prefix) if args.output_prefix else (
        ROOT / "work" / f"live_{time.strftime('%Y%m%d_%H%M%S')}"
    )

    store = SubtitleStore()
    translator = LiveTranslator(
        host=args.ollama_host,
        model=fast_model,
        store=store,
        emit_fn=emit,
        terms=terms,
        reference_text=reference_text,
        max_queue=args.max_queue,
        max_batch=args.translate_batch,
        num_ctx=args.num_ctx,
        ollama_num_gpu=args.ollama_num_gpu,
        stream=args.stream,
        keep_alive=args.keep_alive,
        warmup=args.warmup,
    )
    try:
        translator.start()
    except RuntimeError as exc:
        fail(str(exc))

    if args.source_type == "json":
        try:
            items = load_cues_json(args.source)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            fail(f"ASR JSON 读取失败: {exc}")
        if not items:
            fail(f"ASR JSON 中没有可用字幕: {args.source}")
        emit({"type": "status", "stage": "json",
              "message": f"从 JSON 导入 {len(items)} 条 ASR 字幕: {args.source}"})
        for item in items:
            cue = store.add_final(
                item["start"], item["end"], item["ja"],
                item["avg_logprob"], cue_id=item["cue_id"],
            )
            emit({"type": "final", **cue.to_dict(), "cue": cue.to_dict()})
            if item["zh"]:
                store.set_translation(cue.cue_id, item["zh"])
                emit({
                    "type": "translation",
                    "cue_id": cue.cue_id,
                    "ja": cue.ja,
                    "start": cue.start,
                    "end": cue.end,
                    "zh": item["zh"],
                    "latency_ms": 0,
                    "first_token_ms": 0,
                    "cached": True,
                    "queue_depth": 0,
                    "model": fast_model,
                })
            else:
                translator.enqueue(cue)
        translator.stop_and_drain(timeout=max(60.0, 10.0 + len(items) * 2.0))
        paths = store.flush_srt(out_prefix, final_pass=True)
        if paths:
            emit({"type": "saved", **{k: str(v) for k, v in paths.items()}})
        emit({"type": "status", "stage": "done", "message": "JSON 字幕回放与翻译已结束"})
        return 0

    if args.source_type != "loopback" and not shutil.which("ffmpeg"):
        fail("未找到 ffmpeg，请先安装并加入 PATH")
    if args.source_type == "loopback":
        try:
            _import_soundcard()
        except RuntimeError as exc:
            fail(str(exc))

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fail("未安装 faster-whisper，请运行 pip install -r requirements.txt")

    emit({"type": "status", "stage": "init",
          "message": f"加载 Whisper ({args.model}) 与翻译模型 ({fast_model})..."})

    device = args.device
    compute_type = ("float16" if args.compute_type == "auto" else args.compute_type) \
        if device != "cpu" else ("int8" if args.compute_type == "auto" else args.compute_type)
    actual_device = device
    actual_compute = compute_type
    try:
        model = WhisperModel(args.model, device=device, compute_type=compute_type,
                             download_root=args.model_dir)
    except RuntimeError as exc:
        if device == "cpu":
            raise
        emit({"type": "status", "stage": "warning",
              "message": f"GPU 加载失败({exc})，回退到 CPU"})
        actual_device = "cpu"
        actual_compute = "int8" if args.compute_type == "auto" else args.compute_type
        model = WhisperModel(args.model, device="cpu", compute_type=actual_compute,
                             download_root=args.model_dir)
    try:
        actual_device = str(model.model.device)
    except Exception:
        pass
    emit({
        "type": "gpu",
        "component": "asr",
        "device": actual_device,
        "compute_type": actual_compute,
        "message": f"ASR 模型 {args.model} 实际运行位置: {actual_device} ({actual_compute})",
    })
    emit({"type": "status", "stage": "init",
          "message": f"ASR 设备 {actual_device}/{actual_compute}，"
                     f"LLM num_gpu={args.ollama_num_gpu if args.ollama_num_gpu is not None else 'auto'}"
                     f"，流式={args.stream}，num_ctx={args.num_ctx}"})

    pcm_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
    stop_event = threading.Event()

    def handle_sig(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_sig)

    def _put_pcm(data: bytes) -> None:
        try:
            pcm_queue.put(data, timeout=1.0)
        except queue.Full:
            emit({"type": "status", "stage": "warning",
                  "message": "音频缓冲队列已满，ASR 处理偏慢"})

    def _loopback_reader() -> None:
        attempts = 0
        max_attempts = max(1, args.reconnect_attempts)
        while not stop_event.is_set() and attempts < max_attempts:
            attempts += 1
            try:
                mic = resolve_loopback_microphone(args.source)
                emit({"type": "status", "stage": "capturing",
                      "message": f"正在采集系统播放音频 (WASAPI Loopback): {mic.name}"})
                pending = bytearray()
                with mic.recorder(samplerate=SAMPLE_RATE, channels=1,
                                  blocksize=1600) as recorder:
                    while not stop_event.is_set():
                        frames = recorder.record(numframes=1600)
                        pcm = float32_to_pcm16_bytes(frames)
                        if not pcm:
                            continue
                        pending.extend(pcm)
                        if len(pending) >= CHUNK_BYTES:
                            _put_pcm(bytes(pending))
                            pending.clear()
                    if pending:
                        _put_pcm(bytes(pending))
                break
            except Exception as exc:
                if stop_event.is_set():
                    break
                emit({"type": "error", "message": f"系统音频采集失败: {exc}"})
                if attempts >= max_attempts:
                    break
                emit({"type": "status", "stage": "reconnecting",
                      "message": f"系统音频采集中断，准备第 {attempts}/{max_attempts} 次重连..."})
                time.sleep(min(5, attempts * 1.5))
        pcm_queue.put(None)

    def audio_reader() -> None:
        if args.source_type == "loopback":
            _loopback_reader()
            return
        attempts = 0
        max_attempts = 1 if args.source_type == "file" else max(1, args.reconnect_attempts)
        while not stop_event.is_set() and attempts < max_attempts:
            attempts += 1
            cmd = build_ffmpeg_cmd(args.source, args.source_type)
            emit({"type": "status", "stage": "capturing",
                  "message": f"正在采集音频 ({args.source_type}): {args.source}"})
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            assert proc.stdout is not None
            next_tick = time.monotonic()
            try:
                while not stop_event.is_set():
                    data = proc.stdout.read(CHUNK_BYTES)
                    if not data:
                        break
                    if args.source_type == "file" and args.pace > 0:
                        next_tick += CHUNK_SECONDS / args.pace
                        delay = next_tick - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                    _put_pcm(data)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)

            rc = proc.returncode
            if stop_event.is_set() or args.source_type == "file" or rc == 0:
                break
            err_msg = (proc.stderr.read().decode("utf-8", errors="replace").strip()
                       if proc.stderr else "")
            emit({"type": "status", "stage": "reconnecting",
                  "message": f"音频流中断 (code={rc}, {err_msg})，准备第 {attempts}/{max_attempts} 次重连..."})
            time.sleep(min(5, attempts * 1.5))
        pcm_queue.put(None)

    reader_thread = threading.Thread(target=audio_reader, daemon=True)
    reader_thread.start()

    window_bytes = int(args.window_seconds * BYTES_PER_SEC)
    overlap_bytes = int(args.overlap_seconds * BYTES_PER_SEC)
    step_bytes = max(BYTES_PER_SEC, window_bytes - overlap_bytes)

    policy = transcribe_fsm.Policy(enable_music=args.drop_music)
    stabilizer = SlidingWindowStabilizer(
        commit_margin=min(args.overlap_seconds, 1.8), policy=policy)

    buf = bytearray()
    buf_start_sec = 0.0
    last_save = time.monotonic()

    def run_asr_window(raw: bytes, win_start: float, is_final: bool = False) -> None:
        audio_f32 = pcm_bytes_to_float32(raw)
        if len(audio_f32) < SAMPLE_RATE * 0.3:
            return
        win_end = win_start + len(audio_f32) / SAMPLE_RATE
        t0 = time.monotonic()
        opts = dict(
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": args.vad_min_silence},
            beam_size=args.beam_size,
            temperature=args.temperature,
            condition_on_previous_text=False,
        )
        if args.initial_prompt:
            opts["initial_prompt"] = args.initial_prompt
        if args.hotwords:
            opts["hotwords"] = args.hotwords
        segs, _ = model.transcribe(audio_f32, language="ja", **opts)
        seg_list = list(segs)
        asr_ms = int((time.monotonic() - t0) * 1000)

        finals, drafts = stabilizer.process_window(
            win_start, win_end, seg_list, is_final_flush=is_final)
        for seg in finals:
            cue = store.add_final(seg.start, seg.end, seg.text, seg.avg_logprob)
            emit({"type": "final", **cue.to_dict(), "cue": cue.to_dict()})
            translator.enqueue(cue)
        for seg in drafts:
            emit({
                "type": "draft",
                "start": seg.start,
                "end": seg.end,
                "ja": seg.text,
            })
        emit({
            "type": "metrics",
            "audio_sec": round(win_end, 1),
            "asr_ms": asr_ms,
            "asr_device": actual_device,
            "queue_depth": translator.queue.qsize(),
            "pcm_queue": pcm_queue.qsize(),
        })

    try:
        while True:
            chunk = pcm_queue.get()
            if chunk is None:
                break
            buf.extend(chunk)
            while len(buf) >= window_bytes:
                win_raw = bytes(buf[:window_bytes])
                run_asr_window(win_raw, buf_start_sec, is_final=False)
                del buf[:step_bytes]
                buf_start_sec += step_bytes / BYTES_PER_SEC
                if time.monotonic() - last_save >= 3.0:
                    paths = store.flush_srt(out_prefix, final_pass=False)
                    if paths:
                        emit({"type": "saved", **{k: str(v) for k, v in paths.items()}})
                    last_save = time.monotonic()

        if buf:
            run_asr_window(bytes(buf), buf_start_sec, is_final=True)
    finally:
        stop_event.set()
        translator.stop_and_drain(timeout=30.0)
        paths = store.flush_srt(out_prefix, final_pass=True)
        if paths:
            emit({"type": "saved", **{k: str(v) for k, v in paths.items()}})
        emit({"type": "status", "stage": "done", "message": "实时翻译已结束"})
    return 0


def main(argv=None):
    load_env()
    p = argparse.ArgumentParser(description="日语节目实时转录与快速中文翻译")
    p.add_argument("source", nargs="?",
                   help="音频文件、流媒体 URL、系统播放回环设备名或本机录音设备名；系统播放可用 default")
    p.add_argument("--source-type", choices=("file", "stream", "device", "loopback", "json"),
                   default="file",
                   help="输入类型：file/stream/device/loopback（系统播放回环）/json（ASR 字幕 JSON 回放）")
    p.add_argument("--list-devices", action="store_true", help="列出本机可用 DirectShow 音频设备")
    p.add_argument("--list-loopback", action="store_true",
                   help="列出可采集系统播放音频的 WASAPI Loopback 输出设备")
    p.add_argument("-o", "--output-prefix", help="输出 SRT 前缀，默认 work/live_<时间戳>")
    p.add_argument("--model", default=env("WHISPER_MODEL", "large-v3-turbo"))
    p.add_argument("--device", default=env("WHISPER_DEVICE", "auto"),
                   help="ASR 运行设备：auto / cuda / cpu")
    p.add_argument("--compute-type", default=env("WHISPER_COMPUTE_TYPE", "auto"))
    p.add_argument("--ollama-num-gpu", default=env("OLLAMA_NUM_GPU", "auto"),
                   help="Ollama GPU 层数：auto=自动，99/all=全部放 GPU，0=仅 CPU")
    p.add_argument("--model-dir", default=env("WHISPER_MODEL_DIR", str(ROOT / "models")))
    p.add_argument("--initial-prompt", default=env("WHISPER_INITIAL_PROMPT", ""))
    p.add_argument("--hotwords", default=env("WHISPER_HOTWORDS", ""))
    p.add_argument("--vad-min-silence", type=int,
                   default=int(env("WHISPER_VAD_MIN_SILENCE", "500")))
    p.add_argument("--drop-music", action="store_true",
                   default=env("WHISPER_DROP_MUSIC", "0").strip() == "1")
    p.add_argument("--window-seconds", type=float, default=6.0,
                   help="ASR 滑动窗口秒数（默认 6.0；越短首字越快，但上下文更少）")
    p.add_argument("--overlap-seconds", type=float, default=2.0,
                   help="相邻窗口重叠秒数（默认 2.0）")
    p.add_argument("--beam-size", type=int,
                   default=int(env("WHISPER_BEAM_SIZE", "1")),
                   help="Whisper beam size：实时默认 1（最快）；精度优先可设 5")
    p.add_argument("--temperature", type=float,
                   default=float(env("WHISPER_TEMPERATURE", "0.0")),
                   help="Whisper 采样温度；实时默认 0.0，避免低置信回退多次解码增加延迟")
    p.add_argument("--pace", type=float, default=1.0,
                   help="本地文件模拟实时倍速（1.0=实时，0=全速）")
    p.add_argument("--reconnect-attempts", type=int, default=5,
                   help="流媒体/设备断流最大重连次数")
    p.add_argument("--ollama-host", default=env("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    p.add_argument("--ollama-model", default=None,
                   help="覆盖翻译模型（默认优先使用 .env 的 HY_MT_MODEL_FAST）")
    p.add_argument("--num-ctx", type=int, default=1200,
                   help="固定 Ollama 上下文长度（不要动态变化，避免触发模型重载）")
    p.add_argument("--max-queue", type=int, default=32)
    p.add_argument("--translate-batch", type=int, default=1,
                   help="翻译批量句数；默认 1（流式单句最低延迟）")
    p.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True,
                   help="单句翻译使用 Ollama 流式输出并增量更新字幕（默认开启）")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                   help="启动时提前预热翻译模型，避免首句等待模型加载（默认开启）")
    p.add_argument("--keep-alive", default=env("OLLAMA_KEEP_ALIVE", "30m"),
                   help="Ollama 模型常驻时间（默认 30m）")
    p.add_argument("--terms-file", help="术语对照 JSON 文件")
    p.add_argument("--reference-file", help="背景参考 Markdown 文件")
    p.add_argument("--emit-events", action="store_true",
                   help="向 stdout 输出 JSONL 结构化实时事件（供 GUI 解析）")
    args = p.parse_args(argv)

    if args.list_devices:
        for dev in list_dshow_audio_devices():
            print(dev)
        return
    if args.list_loopback:
        try:
            for dev in list_loopback_devices():
                print(dev)
        except RuntimeError as exc:
            fail(str(exc))
        return

    if args.source_type == "loopback":
        if not args.source:
            args.source = "default"
    elif not args.source:
        fail("请提供音频源（文件、URL、设备名或 ASR JSON），或使用 --list-devices / --list-loopback")
    if args.source_type in ("file", "json") and not Path(args.source).is_file():
        fail(f"找不到输入文件: {args.source}")
    if args.window_seconds <= 1.0 or args.overlap_seconds < 0 or args.overlap_seconds >= args.window_seconds:
        fail("窗口参数无效：需满足 window_seconds > 1 且 0 <= overlap_seconds < window_seconds")
    if args.beam_size < 1:
        fail("--beam-size 必须大于 0")
    args.ollama_num_gpu = parse_ollama_num_gpu(args.ollama_num_gpu)

    sys.exit(run_live_pipeline(args))


if __name__ == "__main__":
    main()
