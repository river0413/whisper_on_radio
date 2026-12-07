"""Step 1b: Speaker diarization & voiceprint matching using Silero VAD + SpeechBrain ECAPA-TDNN."""
import argparse
import json
import math
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, env, fail, load_env  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_MODEL_DIR = ROOT / "models" / "speechbrain"
DEFAULT_GALLERY_PATH = ROOT / "work" / "voiceprints.json"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return vec / norm


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_l2_normalize(a), _l2_normalize(b)))


def load_wav_mono_16k(path: Path) -> np.ndarray:
    """Load a 16 kHz mono 16-bit PCM WAV file as float32 in [-1, 1]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        if rate != SAMPLE_RATE or channels != 1 or sampwidth != 2:
            fail(
                f"需要 16 kHz 单声道 16-bit WAV，当前为 {rate} Hz / {channels}ch / {sampwidth * 8}-bit: {path}"
            )
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio


def load_gallery(path: Path) -> dict[str, dict]:
    """Load persisted voiceprint gallery from JSON."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    speakers = data.get("speakers", {})
    gallery = {}
    for name, info in speakers.items():
        emb = np.asarray(info["embedding"], dtype=np.float32)
        gallery[name] = {
            "embedding": _l2_normalize(emb),
            "sample_count": int(info.get("sample_count", 1)),
            "duration_sec": float(info.get("duration_sec", 0.0)),
            "updated_at": info.get("updated_at", ""),
        }
    return gallery


def save_gallery(path: Path, gallery: dict[str, dict]) -> None:
    """Persist voiceprint gallery to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "speakers": {
            name: {
                "embedding": _l2_normalize(np.asarray(info["embedding"], dtype=np.float32)).tolist(),
                "sample_count": int(info.get("sample_count", 1)),
                "duration_sec": round(float(info.get("duration_sec", 0.0)), 3),
                "updated_at": info.get("updated_at") or datetime.now(timezone.utc).isoformat(),
            }
            for name, info in sorted(gallery.items())
        },
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def update_gallery_entry(
    gallery: dict[str, dict],
    name: str,
    new_embedding: np.ndarray,
    duration_sec: float,
) -> None:
    """Incrementally update a speaker's centroid embedding in the gallery."""
    norm_emb = _l2_normalize(new_embedding)
    now = datetime.now(timezone.utc).isoformat()
    if name not in gallery:
        gallery[name] = {
            "embedding": norm_emb,
            "sample_count": 1,
            "duration_sec": duration_sec,
            "updated_at": now,
        }
        return

    entry = gallery[name]
    old_count = max(1, int(entry.get("sample_count", 1)))
    old_emb = np.asarray(entry["embedding"], dtype=np.float32)
    merged = _l2_normalize((old_emb * old_count + norm_emb) / (old_count + 1))
    entry["embedding"] = merged
    entry["sample_count"] = old_count + 1
    entry["duration_sec"] = float(entry.get("duration_sec", 0.0)) + duration_sec
    entry["updated_at"] = now


def _load_ecapa_encoder(model_dir: Path, device: str):
    if not model_dir.is_dir():
        fail(f"未找到 ECAPA-TDNN 模型目录: {model_dir}")
    try:
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except ImportError as exc:
        fail(f"缺少依赖（需要 torch 与 speechbrain）：{exc}")

    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        if not torch.cuda.is_available():
            fail("已请求 CUDA 推理，但当前 PyTorch 环境未检测到可用 CUDA 设备")
        device = "cuda:0"
    return EncoderClassifier.from_hparams(
        source=str(model_dir),
        savedir=str(model_dir),
        run_opts={"device": device},
    )


def _detect_speech_segments(audio: np.ndarray, min_speech_ms: int = 300, min_silence_ms: int = 300):
    """Run Silero VAD on 16 kHz mono float32 audio and return [(start_sec, end_sec), ...]."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        fail(f"缺少 silero-vad 依赖（pip install silero-vad）：{exc}")

    model = load_silero_vad()
    wav_tensor = torch.from_numpy(audio)
    timestamps = get_speech_timestamps(
        wav_tensor,
        model,
        sampling_rate=SAMPLE_RATE,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        return_seconds=True,
    )
    return [(float(item["start"]), float(item["end"])) for item in timestamps]


def _extract_embedding(encoder, chunk: np.ndarray) -> np.ndarray:
    import torch

    tensor = torch.from_numpy(chunk).unsqueeze(0)
    with torch.no_grad():
        emb = encoder.encode_batch(tensor)
    vec = emb.squeeze().detach().cpu().numpy().astype(np.float32)
    return _l2_normalize(vec)


def _window_chunks(
    audio: np.ndarray,
    speech_segments: list[tuple[float, float]],
    window_sec: float = 1.5,
    step_sec: float = 0.75,
    min_chunk_sec: float = 0.4,
) -> list[tuple[float, float, np.ndarray]]:
    """Slice VAD speech segments into overlapping windows for ECAPA-TDNN."""
    chunks = []
    total_len = len(audio)
    for start_sec, end_sec in speech_segments:
        dur = end_sec - start_sec
        if dur < min_chunk_sec:
            continue
        if dur <= window_sec:
            s_idx = max(0, int(round(start_sec * SAMPLE_RATE)))
            e_idx = min(total_len, int(round(end_sec * SAMPLE_RATE)))
            if e_idx > s_idx:
                chunks.append((start_sec, end_sec, audio[s_idx:e_idx]))
            continue

        cur = start_sec
        while cur < end_sec:
            win_end = min(end_sec, cur + window_sec)
            if win_end - cur < min_chunk_sec and chunks:
                break
            s_idx = max(0, int(round(cur * SAMPLE_RATE)))
            e_idx = min(total_len, int(round(win_end * SAMPLE_RATE)))
            if e_idx > s_idx:
                chunks.append((cur, win_end, audio[s_idx:e_idx]))
            if win_end >= end_sec:
                break
            cur += step_sec
    return chunks


def cluster_embeddings(
    embeddings: list[np.ndarray],
    similarity_threshold: float = 0.65,
    max_speakers: int | None = None,
) -> list[int]:
    """Greedy/centroid cosine clustering without requiring scikit-learn."""
    if not embeddings:
        return []

    centroids: list[np.ndarray] = []
    counts: list[int] = []
    labels: list[int] = []

    for emb in embeddings:
        norm_emb = _l2_normalize(emb)
        if not centroids:
            centroids.append(norm_emb)
            counts.append(1)
            labels.append(0)
            continue

        sims = [float(np.dot(norm_emb, c)) for c in centroids]
        best_idx = int(np.argmax(sims))
        best_sim = sims[best_idx]

        can_create_new = max_speakers is None or len(centroids) < max_speakers
        if best_sim >= similarity_threshold or not can_create_new:
            n = counts[best_idx]
            centroids[best_idx] = _l2_normalize((centroids[best_idx] * n + norm_emb) / (n + 1))
            counts[best_idx] = n + 1
            labels.append(best_idx)
        else:
            centroids.append(norm_emb)
            counts.append(1)
            labels.append(len(centroids) - 1)

    return labels


def merge_speaker_segments(
    window_results: list[dict],
    max_gap: float = 0.6,
    padding: float = 0.1,
    total_duration: float | None = None,
) -> list[dict]:
    """Merge consecutive windows belonging to the same speaker."""
    if not window_results:
        return []

    merged = []
    cur = dict(window_results[0])
    confidences = [cur.pop("confidence", 1.0)]

    for item in window_results[1:]:
        same_speaker = item["speaker"] == cur["speaker"]
        gap = item["start"] - cur["end"]
        if same_speaker and gap <= max_gap:
            cur["end"] = max(cur["end"], item["end"])
            confidences.append(item.get("confidence", 1.0))
        else:
            cur["confidence"] = round(sum(confidences) / len(confidences), 4)
            merged.append(cur)
            cur = dict(item)
            confidences = [cur.pop("confidence", 1.0)]

    cur["confidence"] = round(sum(confidences) / len(confidences), 4)
    merged.append(cur)

    if padding > 0:
        for idx, seg in enumerate(merged):
            prev_end = merged[idx - 1]["end"] if idx > 0 else 0.0
            next_start = merged[idx + 1]["start"] if idx + 1 < len(merged) else (total_duration or seg["end"] + padding)
            seg["start"] = round(max(prev_end, seg["start"] - padding, 0.0), 3)
            seg["end"] = round(min(next_start, seg["end"] + padding), 3)
    else:
        for seg in merged:
            seg["start"] = round(seg["start"], 3)
            seg["end"] = round(seg["end"], 3)

    return merged


def diarize_audio(
    audio_path: Path,
    model_dir: Path,
    gallery_path: Path | None = None,
    save_gallery_flag: bool = False,
    match_threshold: float = 0.65,
    cluster_threshold: float = 0.65,
    max_speakers: int | None = None,
    window_sec: float = 1.5,
    step_sec: float = 0.75,
    max_gap: float = 0.6,
    padding: float = 0.1,
    device: str = "auto",
) -> dict:
    audio = load_wav_mono_16k(audio_path)
    total_duration = len(audio) / SAMPLE_RATE

    speech_segments = _detect_speech_segments(audio)
    chunks = _window_chunks(audio, speech_segments, window_sec=window_sec, step_sec=step_sec)
    if not chunks:
        return {"audio": str(audio_path), "duration": round(total_duration, 3), "segments": []}

    encoder = _load_ecapa_encoder(model_dir, device)
    gallery = load_gallery(gallery_path) if gallery_path else {}

    embeddings = [_extract_embedding(encoder, chunk) for _, _, chunk in chunks]

    window_results: list[dict] = []
    unknown_indices: list[int] = []
    unknown_embeddings: list[np.ndarray] = []

    for idx, ((start_s, end_s, _), emb) in enumerate(zip(chunks, embeddings)):
        best_name = None
        best_sim = -1.0
        for name, info in gallery.items():
            sim = _cosine_similarity(emb, info["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_name = name

        if best_name is not None and best_sim >= match_threshold:
            window_results.append({
                "start": start_s,
                "end": end_s,
                "speaker": best_name,
                "is_known": True,
                "confidence": round(best_sim, 4),
            })
        else:
            unknown_indices.append(idx)
            unknown_embeddings.append(emb)
            window_results.append({
                "start": start_s,
                "end": end_s,
                "speaker": "",
                "is_known": False,
                "confidence": 1.0,
            })

    if unknown_embeddings:
        cluster_ids = cluster_embeddings(
            unknown_embeddings,
            similarity_threshold=cluster_threshold,
            max_speakers=max_speakers,
        )
        cluster_embs: dict[int, list[tuple[np.ndarray, float]]] = {}
        for pos, cid in zip(unknown_indices, cluster_ids):
            spk_label = f"SPEAKER_{cid:02d}"
            window_results[pos]["speaker"] = spk_label
            dur = window_results[pos]["end"] - window_results[pos]["start"]
            cluster_embs.setdefault(cid, []).append((embeddings[pos], dur))

        if save_gallery_flag and gallery_path:
            for cid, items in cluster_embs.items():
                spk_label = f"SPEAKER_{cid:02d}"
                mean_emb = _l2_normalize(np.mean([e for e, _ in items], axis=0))
                total_dur = sum(d for _, d in items)
                update_gallery_entry(gallery, spk_label, mean_emb, total_dur)

    if save_gallery_flag and gallery_path:
        save_gallery(gallery_path, gallery)

    merged = merge_speaker_segments(
        window_results,
        max_gap=max_gap,
        padding=padding,
        total_duration=total_duration,
    )
    return {
        "audio": str(audio_path),
        "duration": round(total_duration, 3),
        "segments": merged,
    }


def enroll_speaker(
    name: str,
    audio_path: Path,
    model_dir: Path,
    gallery_path: Path,
    device: str = "auto",
) -> None:
    audio = load_wav_mono_16k(audio_path)
    speech_segments = _detect_speech_segments(audio)
    chunks = _window_chunks(audio, speech_segments)
    if not chunks:
        fail(f"未在音频中检测到有效人声：{audio_path}")

    encoder = _load_ecapa_encoder(model_dir, device)
    embs = [_extract_embedding(encoder, chunk) for _, _, chunk in chunks]
    mean_emb = _l2_normalize(np.mean(embs, axis=0))
    total_dur = sum(end_s - start_s for start_s, end_s, _ in chunks)

    gallery = load_gallery(gallery_path)
    update_gallery_entry(gallery, name, mean_emb, total_dur)
    save_gallery(gallery_path, gallery)
    print(f"已注册声纹 '{name}'（有效语音 {total_dur:.2f}s）-> {gallery_path}")


def main():
    load_env()
    parser = argparse.ArgumentParser(description="Silero VAD + ECAPA-TDNN 说话人分析与声纹库管理")
    parser.add_argument("audio", nargs="?", help="16 kHz 单声道 WAV 音频路径")
    parser.add_argument("-o", "--output", help="输出 *.speakers.json 路径（默认与音频同目录）")
    parser.add_argument(
        "--model-dir",
        default=env("ECAPA_MODEL_DIR", str(DEFAULT_MODEL_DIR)),
        help="本地 SpeechBrain ECAPA-TDNN 模型目录",
    )
    parser.add_argument(
        "--gallery",
        default=env("VOICEPRINT_GALLERY", str(DEFAULT_GALLERY_PATH)),
        help="声纹库 JSON 路径",
    )
    parser.add_argument("--save-gallery", action="store_true", help="将本次聚类出的新说话人声纹落盘到声纹库")
    parser.add_argument("--enroll", help="注册已知说话人声纹，格式: 姓名=音频路径")
    parser.add_argument("--match-threshold", type=float, default=0.65, help="声纹库余弦相似度匹配阈值")
    parser.add_argument("--cluster-threshold", type=float, default=0.65, help="未知说话人聚类余弦相似度阈值")
    parser.add_argument("--max-speakers", type=int, default=None, help="最大说话人数上限")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="推理设备")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    gallery_path = Path(args.gallery) if args.gallery else None

    if args.enroll:
        if "=" not in args.enroll:
            fail("--enroll 格式应为: 姓名=音频路径")
        name, wav_str = args.enroll.split("=", 1)
        if not gallery_path:
            fail("注册声纹需要指定 --gallery 路径")
        enroll_speaker(name.strip(), Path(wav_str.strip()), model_dir, gallery_path, device=args.device)
        return

    if not args.audio:
        parser.error("请提供音频路径，或使用 --enroll 注册声纹")

    audio_path = Path(args.audio)
    if not audio_path.is_file():
        fail(f"找不到音频文件：{audio_path}")

    out_path = Path(args.output) if args.output else audio_path.with_suffix(".speakers.json")
    result = diarize_audio(
        audio_path=audio_path,
        model_dir=model_dir,
        gallery_path=gallery_path,
        save_gallery_flag=args.save_gallery,
        match_threshold=args.match_threshold,
        cluster_threshold=args.cluster_threshold,
        max_speakers=args.max_speakers,
        device=args.device,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"说话人分析完成：共 {len(result['segments'])} 个片段 -> {out_path}")


if __name__ == "__main__":
    main()
