"""Step 1b: Speaker diarization & voiceprint matching using Silero VAD + SpeechBrain ECAPA-TDNN.

Algorithm (v4, sub-window clustering):
  1. Silero VAD -> speech segments (>= min_segment_sec).
  2. Each VAD segment is cut into fixed-length sub-windows (window_sec, hop step_sec)
     that never cross a segment boundary; every sub-window -> one ECAPA-TDNN embedding.
     (Short segments <= window_sec are embedded whole, with no zero-padding.)
  3. All sub-window embeddings are clustered together with complete-linkage
     agglomerative clustering (cosine). Sub-window embeddings separate speakers even
     inside one long VAD segment, where a segment-level average would only give a
     blended voice.
  4. Clusters whose centroids are more similar than merge_threshold are merged
     (one speaker split across two clusters) and tiny clusters are absorbed into
     their nearest neighbour.
  5. Every VAD segment is labelled by the majority label of its sub-windows. Long
     segments that contain several speakers are split at the label change points.
  6. Each cluster is matched once against the voiceprint gallery.
"""
import argparse
import json
import math
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ROOT, WORK_DIR, WORK_DIARIZATION_BIN_DIR,
                    WORK_DIARIZATION_JSON_DIR, env, fail, is_within,
                    load_env)  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_MODEL_DIR = ROOT / "models" / "speechbrain"
DEFAULT_GALLERY_PATH = WORK_DIARIZATION_JSON_DIR / "voiceprints.json"
DEFAULT_BIN_DIR = WORK_DIARIZATION_BIN_DIR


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


def _embed_variable_length(encoder, chunks: list[np.ndarray], batch_size: int = 64) -> np.ndarray:
    """Embed variable-length chunks without zero-padding.

    Chunks are grouped by identical sample length so each batch can be stacked;
    batches never cross a length group. Output rows are (num_chunks, emb_dim), L2-normalised.
    """
    import torch

    if not chunks:
        return np.zeros((0, 0), dtype=np.float32)

    out: list[np.ndarray | None] = [None] * len(chunks)
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and len(chunks[order[j]]) == len(chunks[order[i]]):
            j += 1
        for b in range(i, j, batch_size):
            idx = order[b:min(b + batch_size, j)]
            tensor = torch.from_numpy(np.stack([chunks[t] for t in idx]))
            with torch.no_grad():
                emb = encoder.encode_batch(tensor)
            e = emb.squeeze(1).cpu().numpy()
            for t, v in zip(idx, e):
                out[t] = v
        i = j
    X = np.stack(out).astype(np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _segment_embedding(
    encoder,
    audio: np.ndarray,
    start_sec: float,
    end_sec: float,
    window_sec: float,
    step_sec: float,
) -> np.ndarray:
    """Average embedding over sliding windows of one VAD segment (short segments: whole segment)."""
    if end_sec - start_sec <= window_sec:
        chunk = audio[int(start_sec * SAMPLE_RATE):int(end_sec * SAMPLE_RATE)]
        return _embed_variable_length(encoder, [chunk])[0]

    starts = np.arange(start_sec, end_sec - 0.5 + 1e-6, step_sec)
    wins = []
    for cur in starts:
        win_end = min(end_sec, cur + window_sec)
        if win_end - cur >= 0.5:
            wins.append(audio[int(cur * SAMPLE_RATE):int(win_end * SAMPLE_RATE)])
    if not wins:
        chunk = audio[int(start_sec * SAMPLE_RATE):int(end_sec * SAMPLE_RATE)]
        return _embed_variable_length(encoder, [chunk])[0]
    return _l2_normalize(_embed_variable_length(encoder, wins).mean(0))


def _sub_windows(
    start_sec: float,
    end_sec: float,
    window_sec: float,
    step_sec: float,
    min_window_sec: float = 1.5,
) -> list[tuple[float, float]]:
    """Fixed-length sub-windows inside one VAD segment; never cross the segment boundary.

    Segments shorter than window_sec are embedded whole. Returns [(start, end), ...].
    """
    if end_sec - start_sec <= window_sec:
        return [(start_sec, end_sec)]
    out = []
    cur = start_sec
    while cur < end_sec - min_window_sec + 1e-6:
        win_end = min(end_sec, cur + window_sec)
        out.append((cur, win_end))
        cur += step_sec
    return out


def _cluster_windows(
    X: np.ndarray,
    k: int,
    merge_threshold: float,
    min_cluster_sec: float,
    durations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Complete-linkage clustering of sub-window embeddings + centroid merge.

    Returns (labels, centroids). Clusters are re-indexed by descending total duration.
    """
    n = len(X)
    k = max(1, min(int(k), n))
    try:
        from sklearn.cluster import AgglomerativeClustering
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="complete").fit_predict(X)
    except ImportError:
        labels = _greedy_kmeans(X, k, durations)

    # Merge clusters whose centroids are nearly identical (one speaker split in two).
    while True:
        n_c = labels.max() + 1
        cents = np.stack([_l2_normalize(X[labels == c].mean(0)) for c in range(n_c)])
        if n_c < 2:
            break
        S = cents @ cents.T
        np.fill_diagonal(S, -1.0)
        c1, c2 = np.unravel_index(int(np.argmax(S)), S.shape)
        if S[c1, c2] < merge_threshold:
            break
        labels[labels == c2] = c1
        _, labels = np.unique(labels, return_inverse=True)

    # Absorb tiny clusters into their nearest neighbour.
    while True:
        n_c = labels.max() + 1
        sizes = np.array([durations[labels == c].sum() for c in range(n_c)])
        if n_c < 2 or sizes.min() >= min_cluster_sec:
            break
        c_small = int(np.argmin(sizes))
        cents = np.stack([_l2_normalize(X[labels == c].mean(0)) for c in range(n_c)])
        sims = cents[c_small] @ cents.T
        sims[c_small] = -1.0
        labels[labels == c_small] = int(np.argmax(sims))
        _, labels = np.unique(labels, return_inverse=True)

    # Re-index by descending total duration.
    n_c = labels.max() + 1
    sizes = [(float(durations[labels == c].sum()), c) for c in range(n_c)]
    order = [c for _, c in sorted(sizes, key=lambda t: -t[0])]
    remap = {c: i for i, c in enumerate(order)}
    labels = np.array([remap[int(l)] for l in labels])
    cents = np.stack([_l2_normalize(X[labels == i].mean(0)) for i in range(len(order))])
    return labels, cents


def _runs_from_labels(
    idx: list[int],
    lab: np.ndarray,
    wins_meta: list[tuple[int, float, float]],
    min_run_sec: float = 1.0,
) -> list[tuple[int, float, float]]:
    """Turn the sub-window labels of one VAD segment into speaker runs.

    Consecutive sub-windows with the same label form a run; runs shorter than
    min_run_sec are dropped. Returns [(cluster, start, end), ...].
    """
    runs: list[list] = []
    for i, l in zip(idx, lab):
        ws, we = wins_meta[i][1], wins_meta[i][2]
        if runs and runs[-1][0] == int(l):
            runs[-1][2] = we
        else:
            runs.append([int(l), ws, we])
    return [(c, ws, we) for c, ws, we in runs if we - ws >= min_run_sec]


def _greedy_kmeans(X: np.ndarray, k: int, durations: np.ndarray | None = None) -> np.ndarray:
    """Fallback when sklearn is unavailable: duration-weighted seeding + Lloyd iterations.

    Plain farthest-point seeding latches onto any outlier window (a 0.4 s burst of
    noise is "farthest" from everything), which would leave one centroid wasted on
    it. Seeds are therefore picked among windows whose duration is at least
    `--min-cluster-sec` / 10 when durations are given, and Lloyd iterations use
    duration-weighted means.
    """
    n = len(X)
    k = max(1, min(int(k), n))
    w = np.ones(n, dtype=np.float64) if durations is None else np.asarray(durations, dtype=np.float64)
    w = np.maximum(w, 1e-6)
    eligible = np.ones(n, dtype=bool) if durations is None else (w >= max(1e-6, w.sum() * 0.01))
    if not eligible.any():
        eligible[:] = True
    # First seed: the window closest to the duration-weighted mean (most "central").
    mean = _l2_normalize((X * w[:, None]).sum(0))
    sims = X @ mean
    sims[~eligible] = -np.inf
    seeds = [int(np.argmax(sims))]
    while len(seeds) < k:
        dist = np.min(np.stack([1.0 - X @ X[s] for s in seeds]), axis=0)
        dist[~eligible] = -1.0
        if dist.max() <= 0.0:
            break
        seeds.append(int(np.argmax(dist)))
    cents = X[seeds].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(10):
        labels = (X @ cents.T).argmax(1)
        for c in range(len(seeds)):
            m = labels == c
            if m.any():
                cents[c] = _l2_normalize((X[m] * w[m, None]).sum(0))
    return (X @ cents.T).argmax(1)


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
            cur = {key: item[key] for key in ("start", "end", "speaker") if key in item}
            if "cluster" in item:
                cur["cluster"] = item["cluster"]
            if "is_known" in item:
                cur["is_known"] = item["is_known"]
            confidences = [item.get("confidence", 1.0)]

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
    match_threshold: float = 0.55,
    num_speakers: int = 2,
    window_sec: float = 3.0,
    step_sec: float = 1.5,
    max_gap: float = 1.0,
    padding: float = 0.1,
    min_segment_sec: float = 0.6,
    merge_threshold: float = 0.80,
    min_cluster_sec: float = 30.0,
    device: str = "auto",
    bin_dir: Path | None = None,
    save_binary_cache: bool = False,
) -> dict:
    """V4: sub-window complete-linkage clustering + majority vote per VAD segment + voiceprint naming.

    - Every VAD segment (>= min_segment_sec) is cut into window_sec sub-windows (hop step_sec)
      that never cross the segment boundary; each sub-window gets one ECAPA-TDNN embedding.
    - All sub-windows are clustered with complete-linkage agglomerative clustering (cosine);
      near-identical centroids are merged, tiny clusters are absorbed.
    - Each VAD segment is labelled by the majority of its sub-windows; long segments
      containing several speakers are split at the label change points.
    - Each cluster is matched at most once against the gallery (cosine >= match_threshold).
    """
    audio = load_wav_mono_16k(audio_path)
    total_duration = len(audio) / SAMPLE_RATE

    speech_segments = _detect_speech_segments(audio)
    encoder = _load_ecapa_encoder(model_dir, device)
    gallery = load_gallery(gallery_path) if gallery_path else {}

    segs = [(s, e) for s, e in speech_segments if e - s >= min_segment_sec]
    if not segs:
        return {"audio": str(audio_path), "duration": round(total_duration, 3), "segments": []}

    # Sub-windows: (segment index, start, end)
    wins_meta: list[tuple[int, float, float]] = []
    wins_audio: list[np.ndarray] = []
    for si, (a, b) in enumerate(segs):
        for ws, we in _sub_windows(a, b, window_sec, step_sec):
            wins_meta.append((si, ws, we))
            wins_audio.append(audio[int(ws * SAMPLE_RATE):int(we * SAMPLE_RATE)])

    X = _embed_variable_length(encoder, wins_audio)
    win_durs = np.array([we - ws for _, ws, we in wins_meta], dtype=np.float64)
    if save_binary_cache and bin_dir is not None:
        bin_dir.mkdir(parents=True, exist_ok=True)
        np.save(bin_dir / f"{audio_path.stem}.embeddings.npy", X)
        np.save(bin_dir / f"{audio_path.stem}.durations.npy", win_durs)
        np.save(
            bin_dir / f"{audio_path.stem}.windows.npy",
            np.asarray(wins_meta, dtype=np.float64),
        )
    k = max(1, min(int(num_speakers), len(X)))
    labels, cents = _cluster_windows(X, k, merge_threshold, min_cluster_sec, win_durs)
    n_clusters = len(cents)

    # Per-segment runs; split long segments at label change points.
    window_results: list[dict] = []
    for si, (a, b) in enumerate(segs):
        idx = [i for i, m in enumerate(wins_meta) if m[0] == si]
        for c, ws, we in _runs_from_labels(idx, labels[idx], wins_meta):
            window_results.append(
                {"start": float(ws), "end": float(we), "speaker": int(c), "confidence": 1.0, "cluster": int(c)}
            )

    # Name each cluster at most once from the gallery (greedy by similarity).
    names: dict[int, str] = {}
    if gallery:
        gnames = list(gallery)
        gal = np.stack([gallery[n]["embedding"] for n in gnames])
        pairs = sorted(
            ((float(cents[c] @ gal[g]), c, g) for c in range(n_clusters) for g in range(len(gnames))),
            key=lambda t: -t[0],
        )
        used_c, used_g = set(), set()
        for sim, c, g in pairs:
            if c in used_c or g in used_g or sim < match_threshold:
                continue
            names[c] = gnames[g]
            used_c.add(c)
            used_g.add(g)

    for c in range(n_clusters):
        names.setdefault(c, f"SPEAKER_{c:02d}")

    if save_gallery_flag and gallery_path:
        for c in range(n_clusters):
            if names[c].startswith("SPEAKER_"):
                update_gallery_entry(gallery, names[c], cents[c], float(win_durs[labels == c].sum()))
        save_gallery(gallery_path, gallery)

    # Remap speaker ids to names, then merge consecutive windows of the same speaker.
    for r in window_results:
        r["speaker"] = names[r["speaker"]]
    merged = merge_speaker_segments(window_results, max_gap=max_gap, padding=padding,
                                    total_duration=total_duration)
    return {
        "audio": str(audio_path),
        "duration": round(total_duration, 3),
        "method": "v4-subwindow",
        "speakers": {names[c]: {"cluster": c, "total_sec": round(float(win_durs[labels == c].sum()), 3)}
                     for c in range(n_clusters)},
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
    segs = [(s, e) for s, e in speech_segments if e - s >= 0.6]
    if not segs:
        fail(f"未在音频中检测到有效人声：{audio_path}")

    encoder = _load_ecapa_encoder(model_dir, device)
    embs = [_segment_embedding(encoder, audio, s, e, 3.0, 1.0) for s, e in segs]
    mean_emb = _l2_normalize(np.mean(embs, axis=0))
    total_dur = sum(e - s for s, e in segs)

    gallery = load_gallery(gallery_path)
    update_gallery_entry(gallery, name, mean_emb, total_dur)
    save_gallery(gallery_path, gallery)
    print(f"已注册声纹 '{name}'（有效语音 {total_dur:.2f}s）-> {gallery_path}")


def main():
    load_env()
    parser = argparse.ArgumentParser(description="Silero VAD + ECAPA-TDNN 说话人分析与声纹库管理")
    parser.add_argument("audio", nargs="?", help="16 kHz 单声道 WAV 音频路径")
    parser.add_argument("-o", "--output", help="输出 *.speakers.json 路径（work 内音频默认输出到 work/diarization/json）")
    parser.add_argument(
        "--model-dir",
        default=env("ECAPA_MODEL_DIR", str(DEFAULT_MODEL_DIR)),
        help="本地 SpeechBrain ECAPA-TDNN 模型目录",
    )
    parser.add_argument(
        "--gallery",
        default=env("VOICEPRINT_GALLERY", str(DEFAULT_GALLERY_PATH)),
        help="声纹库 JSON 路径（默认 work/diarization/json/voiceprints.json）",
    )
    parser.add_argument(
        "--bin-dir",
        default=env("DIARIZE_BIN_DIR", str(DEFAULT_BIN_DIR)),
        help="二进制中间文件（*.npy 声纹特征缓存）目录（默认 work/diarization/bin）",
    )
    parser.add_argument("--save-binary-cache", action="store_true",
                        help="将子窗嵌入等二进制中间文件保存到 --bin-dir")
    parser.add_argument("--save-gallery", action="store_true", help="将本次聚类出的新说话人声纹落盘到声纹库")
    parser.add_argument("--enroll", help="注册已知说话人声纹，格式: 姓名=音频路径")
    parser.add_argument("--match-threshold", type=float, default=0.55,
                        help="簇质心与声纹库余弦相似度匹配阈值（默认 0.55）")
    parser.add_argument("--num-speakers", type=int, default=2, help="说话人数 k（默认 2）")
    parser.add_argument("--window-sec", type=float, default=3.0, help="子窗时长（秒）")
    parser.add_argument("--step-sec", type=float, default=1.5, help="子窗滑动步长（秒）")
    parser.add_argument("--merge-threshold", type=float, default=0.80,
                        help="质心余弦相似度高于此值的簇将被合并（默认 0.80）")
    parser.add_argument("--min-cluster-sec", type=float, default=30.0,
                        help="总时长低于此值的簇并入最近邻（默认 30s）")
    parser.add_argument("--min-segment-sec", type=float, default=0.6, help="参与聚类的最短 VAD 段时长")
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

    if args.output:
        out_path = Path(args.output)
    elif is_within(audio_path, WORK_DIR):
        out_path = WORK_DIARIZATION_JSON_DIR / f"{audio_path.stem}.speakers.json"
    else:
        out_path = audio_path.with_suffix(".speakers.json")
    bin_dir = Path(args.bin_dir) if args.bin_dir else DEFAULT_BIN_DIR
    result = diarize_audio(
        audio_path=audio_path,
        model_dir=model_dir,
        gallery_path=gallery_path,
        save_gallery_flag=args.save_gallery,
        match_threshold=args.match_threshold,
        num_speakers=args.num_speakers,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        merge_threshold=args.merge_threshold,
        min_cluster_sec=args.min_cluster_sec,
        min_segment_sec=args.min_segment_sec,
        device=args.device,
        bin_dir=bin_dir,
        save_binary_cache=args.save_binary_cache,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, info in result.get("speakers", {}).items():
        print(f"  {name}: 簇 {info['cluster']}，共 {info['total_sec']:.0f}s")
    print(f"说话人分析完成：共 {len(result['segments'])} 个片段 -> {out_path}")


if __name__ == "__main__":
    main()
