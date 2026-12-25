import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import importlib

diarize = importlib.import_module("01b_diarize_speakers")


def test_gallery_save_load_and_update(tmp_path):
    gallery_path = tmp_path / "voiceprints.json"
    gallery = {}

    v1 = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    diarize.update_gallery_entry(gallery, "進藤あまね", v1, 2.5)
    diarize.update_gallery_entry(gallery, "進藤あまね", v2, 1.5)
    diarize.save_gallery(gallery_path, gallery)

    loaded = diarize.load_gallery(gallery_path)
    assert "進藤あまね" in loaded
    entry = loaded["進藤あまね"]
    assert entry["sample_count"] == 2
    assert abs(entry["duration_sec"] - 4.0) < 1e-6
    assert abs(np.linalg.norm(entry["embedding"]) - 1.0) < 1e-5

    raw = json.loads(gallery_path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert "進藤あまね" in raw["speakers"]


def test_cluster_windows_separates_distinct_speakers_and_orders_by_duration():
    # Speaker A: three windows (55 s); speaker B: two windows (23 s)
    a1 = np.array([1.0, 0.05, 0.0], dtype=np.float32)
    a2 = np.array([0.98, 0.0, 0.02], dtype=np.float32)
    b1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    b2 = np.array([0.05, 0.99, 0.0], dtype=np.float32)
    X = np.stack([a1, b1, a2, b2, a1]).astype(np.float32)
    durations = np.array([30.0, 20.0, 25.0, 3.0, 2.0])

    for labels in (_cluster_via_sklearn_or_fallback(X, durations)[0],
                   diarize._greedy_kmeans(X, 2, durations)):
        assert labels[0] == labels[2] == labels[4]
        assert labels[1] == labels[3]
        assert labels[0] != labels[1]

    labels, cents = _cluster_via_sklearn_or_fallback(X, durations)
    assert cents.shape == (2, 3)
    assert abs(np.linalg.norm(cents, axis=1) - 1.0).max() < 1e-5
    # cluster 0 = the most talkative speaker = A
    assert cents[0][0] > 0.9
    assert cents[1][1] > 0.9


def _cluster_via_sklearn_or_fallback(X, durations):
    return diarize._cluster_windows(
        X, k=2, merge_threshold=0.80, min_cluster_sec=1.0, durations=durations)


def test_cluster_windows_absorbs_tiny_cluster_and_reindexes():
    # A noisy window that is far from both speakers but lasts only 0.4 s.
    a1 = np.array([1.0, 0.05, 0.0], dtype=np.float32)
    a2 = np.array([0.99, 0.01, 0.0], dtype=np.float32)
    b1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    noise = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    X = np.stack([a1, b1, a2, noise]).astype(np.float32)
    durations = np.array([30.0, 20.0, 25.0, 0.4])

    labels, cents = _cluster_via_sklearn_or_fallback(X, durations)
    assert set(labels.tolist()) == {0, 1}
    assert labels[0] == labels[2] != labels[1]
    # The tiny cluster is merged into its nearest neighbour, not dropped.
    assert labels[3] in (0, 1)


def test_runs_from_labels_drops_short_runs():
    meta = [(0, 0.0, 3.0), (1, 1.5, 4.5), (2, 3.0, 6.0), (3, 4.5, 4.8)]
    runs = diarize._runs_from_labels([0, 1, 2, 3], np.array([0, 0, 1, 0]), meta, min_run_sec=1.0)
    # label 1 run is 3.0 s; label 0 reappears for 0.3 s and is dropped
    assert runs == [(0, 0.0, 4.5), (1, 3.0, 6.0)]


def test_merge_speaker_segments_respects_speaker_and_gap():
    windows = [
        {"start": 0.5, "end": 2.0, "speaker": "A", "is_known": True, "confidence": 0.9, "cluster": 0},
        {"start": 2.3, "end": 3.8, "speaker": "A", "is_known": True, "confidence": 0.8, "cluster": 0},
        {"start": 4.0, "end": 5.5, "speaker": "B", "is_known": False, "confidence": 1.0, "cluster": 1},
    ]
    merged = diarize.merge_speaker_segments(windows, max_gap=0.5, padding=0.1, total_duration=6.0)
    assert len(merged) == 2
    assert merged[0]["speaker"] == "A"
    assert merged[0]["start"] == 0.4
    assert merged[0]["end"] == 3.9
    assert merged[0]["confidence"] == 0.85
    assert merged[0]["cluster"] == 0
    assert merged[1]["speaker"] == "B"
    assert merged[1]["start"] == 3.9
    assert merged[1]["end"] == 5.6
    assert merged[1]["cluster"] == 1
    assert merged[1]["is_known"] is False
