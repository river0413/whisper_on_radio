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


def test_cluster_embeddings_separates_distinct_speakers():
    a1 = np.array([1.0, 0.05, 0.0], dtype=np.float32)
    a2 = np.array([0.98, 0.0, 0.02], dtype=np.float32)
    b1 = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    b2 = np.array([0.05, 0.99, 0.0], dtype=np.float32)

    labels = diarize.cluster_embeddings([a1, b1, a2, b2], similarity_threshold=0.7)
    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1]


def test_merge_speaker_segments_respects_speaker_and_gap():
    windows = [
        {"start": 0.5, "end": 2.0, "speaker": "A", "is_known": True, "confidence": 0.9},
        {"start": 2.3, "end": 3.8, "speaker": "A", "is_known": True, "confidence": 0.8},
        {"start": 4.0, "end": 5.5, "speaker": "B", "is_known": False, "confidence": 1.0},
    ]
    merged = diarize.merge_speaker_segments(windows, max_gap=0.5, padding=0.1, total_duration=6.0)
    assert len(merged) == 2
    assert merged[0]["speaker"] == "A"
    assert merged[0]["start"] == 0.4
    assert merged[0]["end"] == 3.9
    assert merged[0]["confidence"] == 0.85
    assert merged[1]["speaker"] == "B"
    assert merged[1]["start"] == 3.9
    assert merged[1]["end"] == 5.6
