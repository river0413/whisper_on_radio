import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import transcribe_repair as repair  # noqa: E402
import transcribe_fsm as fsm  # noqa: E402
from common import parse_srt  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def segment(start, end, text, avg_logprob=-0.2, no_speech_prob=0.0,
            compression_ratio=1.0):
    return SimpleNamespace(
        start=start, end=end, text=text, avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob, compression_ratio=compression_ratio,
    )


def attempt(name, text, score, duration=3.0, no_speech=0.0, compression=1.0):
    return repair.Attempt(name, text, score, no_speech, compression, duration)


def test_selects_only_a_candidate_that_clears_the_gain_margin():
    policy = repair.RepairPolicy(min_gain=0.02)

    best, reason, rejected = repair.select_attempt(
        -0.50, [attempt("beam5", "改善された台詞", -0.20)], policy)

    assert reason == "selected"
    assert best.name == "beam5"
    assert rejected == {}

    best, reason, rejected = repair.select_attempt(
        -0.20, [attempt("beam5", "少しだけ改善", -0.19)], policy)

    assert best is None
    assert reason == "no_valid_candidate"
    assert rejected == {"beam5": "gain_too_small"}


def test_candidate_guards_reject_degenerate_decodes():
    policy = repair.RepairPolicy()

    assert repair.reject_reason(attempt("a", "", -0.1), policy) == "empty_text"
    assert repair.reject_reason(
        attempt("b", "あ" * 20, -0.1, compression=3.0), policy) == "repetition"
    assert repair.reject_reason(
        attempt("c", "歌詞", -0.1, no_speech=0.9), policy) == "no_speech"
    assert repair.reject_reason(
        attempt("d", "短", -0.1, duration=10.0), policy) == "text_too_short"
    assert repair.reject_reason(
        attempt("e", "長" * 60, -0.1, duration=1.0), policy) == "text_too_long"
    assert repair.reject_reason(attempt("f", "通常", None), policy) == "missing_score"


def test_candidate_guards_prevent_winning_by_truncating_text():
    policy = repair.RepairPolicy()

    shorter = attempt("a", "短", -0.1, duration=1.0)
    longer = attempt("b", "長" * 30, -0.1, duration=3.0)

    assert repair.reject_reason(shorter, policy, "元の長い台詞です") == \
        "text_much_shorter"
    assert repair.reject_reason(longer, policy, "元の台詞") == "text_much_longer"


def test_fsm_repair_gate_only_enters_for_repairable_low_confidence():
    assert fsm.REPAIR not in fsm.TERMINAL_STATES
    assert fsm.repair_skip_reason(segment(0, 3, "低", avg_logprob=-0.9)) is None
    assert fsm.repair_skip_reason(segment(0, 3, "高", avg_logprob=-0.1)) == "confident"
    assert fsm.repair_skip_reason(
        segment(0, 3, "歌", avg_logprob=-0.9, no_speech_prob=0.9)) == "no_speech"
    assert fsm.repair_skip_reason(
        segment(0, 0.1, "あ", avg_logprob=-0.9)) == "too_short"
    assert fsm.repair_skip_reason(
        segment(0, 25, "長", avg_logprob=-0.9)) == "too_long"
    assert fsm.repair_skip_reason(
        segment(0, 3, "無", avg_logprob=None)) == "missing_score"


def test_normalize_attempt_keeps_original_punctuation_style():
    with_stop = attempt("a", "台詞です。", -0.1)
    without = attempt("b", "台詞です", -0.1)

    assert repair.normalize_attempt(with_stop, "元の台詞").text == "台詞です"
    assert repair.normalize_attempt(without, "元の台詞。").text == "台詞です"
    assert repair.normalize_attempt(with_stop, "元の台詞。").text == "台詞です。"


def test_repair_crop_is_clipped_to_neighbor_boundaries(tmp_path):
    bounds = []

    def cropper(audio, start, end, path):
        bounds.append((start, end))
        Path(path).write_bytes(b"fake")

    model = _Model("改善された台詞", score=-0.1)
    segments = [
        segment(0.0, 3.0, "前の台詞", avg_logprob=-0.1),
        segment(3.0, 6.0, "誤認識された", avg_logprob=-0.9),
        segment(6.0, 9.0, "後の台詞", avg_logprob=-0.1),
    ]

    repair.repair_segments(model, tmp_path / "a.wav", segments, attempts=1,
                           cropper=cropper, progress=False,
                           policy=repair.RepairPolicy(padding=1.0))

    assert bounds == [(3.0, 6.0)]


def test_aggregate_weights_scores_by_duration():
    result = repair.aggregate("beam5", [
        SimpleNamespace(start=0.0, end=1.0, text="短い",
                        avg_logprob=-1.0, no_speech_prob=0.1,
                        compression_ratio=1.1),
        SimpleNamespace(start=1.0, end=4.0, text="長い台詞",
                        avg_logprob=-0.1, no_speech_prob=0.3,
                        compression_ratio=1.2),
    ], duration=4.0)

    assert result.text == "短い長い台詞"
    assert result.avg_logprob == pytest.approx((-1.0 * 1 + -0.1 * 3) / 4)
    assert result.no_speech_prob == 0.3
    assert result.compression_ratio == 1.2


class _Model:
    def __init__(self, text, score=-0.2, fail=False):
        self.text = text
        self.score = score
        self.fail = fail
        self.calls = []

    def transcribe(self, path, **options):
        self.calls.append(options)
        if self.fail:
            raise RuntimeError("decode failed")
        return [SimpleNamespace(
            start=0.0, end=3.35, text=self.text, avg_logprob=self.score,
            no_speech_prob=0.0, compression_ratio=1.0,
        )], None


def _cropper(audio, start, end, path):
    Path(path).write_bytes(b"fake")


def test_repair_replaces_low_confidence_segment_and_feeds_the_trace(tmp_path):
    m = load("02_transcribe_srt")
    model = _Model("正しい台詞です", score=-0.1)
    segments = [segment(0.0, 3.0, "誤認識された", avg_logprob=-0.9)]

    repaired, report = repair.repair_segments(
        model, tmp_path / "a.wav", segments, attempts=2,
        cropper=_cropper, progress=False)

    assert report.considered == 1
    assert report.improved == 1
    assert report.attempts_run == 2
    assert report.mean_gain == pytest.approx(0.8)
    assert repaired[0].text == "正しい台詞です"
    assert repaired[0].avg_logprob == pytest.approx(-0.1)
    assert repaired[0].repair["chosen"] in {"beam5", "beam8"}
    assert fsm.classify(repaired[0]).low_confidence is False

    trace = tmp_path / "asr.jsonl"
    cues, _ = m._prepare_transcription_segments(repaired, trace_path=trace)
    record = json.loads(trace.read_text(encoding="utf-8").splitlines()[0])
    assert cues[0].text == "正しい台詞です"
    assert record["low_confidence"] is False
    assert record["repair"]["reason"] == "selected"
    assert len(record["repair"]["attempts"]) == 2


def test_repair_keeps_the_original_when_candidates_do_not_beat_it(tmp_path):
    model = _Model("誤認識", score=-0.89)
    segments = [segment(0.0, 3.0, "誤認識", avg_logprob=-0.9)]

    repaired, report = repair.repair_segments(
        model, tmp_path / "a.wav", segments,
        policy=repair.RepairPolicy(min_gain=0.02),
        attempts=1, cropper=_cropper, progress=False)

    assert report.improved == 0
    assert report.unchanged == 1
    assert repaired[0].text == "誤認識"
    assert repaired[0].avg_logprob == pytest.approx(-0.9)
    assert repaired[0].repair["reason"] == "no_valid_candidate"


def test_repair_skips_high_no_speech_and_tiny_segments(tmp_path):
    model = _Model("改善", fail=True)
    segments = [
        segment(0.0, 3.0, "歌", avg_logprob=-0.9, no_speech_prob=0.9),
        segment(3.0, 3.1, "あ", avg_logprob=-0.9),
        segment(4.0, 5.0, "通常", avg_logprob=-0.1),
    ]

    repaired, report = repair.repair_segments(
        model, tmp_path / "a.wav", segments, attempts=2,
        cropper=_cropper, progress=False)

    assert report.skipped_no_speech == 1
    assert report.skipped_duration == 1
    assert report.considered == 0
    assert model.calls == []
    assert [s.text for s in repaired] == ["歌", "あ", "通常"]


def test_repair_keeps_original_when_decoding_fails(tmp_path):
    model = _Model("改善", fail=True)
    segments = [segment(0.0, 3.0, "原稿", avg_logprob=-0.9)]

    repaired, report = repair.repair_segments(
        model, tmp_path / "a.wav", segments, attempts=1,
        cropper=_cropper, progress=False)

    assert report.failed == 1
    assert report.improved == 0
    assert repaired[0].text == "原稿"


def test_repair_uses_previous_text_as_context(tmp_path):
    model = _Model("改善された台詞", score=-0.1)
    segments = [
        segment(0.0, 3.0, "前の台詞", avg_logprob=-0.1),
        segment(3.0, 6.0, "誤認識された", avg_logprob=-0.9),
    ]

    repair.repair_segments(model, tmp_path / "a.wav", segments, attempts=2,
                           cropper=_cropper, progress=False)

    assert model.calls[0]["beam_size"] == 5
    assert "initial_prompt" not in model.calls[0]
    assert model.calls[1]["beam_size"] == 5
    assert model.calls[1]["initial_prompt"] == "前の台詞"
    assert model.calls[0]["condition_on_previous_text"] is False
