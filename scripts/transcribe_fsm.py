"""Segment-level decision state machine for Whisper transcription.

每个 Whisper 片段都经过同一台状态机，最终恰好落入一个终态：

    SANITIZE ──空文本/重复──> DROP_NOISE
        │
        ▼
    SPEECH_GATE ──疑似歌曲──> DROP_MUSIC
        │
        ▼
    MUSIC_JUDGE ──幻觉短语/短句低置信──> DROP_NOISE
        │
        ▼
    CONF_JUDGE ──> ACCEPT（低置信时标记 low_confidence）
        │
        └──低置信且可修复──> REPAIR（外部重解码后重新判定）

     低置信且启用人声分离──> VOCAL_SEPARATION（FFmpeg 切片 + BS-RoFormer）

REPAIR 是过渡状态而不是终态：重试由转录脚本执行，选中的候选会带着新的
avg_logprob 回到 CONF_JUDGE，再落入 ACCEPT；没有合格候选时保留原片段。

默认阈值与抽取前的内联判断完全一致，因此接入本模块不改变输出；
歌曲判定默认关闭，只有显式启用 enable_music 时才会产生 DROP_MUSIC。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

SANITIZE = "SANITIZE"
SPEECH_GATE = "SPEECH_GATE"
MUSIC_JUDGE = "MUSIC_JUDGE"
CONF_JUDGE = "CONF_JUDGE"
REPAIR = "REPAIR"
VOCAL_SEPARATION = "VOCAL_SEPARATION"

ACCEPT = "ACCEPT"
DROP_NOISE = "DROP_NOISE"
DROP_MUSIC = "DROP_MUSIC"
TERMINAL_STATES = frozenset({ACCEPT, DROP_NOISE, DROP_MUSIC})

DEFAULT_HALLUCINATION_PHRASES = (
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "提供",
)
LOW_CONFIDENCE_THRESHOLD = math.log(0.85)


@dataclass(frozen=True)
class Policy:
    max_compression_ratio: float = 2.4
    hallucination_no_speech: float = 0.3
    hallucination_phrases: tuple[str, ...] = DEFAULT_HALLUCINATION_PHRASES
    short_cue_duration: float = 1.0
    short_no_speech: float = 0.6
    short_avg_logprob: float = -1.0
    enable_music: bool = False
    music_score_threshold: float = 0.6
    music_no_speech: float = 0.85
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD
    enable_vocal_separation: bool = False
    vocal_separation_window: float = 300.0


@dataclass(frozen=True)
class SegmentFeatures:
    start: float
    end: float
    text: str
    avg_logprob: float | None
    no_speech_prob: float
    compression_ratio: float
    music_score: float | None = None
    repair: dict | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    features: SegmentFeatures
    short: bool = False
    low_confidence: bool = False

    @property
    def accepted(self) -> bool:
        return self.state == ACCEPT


def _finite(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def extract_features(segment) -> SegmentFeatures:
    return SegmentFeatures(
        start=float(segment.start),
        end=float(segment.end),
        text=(getattr(segment, "text", "") or "").strip(),
        avg_logprob=_finite(getattr(segment, "avg_logprob", None)),
        no_speech_prob=_finite(getattr(segment, "no_speech_prob", None), 0.0),
        compression_ratio=_finite(getattr(segment, "compression_ratio", None), 1.0),
        music_score=_finite(getattr(segment, "music_score", None)),
        repair=getattr(segment, "repair", None),
    )


@dataclass(frozen=True)
class RepairGate:
    """CONF_JUDGE -> REPAIR 的进入条件。"""

    threshold: float = LOW_CONFIDENCE_THRESHOLD
    skip_no_speech: float = 0.85
    min_duration: float = 0.2
    max_duration: float = 20.0


def repair_skip_reason(segment, gate: RepairGate = RepairGate()) -> str | None:
    """Return ``None`` when the segment should enter REPAIR, else why it should not."""
    features = extract_features(segment)
    if features.avg_logprob is None:
        return "missing_score"
    if features.avg_logprob > gate.threshold:
        return "confident"
    if features.no_speech_prob >= gate.skip_no_speech:
        return "no_speech"
    if features.duration < gate.min_duration:
        return "too_short"
    if features.duration > gate.max_duration:
        return "too_long"
    return None


def classify(segment, policy: Policy = Policy()) -> Decision:
    features = extract_features(segment)
    if (features.repair
            and features.repair.get("source") == "bs_roformer"):
        return Decision(VOCAL_SEPARATION, "vocal_separation_complete",
                        features, low_confidence=False)
    if not features.text:
        return _drop(features, DROP_NOISE, "empty_text")

    if features.compression_ratio > policy.max_compression_ratio:
        return _drop(features, DROP_NOISE, "repetition")

    if policy.enable_music and _is_music(features, policy):
        return _drop(features, DROP_MUSIC, "music")

    if (features.no_speech_prob > policy.hallucination_no_speech
            and any(phrase in features.text
                    for phrase in policy.hallucination_phrases)):
        return _drop(features, DROP_NOISE, "hallucination_phrase")

    is_short = features.duration <= policy.short_cue_duration
    if (is_short
            and features.no_speech_prob > policy.short_no_speech
            and features.avg_logprob is not None
            and features.avg_logprob < policy.short_avg_logprob):
        return _drop(features, DROP_NOISE, "short_low_confidence")

    low_confidence = (features.avg_logprob is not None
                      and features.avg_logprob <= policy.low_confidence_threshold)
    if (low_confidence and policy.enable_vocal_separation
            and repair_skip_reason(features) is None):
        return Decision(VOCAL_SEPARATION, "low_confidence_vocal_separation",
                        features, short=is_short, low_confidence=True)
    return Decision(ACCEPT, "accepted", features, short=is_short,
                    low_confidence=low_confidence)


def _is_music(features: SegmentFeatures, policy: Policy) -> bool:
    # 当前只有 Whisper 自带的 no_speech_prob 可用；后续接入音频音乐分类时，
    # 在 segment 上附加 music_score 即可复用同一状态。
    score = features.music_score
    if score is None:
        score = features.no_speech_prob
    return (score >= policy.music_score_threshold
            and features.no_speech_prob >= policy.music_no_speech)


def _drop(features: SegmentFeatures, state: str, reason: str) -> Decision:
    return Decision(state, reason, features)


def trace_record(index: int, decision: Decision) -> dict:
    features = decision.features
    return {
        "index": index,
        "state": decision.state,
        "reason": decision.reason,
        "short": decision.short,
        "low_confidence": decision.low_confidence,
        "start": features.start,
        "end": features.end,
        "text": features.text,
        "avg_logprob": features.avg_logprob,
        "no_speech_prob": features.no_speech_prob,
        "compression_ratio": features.compression_ratio,
        "music_score": features.music_score,
        "repair": features.repair,
    }


def write_trace(records, path) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    Path(path).write_text(
        "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
