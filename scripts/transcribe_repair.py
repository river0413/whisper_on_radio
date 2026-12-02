"""Low-confidence Whisper segment re-decoding and candidate selection."""
from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from transcribe_fsm import RepairGate, repair_skip_reason


@dataclass(frozen=True)
class RepairPolicy:
    threshold: float = -0.16251892949777494
    skip_no_speech: float = 0.85
    min_duration: float = 0.2
    max_duration: float = 20.0
    min_gain: float = 0.02
    padding: float = 0.35
    max_text_ratio: float = 1.5
    min_text_ratio: float = 0.5


@dataclass(frozen=True)
class Attempt:
    name: str
    text: str
    avg_logprob: float | None
    no_speech: float = 0.0
    compression: float = 1.0
    duration: float = 3.0

    @property
    def score(self):
        return self.avg_logprob

    @property
    def no_speech_prob(self):
        return self.no_speech

    @property
    def compression_ratio(self):
        return self.compression


@dataclass(frozen=True)
class NormalizedAttempt:
    text: str
    score: float | None
    no_speech: float
    compression: float


@dataclass
class RepairReport:
    considered: int = 0
    improved: int = 0
    unchanged: int = 0
    skipped_no_speech: int = 0
    skipped_duration: int = 0
    skipped_missing_score: int = 0
    skipped_confident: int = 0
    attempts_run: int = 0
    failed: int = 0
    mean_gain: float = 0.0


def reject_reason(attempt, policy=RepairPolicy(), original_text=None):
    text = (attempt.text or "").strip()
    if not text:
        return "empty_text"
    if attempt.compression is not None and attempt.compression > 2.4:
        return "repetition"
    if attempt.no_speech is not None and attempt.no_speech >= 0.85:
        return "no_speech"
    if attempt.score is None:
        return "missing_score"
    if attempt.duration < policy.min_duration:
        return "text_too_short"
    if attempt.duration > policy.max_duration:
        return "text_too_long"
    if original_text:
        original_length = len(original_text.strip())
        candidate_length = len(text)
        if original_length:
            ratio = candidate_length / original_length
            if ratio < policy.min_text_ratio:
                return "text_much_shorter"
            if ratio > policy.max_text_ratio:
                return "text_much_longer"
    if len(text) < 2:
        return "text_too_short"
    if len(text) > 50:
        return "text_too_long"
    return None


def normalize_attempt(attempt, original_text):
    text = (attempt.text or "").strip()
    original_tail = (original_text or "").rstrip()[-1:]
    original_punctuation = original_tail if original_tail in ("。", "！", "？") else ""
    candidate_punctuation = text[-1:] if text else ""
    if not original_punctuation and candidate_punctuation in ("。", "！", "？"):
        text = text[:-1]
    return NormalizedAttempt(text, attempt.score, attempt.no_speech,
                             attempt.compression)


def select_attempt(original_score, attempts, policy=RepairPolicy()):
    rejected = {}
    candidates = []
    for attempt in attempts:
        reason = reject_reason(attempt, policy)
        if reason:
            rejected[attempt.name] = reason
            continue
        gain = attempt.score - original_score
        if gain < policy.min_gain:
            rejected[attempt.name] = "gain_too_small"
            continue
        candidates.append((gain, attempt))
    if not candidates:
        return None, "no_valid_candidate", rejected
    _, best = max(candidates, key=lambda item: (item[0], item[1].name))
    return best, "selected", rejected


def crop_segment(audio, start, end, path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg")
    command = [
        ffmpeg, "-v", "error", "-y",
        "-ss", f"{start:.3f}", "-i", str(audio),
        "-t", f"{max(0.0, end - start):.3f}",
        "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(path),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def aggregate(name, segments, duration):
    text = "".join(
        getattr(segment, "text", "").strip()
        for segment in segments
    )
    weighted = 0.0
    total = 0.0
    scores = []
    no_speech = []
    compression = []
    for segment in segments:
        seg_duration = max(0.0,
                           float(getattr(segment, "end", 0))
                           - float(getattr(segment, "start", 0)))
        score = getattr(segment, "avg_logprob", None)
        if score is not None:
            weighted += float(score) * seg_duration
            total += seg_duration
        scores.append(getattr(segment, "avg_logprob", None))
        no_speech.append(getattr(segment, "no_speech_prob", 0.0))
        compression.append(getattr(segment, "compression_ratio", 1.0))
    avg_score = weighted / total if total else None
    return Attempt(
        name, text, avg_score,
        max(no_speech, default=0.0),
        max(compression, default=1.0),
        duration,
    )


def repair_segments(model, audio, segments, policy=RepairPolicy(),
                    attempts=1, cropper=crop_segment, progress=True):
    report = RepairReport()
    gains = []
    repaired = list(segments)

    for index, segment in enumerate(repaired):
        skip_reason = repair_skip_reason(segment, RepairGate(
            threshold=policy.threshold,
            skip_no_speech=policy.skip_no_speech,
            min_duration=policy.min_duration,
            max_duration=policy.max_duration,
        ))
        if skip_reason == "no_speech":
            report.skipped_no_speech += 1
            continue
        if skip_reason == "too_short":
            report.skipped_duration += 1
            continue
        if skip_reason == "too_long":
            report.skipped_duration += 1
            continue
        if skip_reason == "missing_score":
            report.skipped_missing_score += 1
            continue
        if skip_reason == "confident":
            report.skipped_confident += 1
            continue
        report.considered += 1

        original_score = float(segment.avg_logprob)
        candidates = []
        for attempt_number in range(1, attempts + 1):
            beam = 5
            crop_dir = Path(audio).parent / ".asr-repair"
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_path = crop_dir / f"{Path(audio).stem}-repair-{index + 1}-{attempt_number}.wav"
            start = max(0.0, float(segment.start) - policy.padding)
            end = float(segment.end) + policy.padding
            if index > 0:
                start = max(start, float(repaired[index - 1].end))
            if index + 1 < len(repaired):
                end = min(end, float(repaired[index + 1].start))
            try:
                cropper(audio, start, end, crop_path)
                options = {
                    "beam_size": beam,
                    "language": "ja",
                    "vad_filter": False,
                    "condition_on_previous_text": False,
                }
                if (attempt_number > 1 and index > 0
                        and getattr(repaired[index - 1], "text", "").strip()):
                    options["initial_prompt"] = repaired[index - 1].text.strip()
                decoded, _ = model.transcribe(str(crop_path), **options)
                report.attempts_run += 1
                attempt_segments = list(decoded)
                duration = max(0.0, sum(
                    float(getattr(item, "end", 0))
                    - float(getattr(item, "start", 0))
                    for item in attempt_segments
                ))
                candidate = aggregate(
                    f"beam{beam}", attempt_segments, duration)
                candidate_text = normalize_attempt(
                    candidate, getattr(segment, "text", "")).text
                candidate = Attempt(
                    candidate.name, candidate_text, candidate.score,
                    candidate.no_speech, candidate.compression,
                    candidate.duration,
                )
                candidates.append(candidate)
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError):
                report.failed += 1

        best, reason, rejected = select_attempt(
            original_score, candidates, policy)
        if best is None:
            original = segments[index]
            setattr(original, "repair", {
                "reason": reason,
                "attempts": [
                    {
                        "name": candidate.name,
                        "text": candidate.text,
                        "score": candidate.score,
                    }
                    for candidate in candidates
                ],
            })
            report.unchanged += 1
            continue

        gain = best.score - original_score
        gains.append(gain)
        report.improved += 1
        repaired[index] = type(segment)(
            start=segment.start,
            end=segment.end,
            text=best.text,
            avg_logprob=best.score,
            no_speech_prob=best.no_speech,
            compression_ratio=best.compression,
            repair={
                "chosen": best.name,
                "reason": "selected",
                "gain": gain,
                "attempts": [
                    {
                        "name": candidate.name,
                        "text": candidate.text,
                        "score": candidate.score,
                    }
                    for candidate in candidates
                ],
            },
        )

    report.mean_gain = sum(gains) / len(gains) if gains else 0.0
    return repaired, report


def print_report(report):
    print(
        "低置信重试: "
        f"考虑 {report.considered}，改进 {report.improved}，"
        f"未改进 {report.unchanged}，解码尝试 {report.attempts_run}"
    )
