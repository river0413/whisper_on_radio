import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from common import format_ts, merge_bilingual, parse_srt, write_srt  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SRT = "1\n00:00:00,000 --> 00:00:01,500\nこんにちは\n\n2\n00:00:02,000 --> 00:00:03,000\nありがとう\n"


def test_roundtrip(tmp_path):
    cues = parse_srt(SRT)
    assert [c.text for c in cues] == ["こんにちは", "ありがとう"]
    bi = merge_bilingual(cues, ["你好", "谢谢"])
    p = tmp_path / "o.srt"
    write_srt(bi, p)
    again = parse_srt(p.read_text(encoding="utf-8"))
    assert again[1].text == "ありがとう\n谢谢"


def test_srt_confidence_metadata_roundtrips_without_becoming_caption_text(tmp_path):
    cue = parse_srt(SRT)[0]
    cue.avg_logprob = -0.754321
    path = tmp_path / "confidence.ja.srt"

    write_srt([cue], path)

    contents = path.read_text(encoding="utf-8")
    assert "こんにちは <-0.754321->" in contents
    parsed = parse_srt(contents)[0]
    assert parsed.text == "こんにちは"
    assert parsed.avg_logprob == pytest.approx(-0.754321)


def test_merge_mismatch():
    with pytest.raises(ValueError):
        merge_bilingual(parse_srt(SRT), ["x"])


def test_format_ts():
    assert format_ts(3661.5) == "01:01:01,500"


def test_lyrics_lrc_reference_rebuilds_timed_cues():
    m = load("04_proofread_srt")
    lrc = (
        "[00:02:27]なんもわからーーーーん！（わから〜〜ん…！） / 啥也不懂！\n"
        "[00:07:39]もう、なんもわからーーーーん！！！！ / 已经什么都不懂！\n"
    )
    lines = m.parse_lrc(lrc)
    source = parse_srt(
        "1\n00:00:02,000 --> 00:00:10,000\n识别错误\n")

    assert len(lines) == 2
    assert lines[0].start == pytest.approx(2.27)
    assert lines[0].japanese.startswith("なんもわから")
    assert lines[0].chinese == "啥也不懂！"

    cues, drafts = m.lyrics_cues(lines, source)
    assert [cue.start for cue in cues] == [
        "00:00:02,270", "00:00:07,390",
    ]
    assert [cue.text for cue in cues] == [
        "なんもわからーーーーん！（わから〜〜ん…！）",
        "もう、なんもわからーーーーん！！！！",
    ]
    assert drafts == ["啥也不懂！", "已经什么都不懂！"]


def test_numbered_parse():
    m = load("03_translate_srt")
    assert m._parse_numbered("1\ta\n2\tb", 2) == ["a", "b"]
    with pytest.raises(ValueError):
        m._parse_numbered("1\ta", 2)


def test_model_format_prompts_use_real_tab_separators():
    translate = load("03_translate_srt")
    proofread = load("04_proofread_srt")
    prompts = (
        translate._TRANSLATION_SYSTEM_PROMPT,
        proofread._PROOFREAD_SYSTEM_PROMPT,
        proofread._TRANSLATION_SYSTEM_PROMPT,
    )
    assert all("\t" in prompt for prompt in prompts)
    assert all("<Tab>" not in prompt for prompt in prompts)


def test_missing_numbered_rows_are_retried_with_context():
    m = load("03_translate_srt")
    calls = []

    def request(numbers):
        calls.append(numbers)
        if len(calls) == 1:
            return "1\t甲\n3\t丙"
        return "2\t乙"

    assert m._complete_numbered(["a", "b", "c"], request, "翻译") == ["甲", "乙", "丙"]
    assert calls == [[1, 2, 3], [2]]


def test_context_groups_keep_neighboring_lines_together():
    m = load("03_translate_srt")
    assert [len(group) for group in m._context_groups(list(range(8)))] == [3, 3, 2]


def test_translation_groups_respect_estimated_input_and_context_budgets():
    m = load("03_translate_srt")
    items = ["甲" * 20] * 8
    _, single_input, single_context = m._translation_request_estimate(
        items[:1], [1], 1, None, m._TRANSLATION_SYSTEM_PROMPT)
    max_input_tokens = single_input + 10
    max_context_tokens = single_context + 10

    groups = m._token_limited_groups(
        items, 1, None, m._TRANSLATION_SYSTEM_PROMPT,
        max_input_tokens, max_context_tokens)

    assert len(groups) > 1
    assert [text for _, group in groups for text in group] == items
    for first_number, group in groups:
        numbers = list(range(first_number, first_number + len(group)))
        _, input_tokens, context_tokens = m._translation_request_estimate(
            group, numbers, first_number, None, m._TRANSLATION_SYSTEM_PROMPT)
        assert input_tokens <= max_input_tokens
        assert context_tokens <= max_context_tokens


def test_translation_groups_reject_single_caption_over_token_budget():
    m = load("03_translate_srt")
    with pytest.raises(ValueError, match="字幕编号 7"):
        m._token_limited_groups(
            ["甲"], 7, None, m._TRANSLATION_SYSTEM_PROMPT,
            max_input_tokens=1, max_context_tokens=100)


def test_ensure_ollama_starts_local_service_when_unavailable(monkeypatch):
    m = load("03_translate_srt")
    calls = []
    launched = []

    class Response:
        def raise_for_status(self):
            pass

    def get(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise m.requests.ConnectionError("offline")
        return Response()

    monkeypatch.setattr(m.requests, "get", get)
    monkeypatch.setattr(m.shutil, "which", lambda command: "ollama.exe")
    monkeypatch.setattr(m.subprocess, "Popen", lambda *args, **kwargs: launched.append(
        (args, kwargs)
    ))
    monkeypatch.setattr(m.time, "sleep", lambda seconds: None)

    m.ensure_ollama("http://127.0.0.1:11434")

    assert calls == [
        "http://127.0.0.1:11434/api/version",
        "http://127.0.0.1:11434/api/version",
    ]
    assert launched[0][0] == (["ollama.exe", "serve"],)
    assert launched[0][1]["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"


def test_ensure_ollama_reports_missing_local_command(monkeypatch):
    m = load("03_translate_srt")
    monkeypatch.setattr(
        m.requests, "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            m.requests.ConnectionError("offline")
        ),
    )
    monkeypatch.setattr(m.shutil, "which", lambda command: None)

    with pytest.raises(RuntimeError, match="找不到 ollama 命令"):
        m.ensure_ollama("http://localhost:11434")


def test_translation_request_contains_only_requested_numbered_rows(monkeypatch):
    m = load("03_translate_srt")
    calls = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "10\t译文\n11\t译文\n12\t译文"}}

    def post(url, json, timeout):
        calls.append(json)
        return Response()

    monkeypatch.setattr(m.requests, "post", post)
    assert m.ollama_translate(["甲", "乙", "丙"], "http://ollama", "model",
                              start_number=10) == [
        "译文", "译文", "译文"
    ]
    messages = calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "10\t甲" in messages[1]["content"]
    assert "11\t乙" in messages[1]["content"]
    assert "12\t丙" in messages[1]["content"]
    assert "将以下内容翻译为简体中文" in messages[1]["content"]
    assert "只输出译文" in messages[0]["content"]
    expected_context = m._translation_request_estimate(
        ["甲", "乙", "丙"], [10, 11, 12], 10, None,
        m._TRANSLATION_SYSTEM_PROMPT)[2]
    assert calls[0]["options"] == {
        "top_k": 20, "top_p": 0.6, "temperature": 0.7,
        "repeat_penalty": 1.05, "num_ctx": expected_context,
    }


def test_ollama_retries_server_errors_with_details(monkeypatch, capsys):
    m = load("03_translate_srt")
    calls = []
    sleeps = []
    response = m.requests.Response()
    response.status_code = 500
    response._content = b'{"error":"runner exited"}'
    response.url = "http://ollama/api/chat"

    def post(*args, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            return response
        success = m.requests.Response()
        success.status_code = 200
        return success

    monkeypatch.setattr(m.requests, "post", post)
    monkeypatch.setattr(m.time, "sleep", sleeps.append)
    assert m._post_ollama(response.url, {}).status_code == 200
    assert len(calls) == 3
    assert sleeps == [2, 4]
    assert "runner exited" in capsys.readouterr().err


def test_ollama_does_not_retry_nontransient_error(monkeypatch):
    m = load("03_translate_srt")
    response = m.requests.Response()
    response.status_code = 400
    response._content = b'{"error":"invalid model"}'
    response.url = "http://ollama/api/chat"
    calls = []
    monkeypatch.setattr(m.requests, "post",
                        lambda *args, **kwargs: calls.append(1) or response)
    with pytest.raises(RuntimeError, match="invalid model"):
        m._post_ollama(response.url, {})
    assert len(calls) == 1


def _json_response(m, status, payload):
    response = m.requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode("utf-8")
    response.url = "http://ollama/api/chat"
    return response


def test_repeat_limit_splits_the_group_and_retries_singletons(monkeypatch, capsys):
    m = load("03_translate_srt")
    calls = []
    repeat_error = _json_response(
        m, 500, {"error": "prediction aborted, token repeat limit reached"})

    def post(url, json, timeout):
        calls.append(json)
        if len(calls) == 1:
            return repeat_error
        requested = [int(value) for value in
                     re.findall(r"^(\d+)\t", json["messages"][1]["content"], re.M)]
        return _json_response(
            m, 200, {"message": {"content": "\n".join(
                f"{number}\t译{number}" for number in requested)}})

    monkeypatch.setattr(m.requests, "post", post)

    assert m.ollama_translate(["甲", "乙"], "http://ollama", "model") == [
        "译1", "译2"]
    assert len(calls) == 3
    assert "拆分为两批重试" in capsys.readouterr().err


def test_single_caption_repeat_limit_raises_repeat_penalty(monkeypatch):
    m = load("03_translate_srt")
    calls = []
    repeat_error = _json_response(
        m, 500, {"error": "prediction aborted, token repeat limit reached"})

    def post(url, json, timeout):
        calls.append(json)
        if len(calls) == 1:
            return repeat_error
        return _json_response(m, 200, {"message": {"content": "1\t译文"}})

    monkeypatch.setattr(m.requests, "post", post)

    assert m.ollama_translate(["甲"], "http://ollama", "model") == ["译文"]
    assert calls[0]["options"]["repeat_penalty"] == pytest.approx(1.05)
    assert calls[1]["options"]["repeat_penalty"] == pytest.approx(1.3)


def test_translation_resumes_completed_batches_and_rejects_changed_input(
        tmp_path, monkeypatch):
    m = load("03_translate_srt")
    source = tmp_path / "resume.ja.srt"
    source.write_text(SRT, encoding="utf-8")
    calls = []
    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.setattr(m, "ensure_ollama", lambda host: None)

    def translate(batch, host, model, **kwargs):
        calls.append(kwargs["start_number"])
        if len(calls) == 2:
            raise RuntimeError("Ollama returned 500")
        return [f"译文{kwargs['start_number']}"]

    monkeypatch.setattr(m, "ollama_translate", translate)
    with pytest.raises(SystemExit):
        m.main([str(source), "--batch-size", "1"])
    checkpoint = tmp_path / "resume.zh.srt.translation-checkpoint.json"
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["translations"] == ["译文1"]
    source.write_text(SRT.replace("ありがとう", "違う"), encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main([str(source), "--batch-size", "1"])
    assert calls == [1, 2]
    source.write_text(SRT, encoding="utf-8")
    m.main([str(source), "--batch-size", "1"])
    assert calls == [1, 2, 2]
    assert [cue.text for cue in parse_srt(
        (tmp_path / "resume.zh.srt").read_text(encoding="utf-8"))] == ["译文1", "译文2"]
    assert not checkpoint.exists()


def test_translation_request_injects_json_terminology(monkeypatch):
    m = load("03_translate_srt")
    payloads = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "1\t节目名"}}

    def post(url, json, timeout):
        payloads.append(json)
        return Response()

    monkeypatch.setattr(m.requests, "post", post)
    assert m.ollama_translate(
        ["番組名"], "http://ollama", "hy-mt", terms={"番組名": "节目名"}
    ) == ["节目名"]
    assert '"番組名":"节目名"' in payloads[0]["messages"][1]["content"]


def test_translation_request_adds_markdown_reference_to_system_prompt(monkeypatch):
    m = load("03_translate_srt")
    payloads = []

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "1\t野中心菜"}}

    def post(url, json, timeout):
        payloads.append(json)
        return Response()

    monkeypatch.setattr(m.requests, "post", post)
    assert m.ollama_translate(
        ["野中ここな"], "http://ollama", "hy-mt",
        reference_text="主持人：野中心菜\n节目：都道府县知识节目",
    ) == ["野中心菜"]
    system_message, user_message = payloads[0]["messages"]
    assert "主持人：野中心菜" in system_message["content"]
    assert "仅用于理解原文" in system_message["content"]
    assert "将以下内容翻译为简体中文" in user_message["content"]
    assert "主持人：野中心菜" not in user_message["content"]


def test_translation_main_loads_markdown_reference(tmp_path, monkeypatch):
    m = load("03_translate_srt")
    source = tmp_path / "a.ja.srt"
    source.write_text(SRT, encoding="utf-8")
    reference = tmp_path / "coconna.md"
    reference.write_text("## 主持人\n野中心菜", encoding="utf-8")
    calls = []

    def translate(batch, host, model, **kwargs):
        calls.append((kwargs["reference_text"], kwargs["num_ctx"]))
        return ["初译"] * len(batch)

    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.setattr(m, "ollama_translate", translate)
    monkeypatch.setattr(m, "ensure_ollama", lambda host: None)
    m.main([str(source), "--reference-file", str(reference), "--num-ctx", "1024"])

    assert calls == [("## 主持人\n野中心菜", 1024)]
    assert (tmp_path / "a.zh.srt").is_file()


def test_translation_main_rejects_empty_markdown_reference(tmp_path, monkeypatch):
    m = load("03_translate_srt")
    source = tmp_path / "a.ja.srt"
    source.write_text(SRT, encoding="utf-8")
    reference = tmp_path / "empty.md"
    reference.write_text(" \n", encoding="utf-8")
    monkeypatch.setattr(m, "load_env", lambda: None)

    with pytest.raises(SystemExit):
        m.main([str(source), "--reference-file", str(reference)])


def test_translation_main_rejects_context_limit_at_or_above_2048(monkeypatch):
    m = load("03_translate_srt")
    monkeypatch.setattr(m, "load_env", lambda: None)

    with pytest.raises(SystemExit):
        m.main(["unused.srt", "--num-ctx", "2048"])


def test_transcription_fragments_merge_into_sentences():
    m = load("02_transcribe_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:01,000\n今日は\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\nいい天気です。\n\n"
        "3\n00:00:02,200 --> 00:00:03,000\nまた明日\n\n"
        "4\n00:00:04,500 --> 00:00:05,000\n会いましょう。\n"
    )
    merged = m._merge_sentence_cues(cues)
    assert [cue.text for cue in merged] == ["今日はいい天気です。", "また明日", "会いましょう。"]
    assert merged[0].start == "00:00:00,000"
    assert merged[0].end == "00:00:02,000"


def _transcription_segment(start, end, text, no_speech_prob=0.1,
                           avg_logprob=-0.2, compression_ratio=1.0):
    return SimpleNamespace(
        start=start,
        end=end,
        text=text,
        no_speech_prob=no_speech_prob,
        avg_logprob=avg_logprob,
        compression_ratio=compression_ratio,
    )


def test_transcription_cleanup_filters_only_suspicious_segments():
    m = load("02_transcribe_srt")
    segments = [
        _transcription_segment(0, 1.2, "ご視聴ありがとうございました",
                               no_speech_prob=0.31),
        _transcription_segment(2, 3.2, "ご視聴ありがとうございました",
                               no_speech_prob=0.3),
        _transcription_segment(4, 5.2, "繰り返し", compression_ratio=2.41),
        _transcription_segment(6, 7.2, "通常の台詞", compression_ratio=2.4),
    ]

    cues, short_indices = m._prepare_transcription_segments(segments)

    assert [cue.text for cue in cues] == [
        "ご視聴ありがとうございました", "通常の台詞"
    ]
    assert short_indices == set()


def test_short_transcription_requires_both_low_confidence_signals_to_drop():
    m = load("02_transcribe_srt")
    segments = [
        _transcription_segment(0, 0.8, "疑似字幕", no_speech_prob=0.61,
                               avg_logprob=-1.01),
        _transcription_segment(1, 1.8, "信号一つだけ", no_speech_prob=0.61,
                               avg_logprob=-0.99),
        _transcription_segment(2, 2.8, "信号一つだけ", no_speech_prob=0.6,
                               avg_logprob=-1.01),
        _transcription_segment(3, 4.0, "境界の台詞", no_speech_prob=0.61,
                               avg_logprob=-1.0),
    ]

    cues, short_indices = m._prepare_transcription_segments(segments)

    assert [cue.text for cue in cues] == [
        "信号一つだけ", "信号一つだけ", "境界の台詞"
    ]
    assert short_indices == {1, 2, 3}


def test_short_transcription_duration_boundary_is_one_second():
    m = load("02_transcribe_srt")
    cues, short_indices = m._prepare_transcription_segments([
        _transcription_segment(0, 1.0, "短い"),
        _transcription_segment(2, 3.001, "少し長い"),
    ])

    assert [cue.text for cue in cues] == ["短い", "少し長い"]
    assert short_indices == {1}


def test_fsm_gives_every_segment_one_terminal_state():
    fsm = load("transcribe_fsm")
    segments = [
        _transcription_segment(0, 1.0, ""),
        _transcription_segment(1.0, 2.0, "あ" * 10, compression_ratio=3.0),
        _transcription_segment(2.0, 3.0, "提供です", no_speech_prob=0.5),
        _transcription_segment(3.0, 3.5, "短い", no_speech_prob=0.7,
                               avg_logprob=-2.0),
        _transcription_segment(4.0, 6.0, "通常の台詞"),
    ]

    decisions = [fsm.classify(segment) for segment in segments]

    assert [decision.state for decision in decisions] == [
        fsm.DROP_NOISE, fsm.DROP_NOISE, fsm.DROP_NOISE,
        fsm.DROP_NOISE, fsm.ACCEPT,
    ]
    assert all(decision.state in fsm.TERMINAL_STATES for decision in decisions)
    assert all(decision.reason for decision in decisions)
    assert [decision.reason for decision in decisions] == [
        "empty_text", "repetition", "hallucination_phrase",
        "short_low_confidence", "accepted",
    ]


def test_fsm_flags_low_confidence_without_dropping_the_cue():
    fsm = load("transcribe_fsm")
    decision = fsm.classify(
        _transcription_segment(0, 3.0, "低置信度", avg_logprob=math.log(0.85)))

    assert decision.state == fsm.ACCEPT
    assert decision.low_confidence is True


def test_fsm_music_state_is_opt_in_and_keeps_default_output_unchanged():
    fsm = load("transcribe_fsm")
    song = _transcription_segment(0, 10.0, "歌詞のような文", no_speech_prob=0.9)

    assert fsm.classify(song).state == fsm.ACCEPT
    dropped = fsm.classify(song, fsm.Policy(enable_music=True))
    assert dropped.state == fsm.DROP_MUSIC
    assert dropped.reason == "music"


def test_transcription_trace_records_dropped_and_accepted_segments(tmp_path):
    m = load("02_transcribe_srt")
    trace = tmp_path / "asr.jsonl"

    cues, _ = m._prepare_transcription_segments(
        [
            _transcription_segment(0, 1.0, "あ" * 10, compression_ratio=3.0),
            _transcription_segment(1.0, 3.0, "通常の台詞"),
        ],
        trace_path=trace,
    )

    records = [json.loads(line) for line in
               trace.read_text(encoding="utf-8").splitlines()]
    assert [cue.text for cue in cues] == ["通常の台詞"]
    assert [(r["state"], r["reason"]) for r in records] == [
        ("DROP_NOISE", "repetition"), ("ACCEPT", "accepted"),
    ]
    assert records[1]["text"] == "通常の台詞"


def test_whisper_main_drops_music_when_enabled(monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            return [
                _transcription_segment(0.0, 10.0, "歌詞のような文",
                                       no_speech_prob=0.9),
                _transcription_segment(10.0, 12.0, "通常の台詞"),
            ], SimpleNamespace(duration=12.0)

    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.delenv("WHISPER_DROP_MUSIC", raising=False)
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setattr(
        m, "_load_qwen_backend",
        lambda: pytest.fail("music test must not load the Qwen backend"),
    )

    m.main([str(audio), "--drop-music", "--no-qwen-assist"])

    output = parse_srt((tmp_path / "input.ja.srt").read_text(encoding="utf-8"))
    assert [cue.text for cue in output] == ["通常の台詞"]


def test_short_transcription_merges_with_neighbors_on_both_sides():
    m = load("02_transcribe_srt")
    cues, short_indices = m._prepare_transcription_segments([
        _transcription_segment(0, 1.5, "前の文"),
        _transcription_segment(1.6, 1.9, "短い応答"),
        _transcription_segment(2.1, 4.5, "後ろの文。"),
    ])

    merged = m._merge_sentence_cues(
        cues, short_cue_indices=short_indices)

    assert [cue.text for cue in merged] == ["前の文短い応答後ろの文。"]
    assert (merged[0].start, merged[0].end) == (
        "00:00:00,000", "00:00:04,500"
    )


def test_transcription_merging_keeps_worst_whisper_score():
    m = load("02_transcribe_srt")
    cues, short_indices = m._prepare_transcription_segments([
        _transcription_segment(0, 1.5, "前の文", avg_logprob=-0.2),
        _transcription_segment(1.6, 2.5, "低置信度", avg_logprob=-0.9),
        _transcription_segment(2.6, 4.5, "后面的文。", avg_logprob=-0.4),
    ])

    merged = m._merge_sentence_cues(cues, short_cue_indices=short_indices)

    assert len(merged) == 1
    assert merged[0].avg_logprob == pytest.approx(-0.9)


def test_short_transcription_does_not_merge_across_long_gap_or_sentence_end():
    m = load("02_transcribe_srt")
    cues, short_indices = m._prepare_transcription_segments([
        _transcription_segment(0, 1.5, "ここで終わり。"),
        _transcription_segment(1.6, 1.9, "短い応答"),
        _transcription_segment(2.3, 3.0, "離れた文"),
    ])

    merged = m._merge_sentence_cues(
        cues, short_cue_indices=short_indices)

    assert [cue.text for cue in merged] == [
        "ここで終わり。", "短い応答", "離れた文"
    ]


def test_short_transcription_merging_keeps_five_second_limit():
    m = load("02_transcribe_srt")
    cues, short_indices = m._prepare_transcription_segments([
        _transcription_segment(0, 2.5, "前の長句"),
        _transcription_segment(2.6, 2.8, "短い応答"),
        _transcription_segment(3.0, 5.4, "後ろの長句"),
    ])

    merged = m._merge_sentence_cues(
        cues, short_cue_indices=short_indices)

    assert [cue.text for cue in merged] == ["前の長句短い応答", "後ろの長句"]
    assert all(
        m._timestamp_seconds(cue.end) - m._timestamp_seconds(cue.start) <= 5
        for cue in merged
    )


def test_transcription_fails_if_cleanup_removes_every_segment(monkeypatch, tmp_path,
                                                              capsys):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            segment = _transcription_segment(
                0, 0.5, "疑似字幕", no_speech_prob=0.7,
                avg_logprob=-1.2)
            return [segment], SimpleNamespace(duration=1.0)

    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=WhisperModel))

    with pytest.raises(SystemExit) as exc:
        m.main([str(audio)])

    assert exc.value.code == 1
    assert "清洗后没有可输出的字幕" in capsys.readouterr().err


def test_transcription_short_trial_limits_whisper_and_writes_logprob_metadata(
        monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()
    options_seen = []

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, path, **kwargs):
            options_seen.append(kwargs)
            return [
                _transcription_segment(0, 1.2, "試験の字幕", avg_logprob=-0.82)
            ], SimpleNamespace(duration=900.0)

    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=WhisperModel))

    m.main([str(audio), "--max-duration", "300"])

    assert options_seen[0]["clip_timestamps"] == [0, 300.0]
    assert options_seen[0]["log_progress"] is False
    output = (tmp_path / "input.ja.srt").read_text(encoding="utf-8")
    assert "試験の字幕 <-0.82->" in output
    parsed = parse_srt(output)[0]
    assert parsed.text == "試験の字幕"
    assert parsed.avg_logprob == pytest.approx(-0.82)


def test_qwen_transcription_uses_forced_aligner_and_writes_compatible_srt(
        monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()
    model_options = []
    calls = []

    class FakeModel:
        def transcribe(self, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(time_stamps=[
                SimpleNamespace(text="こんにちは", start_time=0.1, end_time=0.8),
                SimpleNamespace(text="。", start_time=0.8, end_time=1.0),
            ])]

    class FakeQwen:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            model_options.append((args, kwargs))
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        ),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr",
                        SimpleNamespace(Qwen3ASRModel=FakeQwen))
    qwen = m._load_qwen_backend()
    monkeypatch.setattr(qwen.shutil, "which", lambda command: command)
    monkeypatch.setattr(
        qwen.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="5.0"),
    )

    m.main([str(audio), "--backend", "qwen3", "--initial-prompt", "番組名"])

    assert model_options[0][0] == ("Qwen/Qwen3-ASR-0.6B",)
    assert model_options[0][1]["forced_aligner"] == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert calls[0]["language"] == "Japanese"
    assert calls[0]["return_time_stamps"] is True
    assert calls[0]["context"] == "番組名"
    output = (tmp_path / "input.ja.srt").read_text(encoding="utf-8")
    parsed = parse_srt(output)
    assert len(parsed) == 1
    assert parsed[0].text == "こんにちは。"
    assert parsed[0].avg_logprob is None


def test_qwen_transcription_splits_long_audio_and_removes_overlap_duplicates(
        monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()
    transcribed_paths = []

    class FakeModel:
        def transcribe(self, **kwargs):
            path = Path(kwargs["audio"])
            transcribed_paths.append(path)
            if len(transcribed_paths) == 1:
                stamps = [
                    SimpleNamespace(text="前段", start_time=238.0, end_time=239.5),
                ]
            else:
                stamps = [
                    SimpleNamespace(text="重复", start_time=0.2, end_time=0.8),
                    SimpleNamespace(text="后段", start_time=1.2, end_time=2.0),
                ]
            return [SimpleNamespace(time_stamps=stamps)]

    class FakeQwen:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        ),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr",
                        SimpleNamespace(Qwen3ASRModel=FakeQwen))
    qwen = m._load_qwen_backend()
    monkeypatch.setattr(qwen.shutil, "which", lambda command: command)

    def fake_run(command, **kwargs):
        if command[0] == "ffprobe":
            return SimpleNamespace(stdout="241")
        Path(command[-1]).touch()
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(qwen.subprocess, "run", fake_run)

    cues = m._transcribe_qwen(SimpleNamespace(
        device="auto",
        qwen_dtype="auto",
        qwen_asr_model="asr",
        qwen_aligner_model="aligner",
        qwen_max_new_tokens=2048,
        max_duration=None,
        initial_prompt="",
        hotwords="",
        sentence_gap=0,
    ), audio)

    assert len(transcribed_paths) == 2
    assert [cue.text for cue in cues] == ["后段"]
    assert cues[0].start == "00:03:59,200"


def test_qwen_assist_replaces_only_segments_at_equivalent_85_percent(
        monkeypatch, tmp_path):
    qwen = load("021_qwenasr")
    audio = tmp_path / "input.wav"
    audio.touch()
    calls = []

    class FakeModel:
        def transcribe(self, **kwargs):
            calls.append(kwargs)
            return [SimpleNamespace(
                text="Qwen 修正",
                time_stamps=[
                    SimpleNamespace(text="Qwen", start_time=0.4, end_time=0.7),
                    SimpleNamespace(text="修正", start_time=0.7, end_time=1.0),
                ],
            )]

    class FakeQwen:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        ),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr",
                        SimpleNamespace(Qwen3ASRModel=FakeQwen))
    monkeypatch.setattr(qwen.shutil, "which", lambda command: command)
    monkeypatch.setattr(
        qwen.subprocess, "run",
        lambda command, **kwargs: Path(command[-1]).touch(),
    )
    segments = [
        _transcription_segment(1.0, 2.0, "Whisper低置信", avg_logprob=math.log(0.85)),
        _transcription_segment(2.1, 3.0, "Whisper高置信", avg_logprob=math.log(0.851)),
    ]
    args = SimpleNamespace(
        device="auto",
        qwen_dtype="auto",
        qwen_asr_model="asr",
        qwen_aligner_model="aligner",
        qwen_max_new_tokens=2048,
        initial_prompt="节目名",
        hotwords="主持人",
    )

    updated = qwen.assist_low_confidence(
        args, audio, segments, threshold=math.log(0.85))

    assert len(calls) == 1
    assert calls[0]["language"] == "Japanese"
    assert calls[0]["return_time_stamps"] is True
    assert "节目名" in calls[0]["context"]
    assert [segment.text for segment in updated] == ["Qwen 修正", "Whisper高置信"]
    assert (updated[0].start, updated[0].end) == (1.0, 2.0)
    assert updated[0].avg_logprob == pytest.approx(math.log(0.85))
    assert updated[-1] is segments[1]


def test_qwen_assist_warns_and_keeps_whisper_if_inference_fails(
        monkeypatch, tmp_path, capsys):
    qwen = load("021_qwenasr")
    audio = tmp_path / "input.wav"
    audio.touch()
    segment = _transcription_segment(
        1.0, 2.0, "Whisper原文", avg_logprob=math.log(0.85))

    class FakeModel:
        def transcribe(self, **kwargs):
            raise RuntimeError("model unavailable")

    class FakeQwen:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        ),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr",
                        SimpleNamespace(Qwen3ASRModel=FakeQwen))
    monkeypatch.setattr(qwen.shutil, "which", lambda command: command)
    monkeypatch.setattr(
        qwen.subprocess, "run",
        lambda command, **kwargs: Path(command[-1]).touch(),
    )

    result = qwen.assist_low_confidence(
        SimpleNamespace(
            device="auto",
            qwen_dtype="auto",
            qwen_asr_model="asr",
            qwen_aligner_model="aligner",
            qwen_max_new_tokens=2048,
            initial_prompt="",
            hotwords="",
        ),
        audio,
        [segment],
        threshold=math.log(0.85),
    )

    assert result == [segment]
    error = capsys.readouterr().err
    assert "警告" in error
    assert "保留 Whisper 原文" in error


def _prepare_run_all_workspace(tmp_path):
    root = SCRIPTS.parent
    shutil.copyfile(root / "run_all.ps1", tmp_path / "run_all.ps1")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = (
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "p = Path(__file__).parent.parent / 'calls.jsonl'\n"
        "with p.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps([Path(__file__).name, sys.executable, "
        "os.getenv('HF_HUB_OFFLINE'), sys.argv[1:]]) + '\\n')\n"
        "if Path(__file__).name.startswith('01_'): print('audio.wav')\n"
        "if Path(__file__).name.startswith('02_'): print('audio.ja.srt')\n"
        "if Path(__file__).name.startswith('03_'): print('audio.zh.srt')\n"
    )
    for name in ("01_get_audio.py", "02_transcribe_srt.py",
                 "03_translate_srt.py", "04_proofread_srt.py"):
        (scripts / name).write_text(script, encoding="utf-8")
    return tmp_path / "run_all.ps1"


@pytest.mark.parametrize("backend", ["whisper", "qwen3"])
def test_run_all_routes_python_and_offline_settings(tmp_path, backend):
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell is required")
    script = _prepare_run_all_workspace(tmp_path)
    result = subprocess.run(
        [powershell, "-NoProfile", "-File", str(script),
         "-Audio", "input.wav", "-AsrBackend", backend, "-MainPython",
         sys.executable, "-QwenPython", sys.executable, "-OfflineQwen"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in
             (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 4
    assert calls[1][2] == "1"
    assert calls[1][3] == ["audio.wav", "--backend", backend]
    assert calls[2][2] is None
    assert all(Path(call[1]).resolve() == Path(sys.executable).resolve()
               for call in calls)


def test_run_all_reads_python_paths_from_dotenv(tmp_path):
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell is required")
    script = _prepare_run_all_workspace(tmp_path)
    (tmp_path / ".env").write_text(
        "MAIN_PYTHON=main-python.exe\nQWEN_PYTHON=qwen-python.exe\n",
        encoding="utf-8")
    # load_env() from earlier tests can leak the project values into os.environ,
    # and environment variables intentionally outrank .env.
    env = {key: value for key, value in os.environ.items()
           if key not in ("MAIN_PYTHON", "QWEN_PYTHON")}
    missing = subprocess.run(
        [powershell, "-NoProfile", "-File", str(script), "-Audio", "input.wav"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env)
    assert missing.returncode != 0
    assert "main-python.exe" in (missing.stdout + missing.stderr)
    missing = subprocess.run(
        [powershell, "-NoProfile", "-File", str(script), "-Audio", "input.wav",
         "-AsrBackend", "qwen3", "-MainPython", sys.executable],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env)
    assert missing.returncode != 0
    assert "qwen-python.exe" in (missing.stdout + missing.stderr)


def test_whisper_mode_defaults_to_qwen_assist_at_equivalent_85_percent(
        monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()
    qwen_calls = []

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            return [
                _transcription_segment(0.0, 1.2, "Whisper低置信。",
                                       avg_logprob=math.log(0.85)),
                _transcription_segment(1.3, 2.5, "Whisper高置信",
                                       avg_logprob=math.log(0.851)),
            ], SimpleNamespace(duration=3.0)

    class QwenModel:
        def transcribe(self, **kwargs):
            qwen_calls.append(kwargs)
            return [SimpleNamespace(
                text="Qwen修正。",
                time_stamps=[
                    SimpleNamespace(text="Qwen修正", start_time=0.2, end_time=0.9),
                ],
            )]

    class FakeQwen:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return QwenModel()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
        ),
        bfloat16="bfloat16",
        float16="float16",
        float32="float32",
    )
    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.delenv("QWEN3_LOW_CONF_ASSIST", raising=False)
    monkeypatch.delenv("WHISPER_CONFIDENCE_THRESHOLD", raising=False)
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr",
                        SimpleNamespace(Qwen3ASRModel=FakeQwen))
    qwen = m._load_qwen_backend()
    monkeypatch.setattr(qwen.shutil, "which", lambda command: command)
    monkeypatch.setattr(
        qwen.subprocess, "run",
        lambda command, **kwargs: Path(command[-1]).touch(),
    )

    m.main([str(audio)])

    output = parse_srt((tmp_path / "input.ja.srt").read_text(encoding="utf-8"))
    assert len(qwen_calls) == 1
    assert [cue.text for cue in output] == ["Qwen修正。", "Whisper高置信"]
    assert output[0].avg_logprob == pytest.approx(math.log(0.85))


def test_no_qwen_assist_flag_keeps_low_confidence_whisper_segment(
        monkeypatch, tmp_path):
    m = load("02_transcribe_srt")
    audio = tmp_path / "input.wav"
    audio.touch()

    class WhisperModel:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, *args, **kwargs):
            return [
                _transcription_segment(0.0, 1.2, "Whisper原文",
                                       avg_logprob=math.log(0.85)),
            ], SimpleNamespace(duration=1.5)

    monkeypatch.setattr(m, "load_env", lambda: None)
    monkeypatch.setitem(sys.modules, "faster_whisper",
                        SimpleNamespace(WhisperModel=WhisperModel))
    monkeypatch.setattr(
        m, "_load_qwen_backend",
        lambda: pytest.fail("disabled Qwen assist must not load backend"),
    )

    m.main([str(audio), "--no-qwen-assist"])

    output = parse_srt((tmp_path / "input.ja.srt").read_text(encoding="utf-8"))
    assert [cue.text for cue in output] == ["Whisper原文"]
    assert output[0].avg_logprob == pytest.approx(math.log(0.85))


def test_embedded_pdf_extractor_saves_raster_and_vector_images(tmp_path):
    try:
        import pymupdf as fitz
    except ImportError:
        fitz = pytest.importorskip("fitz")

    script = (Path(__file__).resolve().parent.parent /
              "translate_pdf_hy_mt2.ps1").read_text(encoding="utf-8-sig")
    match = re.search(r"\$extractor = @'\r?\n(.*?)\r?\n'@", script, re.S)
    assert match
    namespace = {"__name__": "embedded_pdf_extractor"}
    exec(compile(match.group(1), "embedded_pdf_extractor.py", "exec"), namespace)

    pdf_path = tmp_path / "input.pdf"
    image_path = tmp_path / "images"
    json_path = tmp_path / "result.json"
    document = fitz.open()
    page = document.new_page()
    paragraph = ("A research paper contains text and figures. " * 8)
    page.insert_textbox(fitz.Rect(20, 20, 300, 180), paragraph, fontsize=11)

    image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 24, 24), False)
    image.clear_with(180)
    page.insert_image(fitz.Rect(350, 40, 430, 120), stream=image.tobytes("png"))

    page.draw_rect(fitz.Rect(80, 260, 240, 370), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(90, 350), fitz.Point(230, 280), color=(1, 0, 0))
    page.draw_line(fitz.Point(90, 330), fitz.Point(230, 310), color=(0, 0, 1))
    document.save(pdf_path)
    document.close()

    original_argv = sys.argv
    try:
        sys.argv = [
            "embedded_pdf_extractor.py", str(pdf_path), str(json_path),
            "1800", str(image_path),
        ]
        namespace["main"]()
    finally:
        sys.argv = original_argv

    result = __import__("json").loads(json_path.read_text(encoding="utf-8"))
    assert {image["kind"] for image in result["images"]} == {"raster", "vector"}
    assert all((image_path / image["file"]).is_file() for image in result["images"])
    assert all("bbox" in unit for unit in result["units"])


def test_transcription_cues_are_split_at_five_seconds():
    m = load("02_transcribe_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:12,000\nABCDEFGHIJKL <-0.8->\n"
    )
    split = m._merge_sentence_cues(cues)
    assert [cue.text for cue in split] == ["ABCDE", "FGHIJ", "KL"]
    assert [cue.avg_logprob for cue in split] == [-0.8, -0.8, -0.8]
    assert [(cue.start, cue.end) for cue in split] == [
        ("00:00:00,000", "00:00:05,000"),
        ("00:00:05,000", "00:00:10,000"),
        ("00:00:10,000", "00:00:12,000"),
    ]


def test_sentence_merge_does_not_exceed_five_seconds():
    m = load("02_transcribe_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:03,000\n今日は\n\n"
        "2\n00:00:03,100 --> 00:00:06,000\nいい天気\n"
    )
    merged = m._merge_sentence_cues(cues)
    assert [cue.text for cue in merged] == ["今日は", "いい天気"]
    assert all(
        m._timestamp_seconds(cue.end) - m._timestamp_seconds(cue.start) <= 5
        for cue in merged
    )


def test_short_adjacent_cues_merge_and_keep_time_range():
    m = load("04_proofread_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:00,500\nうん\n\n"
        "2\n00:00:00,700 --> 00:00:01,200\nそう\n\n"
        "3\n00:00:01,300 --> 00:00:01,800\nはい\n"
    )
    merged = m._merge_short_cues(cues, ["嗯", "是", "好"])
    assert len(merged) == 1
    assert merged[0].start == "00:00:00,000"
    assert merged[0].end == "00:00:01,800"
    assert merged[0].text == "うん / そう / はい\n嗯 / 是 / 好"


def test_short_cues_do_not_merge_across_large_gap():
    m = load("04_proofread_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:00,500\nうん\n\n"
        "2\n00:00:02,000 --> 00:00:02,500\nそう\n"
    )
    assert len(m._merge_short_cues(cues, ["嗯", "是"])) == 2


def test_missing_key_fails(tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(m, "load_env", lambda: None)
    f = tmp_path / "a.ja.srt"
    f.write_text(SRT, encoding="utf-8")
    with pytest.raises(SystemExit):
        m.main([str(f)])


def test_translate_writes_chinese_srt(tmp_path, monkeypatch):
    m = load("03_translate_srt")
    monkeypatch.setattr(m, "ollama_translate", lambda b, h, mo, **kwargs: ["初"] * len(b))
    f = tmp_path / "a.ja.srt"
    f.write_text(SRT, encoding="utf-8")
    m.main([str(f)])
    out = parse_srt((tmp_path / "a.zh.srt").read_text(encoding="utf-8"))
    assert [c.text for c in out] == ["初", "初"]
    assert out[1].start == "00:00:02,000"


def test_local_translation_does_not_receive_confidence_suffix(tmp_path, monkeypatch):
    m = load("03_translate_srt")
    source = tmp_path / "confidence.ja.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは <-0.8->\n",
        encoding="utf-8",
    )
    sent = []
    monkeypatch.setattr(
        m, "ollama_translate",
        lambda batch, *args, **kwargs: sent.extend(batch) or ["你好"],
    )

    m.main([str(source)])

    assert sent == ["こんにちは"]
    translated = parse_srt(
        (tmp_path / "confidence.zh.srt").read_text(encoding="utf-8")
    )[0]
    assert translated.text == "你好"
    assert translated.avg_logprob == pytest.approx(-0.8)


def test_quality_gate_marks_suspect_and_hard_translation_rows():
    m = load("04_proofread_srt")
    flags = m._quality_gate(
        [
            "こんにちは",
            "これはそれ",
            "彼は2025年です",
            "何ですか",
            "何ですか",
        ],
        [
            "你好啊好吗",
            "这是那个",
            "他是2024年了",
            "嗯，好的",
            "嗯，没错",
        ],
    )

    assert flags == {2: "hard", 3: "suspect", 4: "suspect", 5: "suspect"}


def test_quality_gate_detects_missing_glossary_translation():
    m = load("04_proofread_srt")
    flags = m._quality_gate(
        ["番組名について話します", "番組名について話します"],
        ["节目名称的话题", "节目的话题"],
        {"番組名": "节目名称"},
    )
    assert flags == {2: "suspect"}


def test_quality_gate_marks_low_confidence_and_keeps_hard_priority():
    m = load("04_proofread_srt")

    flags = m._quality_gate(
        ["普通日文", "これはそれ"],
        ["普通翻译", "这是那个"],
        confidence_scores=[-0.75, -0.9],
    )

    assert flags == {1: "suspect", 2: "hard"}


def test_default_confidence_gate_uses_85_percent_threshold():
    m = load("04_proofread_srt")
    assert m.DEFAULT_CONFIDENCE_THRESHOLD == pytest.approx(math.log(0.85))
    assert m._quality_gate(
        ["普通日文", "普通日文"],
        ["普通中文", "普通中文"],
        confidence_scores=[-0.2, -0.15],
    ) == {1: "suspect"}


def test_deepseek_refinement_includes_only_target_pairs_and_adjacent_japanese_context(
        monkeypatch):
    m = load("04_proofread_srt")
    calls = []

    def request(system_prompt, user_prompt, base_url, key, model, thinking,
                max_tokens, token_usage):
        calls.append((user_prompt, model, thinking))
        return "2\t精修一"

    monkeypatch.setattr(m, "_deepseek_request", request)
    result = m.deepseek_refine(
        ["相邻句一", "待润色原文", "相邻句三"],
        ["上下文译文一", "待润色初译", "上下文译文三"],
        [2], "url", "key", "deepseek-chat", max_lines=1,
        thinking="disabled",
    )

    assert result == {2: "精修一"}
    assert len(calls) == 1
    assert all(model == "deepseek-chat" and thinking == "disabled"
               for _, model, thinking in calls)
    prompt = calls[0][0]
    assert "2\t待润色原文\t待润色初译" in prompt
    assert "相邻日文上下文（仅供理解，不要翻译或输出）" in prompt
    assert "1\t相邻句一" in prompt
    assert "3\t相邻句三" in prompt
    assert "上下文译文一" not in prompt
    assert "上下文译文三" not in prompt


def test_deepseek_refinement_receives_confidence_as_separate_metadata(monkeypatch):
    m = load("04_proofread_srt")
    calls = []

    def request(system_prompt, user_prompt, base_url, key, model, thinking,
                max_tokens, token_usage):
        calls.append(user_prompt)
        return "1\t精修"

    monkeypatch.setattr(m, "_deepseek_request", request)
    m.deepseek_refine(
        ["原文"], ["初译"], [1], "url", "key", "model",
        romaji_batch=["genbun"], confidence_scores=[-0.75],
    )

    assert "原文\tgenbun\t初译\t47.2%" in calls[0]
    assert "<-0.75->" not in calls[0]


def test_final_output_marks_low_confidence_but_not_raw_logprob(tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    source = tmp_path / "marked.ja.srt"
    source.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n普通日文 <-0.75->\n",
        encoding="utf-8",
    )
    zh = tmp_path / "marked.zh.srt"
    zh.write_text(
        "1\n00:00:00,000 --> 00:00:01,000\n普通翻译\n",
        encoding="utf-8",
    )
    requests = []

    def refine(ja, drafts, numbers, *args):
        requests.append((ja, numbers))
        return {number: "精修译文" for number in numbers}

    monkeypatch.setattr(m, "deepseek_refine", refine)
    m.main([
        str(source), "--zh-srt", str(zh), "--suspects-only",
        "--no-merge-short", "--no-token-usage",
    ])

    output_text = (tmp_path / "marked.zh-ja.srt").read_text(encoding="utf-8")
    assert requests == [(["普通日文"], [1])]
    assert "【low conf：47.2%（概率近似）】" in output_text
    assert "<-0.75->" not in output_text
    # The romaji review copy is always written alongside the bilingual output;
    # it carries the same cues as three lines (ja / romaji / zh) without the
    # low-confidence marker, which is added to the final output only.
    review_text = (tmp_path / "marked.zh-ja-romaji.srt").read_text(encoding="utf-8")
    assert parse_srt(review_text)[0].text == "普通日文\nfutsuu nichibun\n精修译文"
    assert parse_srt(output_text)[0].text == (
        "普通日文【low conf：47.2%（概率近似）】\n精修译文"
    )


def test_final_subtitle_wraps_long_lines_at_label_and_punctuation():
    m = load("04_proofread_srt")
    punctuation_line = "甲" * 43 + "、" + "乙" * 20
    label = "【low conf：79.8%（概率近似）】"
    confidence_line = "甲" * 35 + "、" + "乙" * 10 + label

    wrapped = m._wrap_long_line(punctuation_line)
    wrapped_with_label = m._wrap_long_line(confidence_line)

    assert wrapped == ["甲" * 43 + "、", "乙" * 20]
    assert wrapped_with_label == ["甲" * 35 + "、" + "乙" * 10, label]
    assert all(len(line) <= 50 for line in wrapped + wrapped_with_label)


def test_final_subtitle_wraps_each_bilingual_line_without_splitting_label():
    m = load("04_proofread_srt")
    label = "【low conf：79.8%（概率近似）】"
    cue = m.Cue(
        1, "00:00:00,000", "00:00:03,000",
        "日" * 40 + label + "\n" + "中" * 51,
    )

    wrapped = m._wrap_long_subtitle_lines([cue])[0]
    lines = wrapped.text.splitlines()

    assert lines == ["日" * 40, label, "中" * 50, "中"]
    assert all(len(line) <= 50 for line in lines)


def test_suspects_only_routes_all_flags_to_chat_and_preserves_other_rows(
        tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    japanese = (
        "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\nこれはそれ\n\n"
        "3\n00:00:02,100 --> 00:00:03,000\n彼は2025年です\n"
    )
    drafts = (
        "1\n00:00:00,000 --> 00:00:01,000\n你好啊好吗\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\n这是那个\n\n"
        "3\n00:00:02,100 --> 00:00:03,000\n他是2024年了\n"
    )
    source = tmp_path / "a.ja.srt"
    source.write_text(japanese, encoding="utf-8")
    zh = tmp_path / "a.zh.srt"
    zh.write_text(drafts, encoding="utf-8")
    calls = []

    def refine(ja, zh, numbers, base_url, key, model, *args):
        calls.append((numbers, model, args[1]))
        return {
            number: "Chat精修"
            for number in numbers
        }

    monkeypatch.setattr(m, "deepseek_refine", refine)
    m.main([
        str(source), "--zh-srt", str(zh), "--suspects-only",
        "--no-merge-short", "--no-token-usage",
    ])

    output = parse_srt((tmp_path / "a.zh-ja.srt").read_text(encoding="utf-8"))
    assert calls == [([2, 3], "deepseek-v4-pro", "disabled")]
    assert [cue.text for cue in output] == [
        "こんにちは\n你好啊好吗",
        "これはそれ\nChat精修",
        "彼は2025年です\nChat精修",
    ]


def test_proofread_mocked(tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    custom_prompts = []

    def proofread(j, z, u, k, mo, *args):
        assert z == ["初", "初"]
        custom_prompts.append(args[-4])
        return [
            m._ProofreadRow((i,), source, "校")
            for i, source in enumerate(j, 1)
        ]

    monkeypatch.setattr(m, "deepseek_proofread", proofread)
    f = tmp_path / "a.ja.srt"
    f.write_text(SRT, encoding="utf-8")
    (tmp_path / "a.zh.srt").write_text(SRT.replace("こんにちは", "初").replace("ありがとう", "初"),
                                       encoding="utf-8")
    prompt_file = tmp_path / "proofreading.md"
    prompt_file.write_text("## 专名\n统一人物译名", encoding="utf-8")
    m.main([str(f), "--zh-srt", str(tmp_path / "a.zh.srt"),
            "--proofread-prompt-file", str(prompt_file)])
    out = parse_srt((tmp_path / "a.zh-ja.srt").read_text(encoding="utf-8"))
    assert len(out) == 1
    assert out[0].text == "こんにちは / ありがとう\n校 / 校"
    assert custom_prompts == ["## 专名\n统一人物译名"]


def test_direct_translate_mocked(tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    monkeypatch.setattr(m, "deepseek_translate", lambda j, *args: ["直译"] * len(j))
    f = tmp_path / "a.ja.srt"
    f.write_text(SRT, encoding="utf-8")
    m.main([str(f)])
    out = parse_srt((tmp_path / "a.zh-ja.srt").read_text(encoding="utf-8"))
    assert len(out) == 1
    assert out[0].text == "こんにちは / ありがとう\n直译 / 直译"


def test_proofread_custom_prompt_is_included():
    m = load("04_proofread_srt")
    prompts = []

    def request(system_prompt, user_prompt, *args):
        prompts.append((system_prompt, user_prompt))
        return "1\tこんにちは\t校对后"

    m._deepseek_request = request
    rows = m.deepseek_proofread(
        ["こんにちは"], ["你好"], "url", "key", "model",
        custom_prompt="## 专名\n将某人名统一译为小明",
    )
    assert [(row.indices, row.japanese, row.chinese) for row in rows] == [
        ((1,), "こんにちは", "校对后")
    ]
    system_prompt, user_prompt = prompts[0]
    assert "你是日语广播字幕校对员" in system_prompt
    assert "用户自定义校对要求：\n## 专名\n将某人名统一译为小明" in user_prompt
    assert "编号范围" in system_prompt
    assert "<DELETE>" in system_prompt


def test_deepseek_api_receives_separate_system_and_user_messages(monkeypatch):
    m = load("04_proofread_srt")
    payloads = []
    token_usage = m._TokenUsage()

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{"finish_reason": "stop",
                             "message": {"content": "1\t译文"}}],
                "usage": {"prompt_tokens": 37, "completion_tokens": 11},
            }

    def post(url, headers, json, timeout):
        payloads.append(json)
        return Response()

    monkeypatch.setattr(m.requests, "post", post)
    assert m._deepseek_request(
        "system rules", "this task", "https://example.test", "key",
        "deepseek-v4-pro", "enabled", 100, token_usage,
    ) == "1\t译文"
    assert token_usage.input_tokens == 37
    assert token_usage.output_tokens == 11
    assert token_usage.cost == pytest.approx(0.0001101)
    assert payloads[0]["messages"] == [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "this task"},
    ]


def test_token_usage_cost_includes_input_and_output_and_marks_missing(capsys):
    m = load("04_proofread_srt")
    usage = m._TokenUsage()
    usage.record({"prompt_tokens": 12, "completion_tokens": 3})
    usage.record({})
    usage.record({"prompt_tokens": 8, "completion_tokens": 2})
    usage.report()
    assert usage.input_tokens == 20
    assert usage.output_tokens == 5
    assert usage.cost == pytest.approx(0.000051)
    assert usage.missing_input_requests == 1
    assert usage.missing_output_requests == 1
    output = capsys.readouterr().err
    assert "输入 20，输出 5" in output
    assert "部分响应未提供 token" in output


def test_token_usage_does_not_apply_legacy_prices_to_chat_or_reasoner(capsys):
    m = load("04_proofread_srt")
    usage = m._TokenUsage()
    usage.record({"prompt_tokens": 12, "completion_tokens": 3}, "deepseek-chat")
    usage.record({"prompt_tokens": 8, "completion_tokens": 2}, "deepseek-reasoner")
    usage.report()

    assert usage.input_tokens == 20
    assert usage.output_tokens == 5
    assert usage.cost == 0
    report = capsys.readouterr().err
    assert "deepseek-chat: 输入 12、输出 3" in report
    assert "deepseek-reasoner: 输入 8、输出 2" in report
    assert "未估价模型不计入费用" in report


def test_token_counter_estimates_input_and_output_by_batches():
    m = load("05_token_counter")
    cues = parse_srt(SRT)

    translated = m.estimate_job(cues, batch_size=1)
    proofread = m.estimate_job(cues, ["你好", "谢谢"], batch_size=1)

    assert translated["mode"] == "translate"
    assert translated["requests"] == 2
    assert translated["input_tokens"] > 0
    assert translated["output_tokens"] > 0
    assert proofread["mode"] == "proofread"
    assert proofread["requests"] == 2
    assert proofread["input_tokens"] > translated["input_tokens"]
    assert proofread["output_tokens"] > translated["output_tokens"]


def test_token_counter_rejects_mismatched_srt_rows():
    m = load("05_token_counter")
    with pytest.raises(ValueError, match="条数"):
        m.estimate_job(parse_srt(SRT), ["只有一条"])


def test_token_counter_estimator_handles_cjk_and_ascii():
    m = load("05_token_counter")
    assert m.estimate_tokens("你好") == 2
    assert m.estimate_tokens("hello") == 2


def test_deepseek_requests_only_targeted_rows():
    m = load("04_proofread_srt")
    prompts = []

    def request(system_prompt, user_prompt, *args):
        prompts.append((system_prompt, user_prompt))
        if len(prompts) == 1:
            return "1\t结果\n2\t结果"
        return "3\t结果"

    m._deepseek_request = request
    assert m.deepseek_translate(
        ["甲", "乙", "丙"], "url", "key", "model", max_lines=2,
    ) == ["结果", "结果", "结果"]
    assert "1\t甲" in prompts[0][1] and "2\t乙" in prompts[0][1]
    assert "3\t丙" not in prompts[0][1]
    assert "3\t丙" in prompts[1][1]


def test_proofread_prompt_sends_only_requested_source_and_draft_rows():
    m = load("04_proofread_srt")
    prompts = []

    def request(system_prompt, user_prompt, *args):
        prompts.append((system_prompt, user_prompt))
        if len(prompts) == 1:
            return "1\t甲\t校对后\n2\t乙\t校对后"
        return "3\t丙\t校对后"

    m._deepseek_request = request
    rows = m.deepseek_proofread(
        ["甲", "乙", "丙"], ["初译甲", "初译乙", "初译丙"],
        "url", "key", "model", max_lines=2,
    )
    assert [row.indices for row in rows] == [(1,), (2,), (3,)]
    assert "1\t甲\t初译甲" in prompts[0][1]
    assert "2\t乙\t初译乙" in prompts[0][1]
    assert "3\t丙\t初译丙" not in prompts[0][1]
    assert "3\t丙\t初译丙" in prompts[1][1]


def test_proofread_parser_supports_merge_delete_and_missing_row_retry():
    m = load("04_proofread_srt")
    rows, missing = m._parse_proofread_rows(
        "1-2\t合并后的日文\t合并后的中文\n3\t<DELETE>\t<DELETE>",
        [1, 2, 3, 4],
    )
    assert [row.indices for row in rows] == [(1, 2), (3,)]
    assert rows[1].deleted
    assert missing == {4}

    calls = []

    def request(numbers):
        calls.append(numbers)
        if len(calls) == 1:
            return "1-2\t合并\tmerged"
        return "3\t日文\t中文"

    completed = m._complete_proofread([1, 2, 3], request)
    assert [row.indices for row in completed] == [(1, 2), (3,)]
    assert calls == [[1, 2, 3], [3]]


def test_proofread_parser_rejects_unrequested_or_huge_ranges():
    m = load("04_proofread_srt")
    with pytest.raises(ValueError, match="未指定"):
        m._parse_proofread_rows("1-999999999\t日文\t中文", [1])


def test_proofread_rows_become_merged_and_deleted_timed_cues():
    m = load("04_proofread_srt")
    cues = parse_srt(
        "1\n00:00:00,000 --> 00:00:01,000\n誤認\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\n正しい続き\n\n"
        "3\n00:00:02,100 --> 00:00:03,000\n幻聴\n"
    )
    rows = [
        m._ProofreadRow((1, 2), "正しい文章", "正确的一句"),
        m._ProofreadRow((3,), "<DELETE>", "<DELETE>", deleted=True),
    ]
    source, translations = m._proofread_results_to_cues(cues, rows)
    assert len(source) == len(translations) == 1
    assert source[0].start == "00:00:00,000"
    assert source[0].end == "00:00:02,000"
    assert source[0].text == "正しい文章"
    assert translations == ["正确的一句"]


def test_proofread_main_writes_corrected_merged_cue_and_omits_deleted_cue(
        tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    japanese = (
        "1\n00:00:00,000 --> 00:00:01,000\n認識誤り\n\n"
        "2\n00:00:01,100 --> 00:00:02,000\n続き\n\n"
        "3\n00:00:02,100 --> 00:00:03,000\n無音幻聴\n"
    )
    f = tmp_path / "a.ja.srt"
    f.write_text(japanese, encoding="utf-8")
    zh = tmp_path / "a.zh.srt"
    zh.write_text(
        japanese.replace("認識誤り", "初译一")
        .replace("続き", "初译二")
        .replace("無音幻聴", "初译三"),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        m, "deepseek_proofread",
        lambda *args: [
            m._ProofreadRow((1, 2), "修正後の日文", "合并后的中文"),
            m._ProofreadRow((3,), "<DELETE>", "<DELETE>", deleted=True),
        ],
    )
    m.main([str(f), "--zh-srt", str(zh), "--no-merge-short"])
    out = parse_srt((tmp_path / "a.zh-ja.srt").read_text(encoding="utf-8"))
    assert len(out) == 1
    assert out[0].start == "00:00:00,000"
    assert out[0].end == "00:00:02,000"
    assert out[0].text == "修正後の日文\n合并后的中文"


def _write_speaker_json(path, segments):
    path.write_text(json.dumps(
        {"audio": "a.wav", "duration": 30.0, "method": "v4-subwindow",
         "segments": [{"start": s, "end": e, "speaker": n} for s, e, n in segments]},
        ensure_ascii=False), encoding="utf-8")


def test_speaker_cast_candidates_puts_cast_first_and_keeps_diarization_labels():
    m = load("04_proofread_srt")
    segs = [(0.0, 5.0, "SPEAKER_01"), (5.0, 13.0, "SPEAKER_00"),
            (13.0, 15.0, "SPEAKER_01")]
    # With a cast the model may only answer with cast names: a SPEAKER_xx
    # placeholder echoed back would end up in the final subtitles.
    allowed, labels = m.speaker_cast_candidates(segs, ["進藤あまね", "西尾夕香"])
    assert allowed == ["進藤あまね", "西尾夕香"]
    assert labels == ["SPEAKER_00", "SPEAKER_01"]
    # Without a cast the diarization labels are the vocabulary.
    allowed, _ = m.speaker_cast_candidates(segs, [])
    assert allowed == ["SPEAKER_00", "SPEAKER_01"]


def test_parse_speaker_labels_is_strict_and_reports_missing():
    m = load("04_proofread_srt")
    labels, missing = m._parse_speaker_labels(
        "1\t進藤あまね\n2\t【西尾夕香】\n", [1, 2, 3], ["進藤あまね", "西尾夕香"])
    assert labels == {1: "進藤あまね", 2: "西尾夕香"}
    assert missing == {3}
    # An out-of-vocabulary name (e.g. the acoustic placeholder) is "no answer"
    # for that line, not a fatal error: the line is asked again.
    labels, missing = m._parse_speaker_labels(
        "1\tSPEAKER_01\n2\t進藤あまね\n", [1, 2], ["進藤あまね", "西尾夕香"])
    assert labels == {2: "進藤あまね"}
    assert missing == {1}
    with pytest.raises(ValueError, match="重复覆盖"):
        m._parse_speaker_labels("1\tA\n1\tB", [1], ["A", "B"])
    with pytest.raises(ValueError, match="未指定"):
        m._parse_speaker_labels("9\tA", [1], ["A"])


def test_complete_speaker_labels_retries_lines_answered_with_a_placeholder():
    m = load("04_proofread_srt")
    answers = iter(["1\tSPEAKER_01\n2\t西尾夕香\n", "1\t進藤あまね\n"])
    labels = m._complete_speaker_labels(
        [1, 2], lambda numbers: next(answers), ["進藤あまね", "西尾夕香"])
    assert labels == {1: "進藤あまね", 2: "西尾夕香"}


def test_speaker_cast_main_relies_on_llm_labels_and_falls_back_to_acoustics(
        tmp_path, monkeypatch):
    m = load("04_proofread_srt")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    # 0-4s: acoustics wrongly say 進藤; 4-8s: acoustics has no segment at all
    _write_speaker_json(tmp_path / "a.speakers.json", [
        (0.0, 4.0, "SPEAKER_01"), (8.0, 12.0, "SPEAKER_00")])
    japanese = (
        "1\n00:00:00,000 --> 00:00:02,000\nハッピーアラウンド 相本凜子役 西尾夕香です\n\n"
        "2\n00:00:02,000 --> 00:00:04,000\nリリカルリリー 加速春奈役 進藤あまねです\n\n"
        "3\n00:00:04,000 --> 00:00:06,000\nよろしくお願いします\n\n"
        "4\n00:00:08,000 --> 00:00:10,000\n今日は\n\n"
        "5\n00:00:10,000 --> 00:00:12,000\nお願いします\n"
    )
    f = tmp_path / "a.ja.srt"
    f.write_text(japanese, encoding="utf-8")
    zh = tmp_path / "a.zh.srt"
    zh.write_text(japanese, encoding="utf-8")
    seen = {}

    def fake_labels(ja_items, acoustic_names, candidates, *args, cast_names=None, **kw):
        seen["rows"] = list(zip(acoustic_names, ja_items))
        seen["candidates"] = candidates
        seen["cast"] = cast_names
        return {1: "西尾夕香", 2: "進藤あまね", 3: "西尾夕香", 4: "進藤あまね", 5: "進藤あまね"}

    def fake_proofread(ja, *args):
        seen["proofread_ja"] = list(ja)
        return [
            m._ProofreadRow(
                (i + 1,), m._SPEAKER_PREFIX.sub("", ja[i]), f"译{i + 1}")
            for i in range(len(ja))
        ]

    monkeypatch.setattr(m, "deepseek_speaker_labels", fake_labels)
    monkeypatch.setattr(m, "deepseek_proofread", fake_proofread)

    m.main([str(f), "--zh-srt", str(zh), "--speakers-json",
            str(tmp_path / "a.speakers.json"),
            "--speaker-cast", "進藤あまね,西尾夕香", "--no-merge-short"])
    out = parse_srt((tmp_path / "a.zh-ja.srt").read_text(encoding="utf-8"))
    assert [c.text for c in out] == [
        "【西尾夕香】ハッピーアラウンド 相本凜子役 西尾夕香です\n译1",
        "【進藤あまね】リリカルリリー 加速春奈役 進藤あまねです\n译2",
        "【西尾夕香】よろしくお願いします\n译3",
        "【進藤あまね】今日は\n译4",
        "【進藤あまね】お願いします\n译5",
    ]
    # The labeller sees every original line, the per-line acoustic hint and the cast.
    assert [n for n, _ in seen["rows"]] == [
        "SPEAKER_01", "SPEAKER_01", None, "SPEAKER_00", "SPEAKER_00"]
    assert seen["cast"] == ["進藤あまね", "西尾夕香"]
    # The labeller gets plain Japanese (no acoustic prefix) next to the acoustic hint.
    assert seen["rows"][0][1] == "ハッピーアラウンド 相本凜子役 西尾夕香です"
    # Proofreading receives the acoustic prefixes: the LLM-corrected labels are
    # applied only to the final output.
    assert seen["proofread_ja"][0].startswith("【SPEAKER_01】")
    assert seen["proofread_ja"][2] == "よろしくお願いします"
    # The romaji review file strips labels from the romanised line.
    review = parse_srt((tmp_path / "a.zh-ja-romaji.srt").read_text(encoding="utf-8"))
    assert "\n".join(review[0].text.split("\n")[1:]).count("【") == 0

