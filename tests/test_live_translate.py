import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from common import parse_srt  # noqa: E402


def load_live():
    spec = importlib.util.spec_from_file_location(
        "live_translate", SCRIPTS / "live_translate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_translate"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_fast_model_prefers_env_fast(monkeypatch):
    live = load_live()
    monkeypatch.setenv("HY_MT_MODEL", "hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M")
    monkeypatch.setenv("HY_MT_MODEL_FAST", "hf.co/tencent/Hy-MT3-1.8B-GGUF")
    assert live.resolve_fast_model() == "hf.co/tencent/Hy-MT3-1.8B-GGUF"
    assert live.resolve_fast_model("custom:latest") == "custom:latest"

    monkeypatch.delenv("HY_MT_MODEL_FAST")
    assert live.resolve_fast_model() == "hf.co/tencent/Hy-MT2-7B-GGUF:Q4_K_M"


def test_stabilizer_draft_final_and_overlap_dedup():
    live = load_live()
    stab = live.SlidingWindowStabilizer(commit_margin=2.0)

    def seg(start, end, text, logprob=-0.1, no_speech=0.05):
        return SimpleNamespace(
            start=start, end=end, text=text,
            avg_logprob=logprob, no_speech_prob=no_speech, compression_ratio=1.0,
        )

    # Window 1: [0, 10] -> cutoff 8.0
    finals1, drafts1 = stab.process_window(0.0, 10.0, [
        seg(0.5, 4.0, "こんばんは、ラジオの時間です。"),
        seg(8.2, 9.6, "今日はゲストが"),  # right edge -> draft
    ])
    assert [f.text for f in finals1] == ["こんばんは、ラジオの時間です。"]
    assert [d.text for d in drafts1] == ["今日はゲストが"]

    # Window 2: [8, 18] -> cutoff 16.0; re-decodes "今日はゲストが来ています"
    finals2, drafts2 = stab.process_window(8.0, 18.0, [
        seg(0.2, 3.0, "今日はゲストが来ています。"),  # 8.2..11.0 -> final
        seg(8.5, 9.8, "よろしく"),  # 16.5..17.8 -> draft
    ])
    assert [f.text for f in finals2] == ["今日はゲストが来ています。"]
    assert finals2[0].start == pytest.approx(8.2)
    assert [d.text for d in drafts2] == ["よろしく"]

    # Window 3: duplicate of previous final should be dropped
    finals3, _ = stab.process_window(8.0, 18.0, [
        seg(0.2, 3.0, "今日はゲストが来ています。"),
    ], is_final_flush=True)
    assert finals3 == []


def test_subtitle_store_atomic_srt_flush(tmp_path):
    live = load_live()
    store = live.SubtitleStore()
    c1 = store.add_final(0.5, 3.0, "こんにちは", avg_logprob=-0.1)
    c2 = store.add_final(3.2, 5.5, "ありがとう", avg_logprob=-0.2)
    store.set_translation(c1.cue_id, "你好")
    store.set_translation(c2.cue_id, "谢谢")

    paths = store.flush_srt(tmp_path / "radio_live", final_pass=True)
    assert set(paths) == {"ja", "zh", "bilingual", "json"}
    ja_cues = parse_srt(paths["ja"].read_text(encoding="utf-8"))
    zh_cues = parse_srt(paths["zh"].read_text(encoding="utf-8"))
    bi_cues = parse_srt(paths["bilingual"].read_text(encoding="utf-8"))

    assert [c.text for c in ja_cues] == ["こんにちは", "ありがとう"]
    assert [c.text for c in zh_cues] == ["你好", "谢谢"]
    assert [c.text for c in bi_cues] == ["こんにちは\n你好", "ありがとう\n谢谢"]

    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert [c["cue_id"] for c in data["cues"]] == [1, 2]
    assert [c["cue_id"] for c in data["asr"]] == [1, 2]
    assert [c["cue_id"] for c in data["subtitles"]] == [1, 2]
    assert data["asr"][0]["text"] == "こんにちは"
    assert data["asr"][1]["text"] == "ありがとう"
    assert data["subtitles"][0]["ja"] == "こんにちは"
    assert data["subtitles"][0]["zh"] == "你好"
    assert data["subtitles"][0]["bilingual"] == "こんにちは\n你好"
    assert data["subtitles"][0]["status"] == "translated"
    assert data["cues"][0]["cue_id"] == data["asr"][0]["cue_id"] == data["subtitles"][0]["cue_id"]


def test_load_cues_json_maps_asr_and_subtitle_fields(tmp_path):
    live = load_live()
    payload = {
        "cues": [
            {"cue_id": 7, "start": "00:00:01,500", "end": "00:00:03,000",
             "ja": "こんにちは", "zh": "你好"},
            {"id": 9, "start": 4.2, "end_time": 6.0, "text": "ありがとう"},
        ]
    }
    path = tmp_path / "asr.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    cues = live.load_cues_json(path)
    assert [c["cue_id"] for c in cues] == [7, 9]
    assert cues[0]["start"] == pytest.approx(1.5)
    assert cues[0]["end"] == pytest.approx(3.0)
    assert cues[0]["ja"] == "こんにちは"
    assert cues[0]["zh"] == "你好"
    assert cues[1]["ja"] == "ありがとう"
    assert cues[1]["end"] == pytest.approx(6.0)
    assert cues[1]["zh"] == ""

    asr_only = tmp_path / "asr_only.json"
    asr_only.write_text(json.dumps({
        "asr": [{"cue_id": 1, "start": 0, "end": 1, "text": "テスト"}]
    }, ensure_ascii=False), encoding="utf-8")
    loaded = live.load_cues_json(asr_only)
    assert loaded[0]["ja"] == "テスト"


def test_build_ffmpeg_cmd_and_pcm_conversion():
    live = load_live()
    assert "-reconnect" in live.build_ffmpeg_cmd("http://example.com/a.aac", "stream")
    dev_cmd = live.build_ffmpeg_cmd("Stereo Mix", "device")
    assert "-f" in dev_cmd and "dshow" in dev_cmd and "audio=Stereo Mix" in dev_cmd

    raw = np.array([0, 16384, -32768], dtype=np.int16).tobytes()
    arr = live.pcm_bytes_to_float32(raw)
    assert arr.dtype == np.float32
    assert arr[1] == pytest.approx(0.5, abs=1e-4)
    assert arr[2] == pytest.approx(-1.0, abs=1e-4)


def test_float32_to_pcm16_and_loopback_resolution(monkeypatch):
    import types

    live = load_live()
    samples = np.array([0.0, 0.5, -1.0, 1.0, 2.0], dtype=np.float32)
    raw = live.float32_to_pcm16_bytes(samples)
    back = live.pcm_bytes_to_float32(raw)
    assert back[0] == pytest.approx(0.0, abs=1e-4)
    assert back[1] == pytest.approx(0.5, abs=1e-3)
    assert back[2] == pytest.approx(-1.0, abs=1e-3)
    assert back[3] == pytest.approx(1.0, abs=1e-3)
    assert back[4] == pytest.approx(1.0, abs=1e-3)

    fake_sc = types.ModuleType("soundcard")
    fake_sc.default_speaker = lambda: SimpleNamespace(id="spk-default", name="Speakers")
    fake_sc.all_microphones = lambda include_loopback=False: [
        SimpleNamespace(name="Other", id="other", isloopback=True),
        SimpleNamespace(name="Speakers", id="spk-default", isloopback=True),
        SimpleNamespace(name="Mic", id="mic", isloopback=False),
    ]
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)

    assert live.list_loopback_devices() == ["Other", "Speakers"]
    assert live.resolve_loopback_microphone("default").id == "spk-default"
    assert live.resolve_loopback_microphone("").id == "spk-default"
    assert live.resolve_loopback_microphone("default (跟随系统默认输出)").id == "spk-default"
    assert live.resolve_loopback_microphone("Other").id == "other"
    assert live.resolve_loopback_microphone("speak").id == "spk-default"
    with pytest.raises(RuntimeError):
        live.resolve_loopback_microphone("Missing")


def test_parse_ollama_num_gpu():
    live = load_live()
    assert live.parse_ollama_num_gpu(None) is None
    assert live.parse_ollama_num_gpu("") is None
    assert live.parse_ollama_num_gpu("auto") is None
    assert live.parse_ollama_num_gpu("-1") is None
    assert live.parse_ollama_num_gpu("all") == 99
    assert live.parse_ollama_num_gpu("gpu") == 99
    assert live.parse_ollama_num_gpu("0") == 0
    assert live.parse_ollama_num_gpu("cpu") == 0
    assert live.parse_ollama_num_gpu(42) == 42


def test_live_translator_batches_with_fast_model(monkeypatch):
    live = load_live()
    events = []
    store = live.SubtitleStore()
    c1 = store.add_final(0.0, 2.0, "こんばんは")
    c2 = store.add_final(2.1, 4.0, "よろしくお願いします")

    translator = live.LiveTranslator(
        host="http://127.0.0.1:11434",
        model="hf.co/tencent/Hy-MT3-1.8B-GGUF",
        store=store,
        emit_fn=events.append,
        max_batch=2,
        ollama_num_gpu=99,
        stream=False,
        warmup=False,
    )
    called_payloads = []

    def fake_post(_url, payload):
        called_payloads.append(payload)
        return SimpleNamespace(
            json=lambda: {"message": {"content": "1\t晚上好\n2\t请多关照"}}
        )

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{
                "name": "hf.co/tencent/Hy-MT3-1.8B-GGUF",
                "size": 1000,
                "size_vram": 1000,
            }]}

    monkeypatch.setattr(translator._mod, "ensure_ollama", lambda _h: None)
    monkeypatch.setattr(translator._mod, "_post_ollama", fake_post)
    monkeypatch.setattr(live.requests, "get", lambda *_a, **_kw: FakeResponse())

    translator.start()
    translator.enqueue(c1)
    translator.enqueue(c2)
    translator.stop_and_drain(timeout=5.0)

    assert all(p["model"] == "hf.co/tencent/Hy-MT3-1.8B-GGUF" for p in called_payloads)
    assert all(p["options"]["num_gpu"] == 99 for p in called_payloads)
    assert all(p["options"]["num_ctx"] == 1200 for p in called_payloads)
    snap = store.snapshot()
    assert [c.zh for c in snap] == ["晚上好", "请多关照"]
    assert any(e.get("type") == "translation" for e in events)
    gpu_events = [e for e in events if e.get("type") == "gpu"]
    assert gpu_events and gpu_events[0]["component"] == "llm"
    assert gpu_events[0]["device"] == "gpu"


def test_live_translator_streaming_fixed_options_and_cache(monkeypatch):
    import json as json_mod

    live = load_live()
    events = []
    store = live.SubtitleStore()
    c1 = store.add_final(0.0, 2.0, "こんばんは")
    c2 = store.add_final(2.1, 4.0, "よろしくお願いします")
    c3 = store.add_final(4.2, 5.0, "こんばんは")

    payloads = []

    class FakeStreamResponse:
        status_code = 200

        def __init__(self, text):
            self._text = text

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_lines(self):
            mid = max(1, len(self._text) // 2)
            for piece in (self._text[:mid], self._text[mid:]):
                yield json_mod.dumps(
                    {"message": {"content": piece}}, ensure_ascii=False
                ).encode("utf-8")

    translations = {"こんばんは": "晚上好", "よろしくお願いします": "请多关照"}

    def fake_post(_url, json=None, stream=False, timeout=None):
        payloads.append(json)
        text = translations[json["messages"][-1]["content"].splitlines()[-1]]
        assert stream is True
        return FakeStreamResponse(text)

    class FakePsResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{
                "name": "hy-mt3-1.8b:q4_k_m",
                "size": 1000,
                "size_vram": 1000,
            }]}

    monkeypatch.setattr(live.requests, "post", fake_post)
    monkeypatch.setattr(live.requests, "get", lambda *_a, **_kw: FakePsResponse())
    translator = live.LiveTranslator(
        host="http://127.0.0.1:11434",
        model="hy-mt3-1.8b:q4_k_m",
        store=store,
        emit_fn=events.append,
        ollama_num_gpu=99,
        stream=True,
        warmup=False,
    )
    monkeypatch.setattr(translator._mod, "ensure_ollama", lambda _h: None)

    translator.start()
    translator.enqueue(c1)
    translator.enqueue(c2)
    translator.enqueue(c3)
    translator.stop_and_drain(timeout=5.0)

    # One Ollama request per unique text (c3 hits the cache), all with the same runner options.
    assert len(payloads) == 2
    assert all(p["stream"] is True for p in payloads)
    assert all(p["options"]["num_ctx"] == 1200 for p in payloads)
    assert all(p["options"]["num_gpu"] == 99 for p in payloads)
    assert all(p["keep_alive"] == "30m" for p in payloads)

    snap = store.snapshot()
    assert [c.zh for c in snap] == ["晚上好", "请多关照", "晚上好"]
    delta_events = [e for e in events if e.get("type") == "translation_delta"]
    assert delta_events and delta_events[0]["cue_id"] == 1
    final_events = [e for e in events if e.get("type") == "translation"]
    assert [e["cue_id"] for e in final_events] == [1, 2, 3]
    assert final_events[0]["first_token_ms"] is not None
    assert final_events[0]["latency_ms"] >= 0
    assert final_events[2]["cached"] is True
