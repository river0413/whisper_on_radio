"""Ollama 翻译模型推理速度基准测试（TTFT / TPS / prompt TPS / load）。"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import env, load_env  # noqa: E402

PROMPT = "请仅将以下日文翻译成自然的中文：{}"
JA_TEXT = [
    "1時30分に出してはいけない声をしておりますが、いや楽しい、もうすでに楽しいです。",
    "よかったら初めて聞いたよっていう方、このままラジオつけたままでよろしくお願いします。",
    "ちょっとここで話そうかなって思います。私、苦手なものがネズミで、あの猫型ロボットと同じぐらい",
    "差し伸べた時に、めっちゃ疲れたのかすごい",
    "これね、私ね、めっちゃね、ディグ・ディライト・ダイレクト・ドライブD4DJなんですけど、その作品で知った「ディグル」っていうね言葉が",
    "あの、もともと韓国めっちゃ好きで、韓国に行って",
    "文化を楽しむ、ご飯食べたり洋服買ったりとかが好きなんですけど",
    "初回、冠ラジオ放送がですね、えー、これにて終了となります。",
]


def rate(count: int, duration_ns: int) -> float:
    return count * 1e9 / duration_ns if duration_ns else 0.0


def run_once(txt: str, host: str, model: str, num_ctx: int, num_predict: int) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(txt)}],
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "temperature": 0,
        },
    }
    request = Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    started = time.perf_counter()
    first_text_at = None
    final = None

    with urlopen(request, timeout=180) as response:
        for line in response:
            if not line.strip():
                continue
            chunk = json.loads(line)
            if chunk.get("error"):
                raise RuntimeError(chunk["error"])

            text = (chunk.get("message") or {}).get("content") or ""
            if text and first_text_at is None:
                first_text_at = time.perf_counter()
            if chunk.get("done"):
                final = chunk

    if first_text_at is None or final is None:
        raise RuntimeError("没有收到完整的流式响应")

    return {
        "ttft_ms": (first_text_at - started) * 1000,
        "tps": rate(final.get("eval_count", 0), final.get("eval_duration", 0)),
        "prompt_tps": rate(
            final.get("prompt_eval_count", 0),
            final.get("prompt_eval_duration", 0),
        ),
        "load_ms": final.get("load_duration", 0) / 1e6,
    }


def main(argv=None):
    load_env()
    p = argparse.ArgumentParser(description="Ollama 模型翻译速度基准测试")
    p.add_argument("--host", default=env("OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
    p.add_argument("--model", default="hy-mt3-1.8b:q4_k_m")
    p.add_argument("--rounds", type=int, default=35)
    p.add_argument("--num-ctx", type=int, default=1200)
    p.add_argument("--num-predict", type=int, default=128)
    args = p.parse_args(argv)

    run_once(JA_TEXT[0], args.host, args.model, args.num_ctx, args.num_predict)  # 预热
    results = [
        run_once(txt, args.host, args.model, args.num_ctx, args.num_predict)
        for _ in range(args.rounds)
        for txt in JA_TEXT
    ]

    def median_of(key: str) -> float:
        return statistics.median(r[key] for r in results)

    print(
        f"模型={args.model} | 轮次={args.rounds} | "
        f"中位数: TTFT={median_of('ttft_ms'):.1f} ms, "
        f"TPS={median_of('tps'):.1f}, "
        f"prompt TPS={median_of('prompt_tps'):.1f}, "
        f"load={median_of('load_ms'):.1f} ms"
    )


if __name__ == "__main__":
    main()