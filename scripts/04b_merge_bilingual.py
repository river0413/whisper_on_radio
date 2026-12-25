#!/usr/bin/env python3
"""把日文转录与中文初译直接合成双语字幕（跳过 DeepSeek 校对）。

用法:
    python 04b_merge_bilingual.py <xxx.ja.srt> --zh-srt <xxx.zh.srt> [-o out.srt]

输出默认与 04_proofread_srt.py 相同：<xxx>.zh-ja.srt。
不调用任何网络接口；短句合并与长行折行复用 04_proofread_srt.py 的纯本地逻辑。
"""
import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import fail, merge_bilingual, parse_srt, write_srt  # noqa: E402


def _load_helpers():
    """加载 04_proofread_srt.py 里的纯本地排版函数（不执行 main，不联网）。"""
    path = Path(__file__).resolve().with_name("04_proofread_srt.py")
    spec = importlib.util.spec_from_file_location("proofread_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description="日文 SRT + 中文初译 SRT -> 中日双语字幕（不校对）")
    parser.add_argument("srt", help="日文 SRT")
    parser.add_argument("--zh-srt", required=True, help="中文初译 SRT")
    parser.add_argument("-o", "--output", help="输出 SRT，默认 <名称>.zh-ja.srt")
    parser.add_argument("--no-merge-short", action="store_true", help="不合并相邻短句")
    args = parser.parse_args(argv)

    src = Path(args.srt)
    zh_path = Path(args.zh_srt)
    if not src.is_file():
        fail(f"找不到日文 SRT: {src}")
    if not zh_path.is_file():
        fail(f"找不到中文初译 SRT: {zh_path}")
    ja_cues = parse_srt(src.read_text(encoding="utf-8-sig"))
    zh_cues = parse_srt(zh_path.read_text(encoding="utf-8-sig"))
    if not ja_cues:
        fail("日文 SRT 中没有字幕")
    if len(ja_cues) != len(zh_cues):
        fail(f"日文字幕条数 ({len(ja_cues)}) 与中文初译条数 ({len(zh_cues)}) 不一致")

    helpers = _load_helpers()
    translations = [" ".join(c.text.split()) for c in zh_cues]
    if args.no_merge_short:
        bilingual = merge_bilingual(ja_cues, translations)
    else:
        bilingual = helpers._merge_short_cues(ja_cues, translations)
    output_cues = helpers._wrap_long_subtitle_lines(bilingual)

    stem = src.name[:-len(".ja.srt")] if src.name.endswith(".ja.srt") else src.stem
    out = Path(args.output) if args.output else src.with_name(stem + ".zh-ja.srt")
    write_srt(output_cues, out, include_confidence=False)
    print(out)


if __name__ == "__main__":
    main()