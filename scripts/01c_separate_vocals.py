"""
现场 MP3 人声提取 + 降噪流水线
===============================
两阶段处理：
  阶段 A: audio-separator (BS-RoFormer) → 音源分离，提取人声
  阶段 B: noisereduce → 二次降噪，去除背景噪声

用法:
  python 01c_separate_vocals.py input.mp3
  python 01c_separate_vocals.py input.mp3 --mode ensemble --noise-reduce
  python 01c_separate_vocals.py input.mp3 --denoise-strength 0.6 --no-gpu
  python 01c_separate_vocals.py input.mp3 --noise-reduce --dereverb
"""

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# Windows 控制台编码兼容（避免 GBK 下 emoji 输出报 UnicodeEncodeError）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def ensure_ffmpeg_on_path() -> bool:
    """
    确保 ffmpeg 在 PATH 中（audio-separator 硬性依赖）。
    依次检查：PATH → winget 常见安装位置 → 项目内 ffmpeg 目录。
    返回是否找到。
    """
    if shutil.which("ffmpeg"):
        return True

    # winget 安装的 Gyan.FFmpeg：目录名带版本号（如 ffmpeg-9.0.2-full_build），
    # 硬编码版本在升级后会失效，因此按模式扫描。
    winget_bins = []
    packages_root = (Path(os.environ.get("LOCALAPPDATA", ""))
                     / "Microsoft" / "WinGet" / "Packages")
    for package in sorted(packages_root.glob("Gyan.FFmpeg*")):
        for build in sorted(package.glob("ffmpeg-*")):
            if (build / "bin" / "ffmpeg.exe").is_file():
                winget_bins.append(build / "bin")

    # 常见安装位置（winget / 手动解压）
    candidates = [
        *winget_bins,
        Path(r"C:\ffmpeg\bin"),
        Path(r"C:\Program Files\ffmpeg\bin"),
        Path(__file__).resolve().parent / "ffmpeg" / "bin",
    ]
    for cand in candidates:
        if (cand / "ffmpeg.exe").exists():
            os.environ["PATH"] = str(cand) + os.pathsep + os.environ.get("PATH", "")
            print(f"   ✅ ffmpeg 已找到: {cand / 'ffmpeg.exe'}")
            return True

    print("   ⚠️ 未找到 ffmpeg，请安装后重试")
    return False


def print_banner():
    print("=" * 60)
    print("  🎵 现场 MP3 人声提取 + 降噪流水线")
    print("  音源分离: BS-RoFormer (SDR 12.9) | 降噪: noisereduce")
    print("=" * 60)


def check_gpu():
    """检查 GPU 是否可用，返回 (has_cuda, device_info)

    音源分离走 onnxruntime-gpu (CUDAExecutionProvider)，
    noisereduce 走 torch (可选)。
    """
    # 1) 检查 onnxruntime 是否有 CUDA provider（用于音源分离）
    ortc_has_cuda = False
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        ortc_has_cuda = "CUDAExecutionProvider" in providers
    except ImportError:
        providers = []

    # 2) 检查 torch CUDA（用于 noisereduce 的 use_torch）
    torch_has_cuda = False
    try:
        import torch
        torch_has_cuda = torch.cuda.is_available()
    except ImportError:
        pass

    if ortc_has_cuda:
        detail = "onnxruntime CUDA ✓"
        if torch_has_cuda:
            try:
                detail += f" + torch CUDA ({torch.cuda.get_device_name(0)})"
            except Exception:
                pass
        return True, detail
    if torch_has_cuda:
        return True, f"torch CUDA ({torch.cuda.get_device_name(0)})"
    return False, "CUDA 不可用，将使用 CPU"


# ═══════════════════════════════════════════════
# 阶段 A：音源分离
# ═══════════════════════════════════════════════

# 模型配置
MODELS = {
    "single": {
        "name": "BS-RoFormer-Viperx-1297",
        "model": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "desc": "单模型，SDR 12.9，速度快（推荐首选）",
    },
    "ensemble": {
        "name": "Ensemble (vocal_balanced)",
        "model": None,  # ensemble 模式不指定模型
        "desc": "多模型集成，更干净但更慢",
    },
    "demucs": {
        "name": "Demucs v4 (htdemucs_ft)",
        "model": "htdemucs_ft.yaml",
        "desc": "Demucs 微调版，作为对照",
    },
}


def separate_vocals(input_path: Path, output_dir: Path, mode: str, overlap: int = 8):
    """
    使用 audio-separator 从音频中分离人声。
    overlap: MDXC 推理重叠 (2~50)，越大越慢但分块拼接伪影越少（可减少回音）。
    返回 (vocals_raw 路径, instrumental 路径)；instrumental 可能为 None。
    """
    from audio_separator.separator import Separator

    cfg = MODELS[mode]
    print(f"\n🎤 阶段 A — 音源分离: {cfg['name']}")
    print(f"   说明: {cfg['desc']}")

    # 模型目录：Windows 下放到项目内 models/ 目录（避免 /tmp 无效路径）
    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    separator = Separator(
        output_dir=str(output_dir),
        output_format="MP3",
        model_file_dir=str(model_dir),
        mdxc_params={"overlap": overlap},
    )

    if cfg["model"] is not None:
        # 单模型模式
        print(f"   加载模型: {cfg['model']} ...")
        separator.load_model(cfg["model"])
    else:
        # 集成模式
        print("   加载集成预设: vocal_balanced ...")
        separator.load_model(ensemble_preset="vocal_balanced")

    print(f"   处理中: {input_path.name} ...")
    t0 = time.time()
    output_files = separator.separate(str(input_path))
    elapsed = time.time() - t0
    print(f"   ✅ 分离完成 ({elapsed:.1f}s)")

    # 分离结果中找 vocals / instrumental 文件
    # audio-separator 输出格式: {stem_name}_(Vocals).mp3 / {stem_name}_(Instrumental).mp3
    vocals_file = None
    instrumental_file = None

    def _abs(p: Path) -> Path:
        # audio-separator 返回的相对路径可能不含 output_dir，统一解析为绝对路径
        return p if p.is_absolute() else output_dir / p.name

    if isinstance(output_files, list):
        for f in output_files:
            f_path = _abs(Path(f))
            name_lower = f_path.name.lower()
            if "vocals" in name_lower:
                vocals_file = f_path
            elif "instrumental" in name_lower or "no_vocals" in name_lower:
                instrumental_file = f_path
    elif isinstance(output_files, str):
        vocals_file = _abs(Path(output_files))

    if vocals_file is None:
        # 兜底：在 output_dir 下查找（精确匹配本次输入文件前缀）
        stem = input_path.stem
        candidates = list(output_dir.glob(f"{stem}*vocals*")) + list(output_dir.glob(f"{stem}*Vocals*"))
        if candidates:
            vocals_file = candidates[0]
    if instrumental_file is None:
        stem = input_path.stem
        candidates = (
            list(output_dir.glob(f"{stem}*instrumental*"))
            + list(output_dir.glob(f"{stem}*Instrumental*"))
            + list(output_dir.glob(f"{stem}*no_vocals*"))
        )
        if candidates:
            instrumental_file = candidates[0]

    if vocals_file is None:
        raise FileNotFoundError(f"未找到分离后的人声文件，output_dir={output_dir}")

    print(f"   人声文件: {vocals_file.name}")
    return vocals_file, instrumental_file


# ═══════════════════════════════════════════════
# 阶段 B：降噪
# ═══════════════════════════════════════════════

def reduce_noise(
    input_path: Path,
    output_path: Path,
    strength: float = 0.75,
    use_gpu: bool = True,
) -> Path:
    """
    对音频进行二次降噪：先稳态降噪，再非稳态降噪。
    strength: 0~1，越大降噪越激进。
    """
    import noisereduce as nr
    import librosa
    import soundfile as sf

    # use_torch 需要 GPU torch；否则回退 scipy 后端
    torch_cuda = False
    try:
        import torch
        torch_cuda = torch.cuda.is_available()
    except ImportError:
        pass
    use_torch = use_gpu and torch_cuda

    print(f"\n🔇 阶段 B — 二次降噪 (strength={strength}, backend={'torch' if use_torch else 'scipy'})")

    # 加载音频（保留原始采样率）
    print(f"   加载: {input_path.name} ...")
    y, sr = librosa.load(str(input_path), sr=None, mono=False)
    print(f"   采样率: {sr} Hz, 时长: {len(y) / sr:.1f}s, 声道: {'立体声' if y.ndim > 1 else '单声道'}")

    t0 = time.time()

    # ---- 第1遍: 稳态降噪（持续背景噪声：嗡嗡声、白噪声）----
    print("   第1遍: 稳态降噪 (stationary) ...")
    if y.ndim > 1:
        # 立体声：逐声道处理
        y_clean = y.copy()
        for ch in range(y.shape[0]):
            y_clean[ch] = nr.reduce_noise(
                y=y[ch],
                sr=sr,
                stationary=True,
                prop_decrease=strength,
                use_torch=use_torch,
                n_fft=2048,
            )
    else:
        y_clean = nr.reduce_noise(
            y=y,
            sr=sr,
            stationary=True,
            prop_decrease=strength,
            use_torch=use_torch,
            n_fft=2048,
        )

    # ---- 第2遍: 非稳态降噪（间歇性噪声：掌声、突发声）----
    # 非稳态降噪强度略低，避免损伤人声细节
    nonstationary_strength = min(strength * 0.7, 0.6)
    print(f"   第2遍: 非稳态降噪 (non-stationary, strength={nonstationary_strength:.2f}) ...")
    if y.ndim > 1:
        for ch in range(y.shape[0]):
            y_clean[ch] = nr.reduce_noise(
                y=y_clean[ch],
                sr=sr,
                stationary=False,
                prop_decrease=nonstationary_strength,
                use_torch=use_torch,
                n_fft=2048,
            )
    else:
        y_clean = nr.reduce_noise(
            y=y_clean,
            sr=sr,
            stationary=False,
            prop_decrease=nonstationary_strength,
            use_torch=use_torch,
            n_fft=2048,
        )

    elapsed = time.time() - t0

    # 保存
    sf.write(str(output_path), y_clean.T if y.ndim > 1 else y_clean, sr)
    print(f"   ✅ 降噪完成 ({elapsed:.1f}s) → {output_path.name}")
    return output_path


# ═══════════════════════════════════════════════
# 阶段 C：去混响
# ═══════════════════════════════════════════════

def dereverb(
    input_path: Path,
    output_path: Path,
    strength: float = 0.6,
) -> Path:
    """
    轻量去混响（谱减式）：
    混响是时间上被"抹平/拖长"的慢变成分，用时间低通估计混响谱，
    从原谱中减去一部分，抑制回音尾音。
    strength: 0~1，越大去混响越强。
    """
    import librosa
    import soundfile as sf
    import numpy as np
    from scipy.ndimage import uniform_filter1d

    print(f"\n🎚️ 阶段 C — 去混响 (strength={strength})")

    print(f"   加载: {input_path.name} ...")
    y, sr = librosa.load(str(input_path), sr=None, mono=False)
    print(f"   采样率: {sr} Hz, 时长: {len(y) / sr:.1f}s, 声道: {'立体声' if y.ndim > 1 else '单声道'}")

    t0 = time.time()
    n_fft = 2048
    hop = 512

    def _dereverb_channel(channel: np.ndarray) -> np.ndarray:
        S = librosa.stft(channel, n_fft=n_fft, hop_length=hop)
        mag = np.abs(S)
        phase = np.angle(S)
        # 时间平滑：估计混响/慢变成分
        reverb_est = uniform_filter1d(mag, size=7, axis=1, mode="nearest")
        # 谱减：干声 = 原谱 - strength * 混响估计，保底保留 10% 原谱
        dry_mag = mag - strength * reverb_est
        dry_mag = np.maximum(dry_mag, mag * 0.1)
        return librosa.istft(dry_mag * np.exp(1j * phase),
                             hop_length=hop, length=len(channel))

    if y.ndim > 1:
        y_dry = np.stack([_dereverb_channel(y[ch]) for ch in range(y.shape[0])])
    else:
        y_dry = _dereverb_channel(y)

    elapsed = time.time() - t0

    sf.write(str(output_path), y_dry.T if y.ndim > 1 else y_dry, sr)
    print(f"   ✅ 去混响完成 ({elapsed:.1f}s) → {output_path.name}")
    return output_path


# ═══════════════════════════════════════════════
# 阶段 D：模型式去回声（针对原曲自带混响）
# ═══════════════════════════════════════════════

DEECHO_MODEL = "deverb_bs_roformer_8_384dim_10depth.ckpt"  # BS-Roformer-De-Reverb


def deecho(input_path: Path, output_dir: Path, overlap: int = 8) -> Path:
    """
    模型式去回声：用专用 De-Reverb 模型（BS-Roformer-De-Reverb）
    处理"原曲人声自带混响/延迟效果"导致的回音。
    与阶段 C 的谱减法不同，此模型专门训练过区分"干声 vs 混响尾"，
    对 CD 原曲制作时加的混响效果更有效。
    """
    from audio_separator.separator import Separator

    print(f"\n🔊 阶段 D — 模型式去回声 ({DEECHO_MODEL})")

    model_dir = Path(__file__).resolve().parent / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    separator = Separator(
        output_dir=str(output_dir),
        output_format="MP3",
        model_file_dir=str(model_dir),
        # VR 参数仅对 .pth 模型生效，这里用 roformer ckpt
        mdxc_params={"overlap": overlap},
    )
    print("   加载 De-Reverb 模型（首次运行会下载约 260MB）...")
    separator.load_model(DEECHO_MODEL)

    print(f"   处理中: {input_path.name} ...")
    t0 = time.time()
    output_files = separator.separate(str(input_path))
    elapsed = time.time() - t0

    # 从返回值找"干声"（非混响）文件
    dry_file = None
    if isinstance(output_files, list):
        for f in output_files:
            p = Path(f)
            name = p.name.lower()
            # De-Reverb 模型输出: (Reverb) / (No Reverb) 两个 stem
            if "no_reverb" in name or "noreverb" in name or "dry" in name:
                dry_file = p
            elif "no " in name or "reverb" not in name:
                if dry_file is None:
                    dry_file = p
    if dry_file is None and isinstance(output_files, list) and output_files:
        dry_file = Path(output_files[-1])
    if dry_file is None:
        raise FileNotFoundError(f"未找到去回声输出文件，output_dir={output_dir}")

    if not dry_file.is_absolute():
        dry_file = output_dir / dry_file.name

    print(f"   ✅ 去回声完成 ({elapsed:.1f}s) → {dry_file.name}")
    return dry_file


# ═══════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════

def main():
    print_banner()

    # --- 检查 ffmpeg（audio-separator 硬性依赖）---
    if not ensure_ffmpeg_on_path():
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="现场 MP3 人声提取 + 降噪流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python separate_vocals.py live.mp3
  python separate_vocals.py live.mp3 --mode ensemble --noise-reduce
  python separate_vocals.py live.mp3 --denoise-strength 0.5 --noise-reduce
  python separate_vocals.py live.mp3 --mode demucs --no-gpu
  python separate_vocals.py live.mp3 --noise-reduce --dereverb
  python separate_vocals.py cd.mp3 --overlap 16 --deecho   (CD原曲自带混响时)
        """,
    )
    parser.add_argument("input", type=str, help="输入 MP3 文件路径")
    parser.add_argument(
        "--mode", type=str, choices=["single", "ensemble", "demucs"],
        default="single",
        help="分离模式: single=单模型(SDR12.9,快), ensemble=多模型集成(更干净), demucs=对照 (default: single)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./output",
        help="输出目录 (default: ./output)",
    )
    parser.add_argument(
        "--noise-reduce", action="store_true",
        help="启用二次降噪 (noisereduce)",
    )
    parser.add_argument(
        "--denoise-strength", type=float, default=0.75,
        help="降噪强度 0~1，越大越激进 (default: 0.75)",
    )
    parser.add_argument(
        "--no-gpu", action="store_true",
        help="强制使用 CPU（禁用 GPU 加速）",
    )
    parser.add_argument(
        "--dereverb", action="store_true",
        help="启用去混响（消除回音/混响尾音）",
    )
    parser.add_argument(
        "--dereverb-strength", type=float, default=0.6,
        help="去混响强度 0~1 (default: 0.6)",
    )
    parser.add_argument(
        "--overlap", type=int, default=8, choices=range(2, 51),
        help="MDXC 推理重叠 2~50，越大回音伪影越少但更慢 (default: 8；回音明显可调到 16~32)",
    )
    parser.add_argument(
        "--deecho", action="store_true",
        help="启用模型式去回声（针对原曲自带混响/延迟效果，阶段 D）",
    )
    args = parser.parse_args()

    # --- 检查输入文件 ---
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        print(f"❌ 错误: 文件不存在 — {input_path}")
        sys.exit(1)
    if input_path.suffix.lower() not in (".mp3", ".wav", ".flac", ".m4a", ".ogg"):
        print(f"⚠️  警告: 非标准音频扩展名 {input_path.suffix}，尝试继续...")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- GPU 检查 ---
    use_gpu = not args.no_gpu
    has_cuda, gpu_info = check_gpu()
    if use_gpu and not has_cuda:
        print(f"⚠️  {gpu_info}")
        use_gpu = False
    else:
        print(f"\n🖥️  {'GPU' if use_gpu and has_cuda else 'CPU'} 模式: {gpu_info}")
    if args.no_gpu:
        use_gpu = False
        print("   (--no-gpu 指定，强制使用 CPU)")

    # --- 阶段 A: 音源分离 ---
    try:
        vocals_raw, instrumental_file = separate_vocals(input_path, output_dir, args.mode, overlap=args.overlap)
    except Exception as e:
        print(f"\n❌ 阶段 A 失败: {e}")
        sys.exit(1)

    # --- 阶段 B: 降噪（可选）---
    if args.noise_reduce:
        vocals_clean = output_dir / f"{input_path.stem}_vocals_clean.mp3"
        try:
            reduce_noise(
                input_path=vocals_raw,
                output_path=vocals_clean,
                strength=args.denoise_strength,
                use_gpu=use_gpu,
            )
        except Exception as e:
            print(f"\n❌ 阶段 B 失败: {e}")
            sys.exit(1)
    else:
        vocals_clean = vocals_raw

    # --- 阶段 C: 去混响（可选）---
    if args.dereverb:
        vocals_final = output_dir / f"{input_path.stem}_vocals_dereverb.mp3"
        try:
            dereverb(
                input_path=vocals_clean,
                output_path=vocals_final,
                strength=args.dereverb_strength,
            )
        except Exception as e:
            print(f"\n❌ 阶段 C 失败: {e}")
            sys.exit(1)
    else:
        vocals_final = vocals_clean

    # --- 阶段 D: 模型式去回声（可选，针对原曲自带混响）---
    if args.deecho:
        try:
            vocals_final = deecho(vocals_final, output_dir, overlap=args.overlap)
        except Exception as e:
            print(f"\n❌ 阶段 D 失败: {e}")
            sys.exit(1)

    # --- 汇总 ---
    print("\n" + "=" * 60)
    print("  ✅ 处理完成！输出文件：")
    print(f"     人声: {vocals_final}")
    if args.noise_reduce:
        print(f"     人声(降噪前): {vocals_raw}")
    if instrumental_file:
        print(f"     伴奏: {instrumental_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
