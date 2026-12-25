"""Whisper on Radio 本地控制台（现代化双模式 Tkinter 版）。

提供：
1. 载入与查看 .env 配置（密钥仅显示已配置/未配置，不回显明文）
2. 服务组件状态检查（Python 环境、FFmpeg、Ollama、DeepSeek 密钥）
3. 实时翻译模式：边播边译 / 流媒体 / 本机录音设备，使用 HY_MT_MODEL_FAST 低延迟出字
4. 离线批处理模式：后台执行 run_all.ps1 并实时显示阶段进度与日志
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT = Path(__file__).resolve().parent
RUN_ALL = ROOT / "run_all.ps1"
LIVE_SCRIPT = ROOT / "scripts" / "live_translate.py"
WORK_DIR = ROOT / "work"

PALETTE = {
    "bg": "#F3F5F8",
    "card": "#FFFFFF",
    "border": "#DCE2EC",
    "text": "#0F172A",
    "muted": "#64748B",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "danger": "#DC2626",
    "danger_hover": "#B91C1C",
    "success": "#059669",
    "warning": "#D97706",
    "sub_bg": "#F8FAFC",
    "log_bg": "#0F172A",
    "log_fg": "#E2E8F0",
}


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def resolve_setting(dotenv: dict[str, str], name: str, default: str = "") -> str:
    return os.environ.get(name) or dotenv.get(name) or default


def find_powershell() -> str:
    for candidate in ("pwsh", "powershell"):
        found = shutil.which(candidate)
        if found:
            return found
    return "powershell"


def detect_stage(line: str, current: str) -> str:
    if "01_get_audio" in line or "转换音频" in line or "ffmpeg" in line.lower():
        return "阶段 1/5：音频准备"
    if "01b_diarize_speakers" in line or "说话人分析" in line:
        return "阶段 2/5：说话人分析"
    if "02_transcribe_srt" in line or "加载模型" in line or "转录" in line:
        return "阶段 3/5：日语转录"
    if "混元翻译" in line or "03_translate_srt" in line or "Ollama" in line:
        return "阶段 4/5：中文初译"
    if "04_proofread_srt" in line or "校对" in line or "DeepSeek" in line:
        return "阶段 5/5：DeepSeek 校对"
    return current


class SubtitleOverlay(tk.Toplevel):
    """置顶透明悬浮双语字幕窗口，用于实时观看视频时不遮挡画面。"""

    TRANSPARENT_KEY = "#010203"

    def __init__(self, master: tk.Tk, on_close) -> None:
        super().__init__(master)
        self._on_close = on_close
        self._drag_x = 0
        self._drag_y = 0
        self._pure_transparent = tk.BooleanVar(value=False)
        self._alpha = 0.78
        self._history: list[dict[str, object]] = []
        self._draft_text = ""

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.configure(bg="#0B1120")

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        w = min(920, max(620, int(sw * 0.62)))
        h = 165
        x = (sw - w) // 2
        y = max(40, sh - h - 90)
        self.geometry(f"{w}x{h}+{x}+{y}")

        # 顶部精简拖拽与控制条
        self.topbar = tk.Frame(self, bg="#1E293B", height=26)
        self.topbar.pack(fill=tk.X, side=tk.TOP)

        self.lbl_grip = tk.Label(
            self.topbar, text="⠿ 拖拽移动 · 实时悬浮字幕",
            bg="#1E293B", fg="#94A3B8", font=("Microsoft YaHei UI", 8),
        )
        self.lbl_grip.pack(side=tk.LEFT, padx=8, pady=2)

        btn_cfg = dict(bg="#334155", fg="#E2E8F0", bd=0, relief="flat",
                       font=("Microsoft YaHei UI", 8), padx=6, pady=1, cursor="hand2")
        tk.Button(self.topbar, text="✕", command=self.close,
                  bg="#991B1B", fg="#FFFFFF", bd=0, relief="flat",
                  font=("Microsoft YaHei UI", 8, "bold"), padx=7, pady=1, cursor="hand2").pack(side=tk.RIGHT, padx=4, pady=2)
        tk.Button(self.topbar, text="透明+", command=lambda: self._adjust_alpha(-0.1), **btn_cfg).pack(
            side=tk.RIGHT, padx=2, pady=2)
        tk.Button(self.topbar, text="透明-", command=lambda: self._adjust_alpha(0.1), **btn_cfg).pack(
            side=tk.RIGHT, padx=2, pady=2)
        self.chk_pure = tk.Checkbutton(
            self.topbar, text="纯透明无底色", variable=self._pure_transparent,
            command=self._apply_transparency, bg="#1E293B", fg="#E2E8F0",
            selectcolor="#0F172A", activebackground="#1E293B", activeforeground="#FFFFFF",
            font=("Microsoft YaHei UI", 8), bd=0,
        )
        if sys.platform == "win32":
            self.chk_pure.pack(side=tk.RIGHT, padx=6)

        # 字幕内容区
        self.body = tk.Frame(self, bg="#0B1120", padx=16, pady=8)
        self.body.pack(fill=tk.BOTH, expand=True)

        self.lbl_ja = tk.Label(
            self.body, text="等待实时日语识别...",
            bg="#0B1120", fg="#F8FAFC", font=("Microsoft YaHei UI", 13, "bold"),
            justify=tk.CENTER, anchor="center", wraplength=w - 40,
        )
        self.lbl_ja.pack(fill=tk.X, pady=(2, 4))

        self.lbl_zh = tk.Label(
            self.body, text="",
            bg="#0B1120", fg="#38BDF8", font=("Microsoft YaHei UI", 15, "bold"),
            justify=tk.CENTER, anchor="center", wraplength=w - 40,
        )
        self.lbl_zh.pack(fill=tk.X, pady=(0, 4))

        self.lbl_draft = tk.Label(
            self.body, text="",
            bg="#0B1120", fg="#94A3B8", font=("Microsoft YaHei UI", 10, "italic"),
            justify=tk.CENTER, anchor="center", wraplength=w - 40,
        )
        self.lbl_draft.pack(fill=tk.X)

        for widget in (self, self.topbar, self.lbl_grip, self.body, self.lbl_ja, self.lbl_zh, self.lbl_draft):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)
        self.bind("<Configure>", self._on_resize)
        self._apply_transparency()

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x_root - self.winfo_x()
        self._drag_y = event.y_root - self.winfo_y()

    def _on_drag(self, event: tk.Event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.geometry(f"+{x}+{y}")

    def _on_resize(self, event: tk.Event) -> None:
        wrap = max(320, event.width - 40)
        self.lbl_ja.configure(wraplength=wrap)
        self.lbl_zh.configure(wraplength=wrap)
        self.lbl_draft.configure(wraplength=wrap)

    def _adjust_alpha(self, delta: float) -> None:
        self._alpha = max(0.25, min(0.95, round(self._alpha + delta, 2)))
        if not self._pure_transparent.get():
            self.attributes("-alpha", self._alpha)

    def _apply_transparency(self) -> None:
        pure = self._pure_transparent.get() and sys.platform == "win32"
        bg = self.TRANSPARENT_KEY if pure else "#0B1120"
        self.configure(bg=bg)
        self.body.configure(bg=bg)
        self.lbl_ja.configure(bg=bg)
        self.lbl_zh.configure(bg=bg)
        self.lbl_draft.configure(bg=bg)
        if sys.platform == "win32":
            if pure:
                self.attributes("-alpha", 1.0)
                self.attributes("-transparentcolor", self.TRANSPARENT_KEY)
            else:
                self.attributes("-transparentcolor", "")
                self.attributes("-alpha", self._alpha)
        else:
            self.attributes("-alpha", self._alpha)

    def set_draft(self, ja: str) -> None:
        self._draft_text = ja.strip()
        self.lbl_draft.configure(text=f"… {self._draft_text}" if self._draft_text else "")

    def add_final(self, cue_id: int, ja: str) -> None:
        self._draft_text = ""
        self._history.append({"cue_id": cue_id, "ja": ja.strip(), "zh": "翻译中..."})
        if len(self._history) > 2:
            self._history.pop(0)
        self._refresh()

    def set_translation(self, cue_id: int, zh: str) -> None:
        for item in self._history:
            if item["cue_id"] == cue_id:
                item["zh"] = zh.strip()
                break
        self._refresh()

    def apply_event(self, event: dict) -> None:
        """Apply a structured ASR/subtitle JSON event keyed by ``cue_id``."""
        if not isinstance(event, dict):
            return
        etype = event.get("type")
        if etype == "draft":
            self.set_draft(str(event.get("ja") or event.get("text") or ""))
        elif etype in ("final", "cue"):
            cue = event.get("cue") if isinstance(event.get("cue"), dict) else event
            cue_id = cue.get("cue_id", event.get("cue_id"))
            ja = cue.get("ja") or cue.get("text")
            if cue_id is not None and ja is not None:
                self.add_final(int(cue_id), str(ja))
        elif etype in ("translation", "translation_delta"):
            cue_id = event.get("cue_id")
            zh = event.get("zh")
            if cue_id is not None and zh is not None:
                self.set_translation(int(cue_id), str(zh))
        elif etype == "clear":
            self.clear()

    def clear(self) -> None:
        self._history.clear()
        self._draft_text = ""
        self.lbl_ja.configure(text="等待实时日语识别...")
        self.lbl_zh.configure(text="")
        self.lbl_draft.configure(text="")

    def _refresh(self) -> None:
        if not self._history:
            return
        latest = self._history[-1]
        self.lbl_ja.configure(text=str(latest["ja"]))
        self.lbl_zh.configure(text=str(latest["zh"]))
        self.lbl_draft.configure(text=f"… {self._draft_text}" if self._draft_text else "")

    def close(self) -> None:
        self._on_close()
        self.destroy()


class RadioConsoleApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Whisper on Radio · 日语广播实时翻译与字幕控制台")
        self.geometry("1120x820")
        self.minsize(960, 700)
        self.configure(bg=PALETTE["bg"])

        self.log_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.worker: threading.Thread | None = None

        self.live_process: subprocess.Popen[str] | None = None
        self.live_worker: threading.Thread | None = None
        self.live_saved_paths: dict[str, str] = {}
        self.live_cue_marks: dict[int, tuple[str, str]] = {}
        self._live_cues: dict[int, dict] = {}
        self._live_gpu_parts: dict[str, str] = {"asr": "-", "llm": "-"}
        self.overlay: SubtitleOverlay | None = None
        self.dotenv: dict[str, str] = {}

        self._setup_styles()
        self._init_vars()
        self._build_ui()
        self.reload_config()
        self.check_services()
        self.after(80, self._poll_queue)

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        font_base = ("Microsoft YaHei UI", 9)
        font_bold = ("Microsoft YaHei UI", 9, "bold")
        font_title = ("Microsoft YaHei UI", 14, "bold")

        style.configure(".", font=font_base, background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["card"], relief="flat")
        style.configure("CardBorder.TFrame", background=PALETTE["border"])
        style.configure("HeaderTitle.TLabel", font=font_title, background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("HeaderSub.TLabel", font=font_base, background=PALETTE["bg"], foreground=PALETTE["muted"])
        style.configure("CardTitle.TLabel", font=font_bold, background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Card.TLabel", font=font_base, background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Muted.TLabel", font=font_base, background=PALETTE["card"], foreground=PALETTE["muted"])
        style.configure("Card.TCheckbutton", background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Card.TRadiobutton", background=PALETTE["card"], foreground=PALETTE["text"])

        style.configure(
            "Primary.TButton",
            font=font_bold,
            background=PALETTE["accent"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(14, 7),
        )
        style.map("Primary.TButton",
                  background=[("active", PALETTE["accent_hover"]), ("disabled", "#94A3B8")],
                  foreground=[("disabled", "#F8FAFC")])

        style.configure(
            "Danger.TButton",
            font=font_bold,
            background=PALETTE["danger"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(12, 7),
        )
        style.map("Danger.TButton",
                  background=[("active", PALETTE["danger_hover"]), ("disabled", "#CBD5E1")],
                  foreground=[("disabled", "#F8FAFC")])

        style.configure(
            "Secondary.TButton",
            font=font_base,
            background="#E2E8F0",
            foreground=PALETTE["text"],
            borderwidth=0,
            padding=(10, 6),
        )
        style.map("Secondary.TButton", background=[("active", "#CBD5E1")])

        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure("TNotebook.Tab", font=font_bold, padding=(16, 8), background="#E2E8F0", foreground=PALETTE["muted"])
        style.map("TNotebook.Tab",
                  background=[("selected", PALETTE["card"])],
                  foreground=[("selected", PALETTE["accent"])])

        style.configure("Modern.Horizontal.TProgressbar",
                        troughcolor="#E2E8F0", background=PALETTE["accent"], thickness=8, borderwidth=0)

    def _make_card(self, parent: tk.Widget, title: str | None = None,
                   padding: tuple[int, int] = (14, 10)) -> ttk.Frame:
        outer = ttk.Frame(parent, style="CardBorder.TFrame", padding=1)
        inner = ttk.Frame(outer, style="Card.TFrame", padding=padding)
        inner.pack(fill=tk.BOTH, expand=True)
        if title:
            ttk.Label(inner, text=title, style="CardTitle.TLabel").pack(anchor=tk.W, pady=(0, 8))
        return inner

    def _init_vars(self) -> None:
        # 批处理变量
        self.var_audio = tk.StringVar()
        self.var_terms = tk.StringVar()
        self.var_ref = tk.StringVar()
        self.var_prompt = tk.StringVar()
        self.var_lyrics = tk.StringVar()

        self.var_backend = tk.StringVar(value="whisper")
        self.var_thinking = tk.StringVar(value="auto")
        self.var_diarize = tk.BooleanVar(value=False)
        self.var_num_speakers = tk.StringVar(value="2")
        self.var_speaker_cast = tk.StringVar()
        self.var_no_qwen_assist = tk.BooleanVar(value=False)
        self.var_offline_qwen = tk.BooleanVar(value=False)

        # 实时翻译变量
        self.var_live_source_type = tk.StringVar(value="loopback")
        self.var_live_source = tk.StringVar()
        self.var_live_window = tk.StringVar(value="6")
        self.var_live_overlap = tk.StringVar(value="2")
        self.var_live_pace = tk.StringVar(value="1.0")
        self.var_live_beam = tk.StringVar(value="1")
        self.var_live_asr_gpu = tk.BooleanVar(value=True)
        self.var_live_llm_gpu = tk.BooleanVar(value=True)
        self.var_live_gpu_status = tk.StringVar(value="ASR - | LLM -")
        self.var_live_autoscroll = tk.BooleanVar(value=True)
        self.var_live_overlay_auto = tk.BooleanVar(value=False)
        self.var_live_status = tk.StringVar(value="空闲")
        self.var_live_audio_sec = tk.StringVar(value="0.0s")
        self.var_live_asr_ms = tk.StringVar(value="-")
        self.var_live_trans_ms = tk.StringVar(value="-")
        self.var_live_queue = tk.StringVar(value="0")

        # 共享配置与状态
        self.var_main_py = tk.StringVar()
        self.var_qwen_py = tk.StringVar()
        self.var_ollama_host = tk.StringVar()
        self.var_hy_model = tk.StringVar()
        self.var_hy_model_fast = tk.StringVar()
        self.var_deepseek_key_state = tk.StringVar(value="未检测")

        self.var_status_main_py = tk.StringVar(value="检测中...")
        self.var_status_qwen_py = tk.StringVar(value="检测中...")
        self.var_status_ffmpeg = tk.StringVar(value="检测中...")
        self.var_status_ollama = tk.StringVar(value="检测中...")
        self.var_status_deepseek = tk.StringVar(value="检测中...")

        self.var_stage = tk.StringVar(value="空闲")
        self.status_labels: dict[str, tk.Label] = {}

    def _build_ui(self) -> None:
        container = ttk.Frame(self, style="App.TFrame", padding=(16, 12))
        container.pack(fill=tk.BOTH, expand=True)

        # 顶部标题与服务状态栏
        header = ttk.Frame(container, style="App.TFrame")
        header.pack(fill=tk.X, pady=(0, 10))

        title_col = ttk.Frame(header, style="App.TFrame")
        title_col.pack(side=tk.LEFT)
        ttk.Label(title_col, text="Whisper on Radio", style="HeaderTitle.TLabel").pack(anchor=tk.W)
        ttk.Label(title_col, text="日语广播转录 · HY_MT_MODEL_FAST 实时翻译 · DeepSeek 双语校对",
                  style="HeaderSub.TLabel").pack(anchor=tk.W)

        btn_col = ttk.Frame(header, style="App.TFrame")
        btn_col.pack(side=tk.RIGHT)
        ttk.Button(btn_col, text="重载 .env", style="Secondary.TButton", command=self.reload_config).pack(
            side=tk.RIGHT, padx=(6, 0))
        ttk.Button(btn_col, text="刷新状态", style="Secondary.TButton", command=self.check_services).pack(
            side=tk.RIGHT)

        # 服务状态胶囊卡片
        status_card = self._make_card(container, padding=(12, 8))
        status_card.master.pack(fill=tk.X, pady=(0, 10))

        items = [
            ("main", "主 Python", self.var_status_main_py),
            ("qwen", "Qwen Python", self.var_status_qwen_py),
            ("ffmpeg", "FFmpeg", self.var_status_ffmpeg),
            ("ollama", "Ollama", self.var_status_ollama),
            ("deepseek", "DeepSeek", self.var_status_deepseek),
        ]
        for idx, (key, label, var) in enumerate(items):
            cell = ttk.Frame(status_card, style="Card.TFrame")
            cell.pack(side=tk.LEFT, padx=(0, 18))
            ttk.Label(cell, text=f"{label}:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 4))
            lbl = tk.Label(cell, textvariable=var, bg=PALETTE["card"], fg=PALETTE["muted"],
                           font=("Microsoft YaHei UI", 9, "bold"))
            lbl.pack(side=tk.LEFT)
            self.status_labels[key] = lbl

        # 模式切换 Notebook
        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_live = ttk.Frame(self.notebook, style="App.TFrame", padding=(0, 8, 0, 0))
        self.tab_batch = ttk.Frame(self.notebook, style="App.TFrame", padding=(0, 8, 0, 0))
        self.notebook.add(self.tab_live, text="  实时翻译 (Live)  ")
        self.notebook.add(self.tab_batch, text="  离线批处理 (Batch)  ")

        self._build_live_tab(self.tab_live)
        self._build_batch_tab(self.tab_batch)

    def _build_live_tab(self, parent: ttk.Frame) -> None:
        # 1. 音频源与实时参数卡片
        src_card = self._make_card(parent, title="实时节目源与参数", padding=(14, 10))
        src_card.master.pack(fill=tk.X, pady=(0, 10))

        mode_row = ttk.Frame(src_card, style="Card.TFrame")
        mode_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(mode_row, text="输入模式:", style="Card.TLabel", width=12).pack(side=tk.LEFT)
        for val, text in (
            ("loopback", "系统播放音频 (仅系统声音)"),
            ("file", "本地文件 (边播边译)"),
            ("stream", "网络流 URL"),
            ("device", "本机录音设备"),
            ("json", "ASR JSON 回放"),
        ):
            ttk.Radiobutton(mode_row, text=text, value=val, variable=self.var_live_source_type,
                            style="Card.TRadiobutton", command=self._on_live_source_type_change).pack(
                side=tk.LEFT, padx=(0, 12))

        input_row = ttk.Frame(src_card, style="Card.TFrame")
        input_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(input_row, text="音频源:", style="Card.TLabel", width=12).pack(side=tk.LEFT)
        self.live_source_combo = ttk.Combobox(input_row, textvariable=self.var_live_source)
        self.live_source_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.btn_live_browse = ttk.Button(input_row, text="选择文件...", style="Secondary.TButton",
                                          command=self._pick_live_source)
        self.btn_live_browse.pack(side=tk.LEFT)

        opt_row = ttk.Frame(src_card, style="Card.TFrame")
        opt_row.pack(fill=tk.X)
        ttk.Label(opt_row, text="快速翻译模型:", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Label(opt_row, textvariable=self.var_hy_model_fast, style="CardTitle.TLabel",
                  foreground=PALETTE["accent"]).pack(side=tk.LEFT, padx=(4, 18))

        ttk.Label(opt_row, text="窗口(秒):", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(opt_row, textvariable=self.var_live_window, width=5).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(opt_row, text="重叠(秒):", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(opt_row, textvariable=self.var_live_overlap, width=5).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(opt_row, text="Beam:", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(opt_row, textvariable=self.var_live_beam, width=4).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(opt_row, text="文件倍速(0=全速):", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Entry(opt_row, textvariable=self.var_live_pace, width=5).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(opt_row, text="术语表/参考资料复用 Batch 页设置", style="Muted.TLabel").pack(side=tk.RIGHT)

        gpu_row = ttk.Frame(src_card, style="Card.TFrame")
        gpu_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(gpu_row, text="GPU 加速:", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Checkbutton(gpu_row, text="ASR (Whisper) 使用 GPU", variable=self.var_live_asr_gpu,
                        style="Card.TCheckbutton").pack(side=tk.LEFT, padx=(8, 12))
        ttk.Checkbutton(gpu_row, text="翻译 LLM (Ollama) 使用 GPU", variable=self.var_live_llm_gpu,
                        style="Card.TCheckbutton").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(gpu_row, text="实际运行:", style="Muted.TLabel").pack(side=tk.LEFT)
        self.lbl_live_gpu = ttk.Label(
            gpu_row, textvariable=self.var_live_gpu_status, style="CardTitle.TLabel",
            foreground=PALETTE["muted"],
        )
        self.lbl_live_gpu.pack(side=tk.LEFT, padx=(4, 0))

        # 2. 控制栏与实时指标
        ctrl_card = self._make_card(parent, padding=(14, 8))
        ctrl_card.master.pack(fill=tk.X, pady=(0, 10))

        self.btn_live_start = ttk.Button(ctrl_card, text="▶ 开始实时翻译", style="Primary.TButton",
                                         command=self.start_live)
        self.btn_live_start.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_live_stop = ttk.Button(ctrl_card, text="■ 停止", style="Danger.TButton",
                                        command=self.stop_live, state=tk.DISABLED)
        self.btn_live_stop.pack(side=tk.LEFT, padx=(0, 14))

        for label, var in (
            ("状态", self.var_live_status),
            ("音频进度", self.var_live_audio_sec),
            ("ASR耗时", self.var_live_asr_ms),
            ("翻译延时(首/总)", self.var_live_trans_ms),
            ("队列积压", self.var_live_queue),
        ):
            ttk.Label(ctrl_card, text=f"{label}:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(4, 2))
            ttk.Label(ctrl_card, textvariable=var, style="CardTitle.TLabel").pack(side=tk.LEFT, padx=(0, 10))

        ttk.Button(ctrl_card, text="打开双语 SRT", style="Secondary.TButton",
                   command=self.open_live_srt).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(ctrl_card, text="清空字幕", style="Secondary.TButton",
                   command=self.clear_live_subtitles).pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_overlay = ttk.Button(ctrl_card, text="透明悬浮字幕", style="Secondary.TButton",
                                      command=self.toggle_overlay)
        self.btn_overlay.pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Checkbutton(ctrl_card, text="启动时悬浮", variable=self.var_live_overlay_auto,
                        style="Card.TCheckbutton").pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Checkbutton(ctrl_card, text="自动滚动", variable=self.var_live_autoscroll,
                        style="Card.TCheckbutton").pack(side=tk.RIGHT, padx=(0, 6))

        # 3. 实时双语字幕主面板 + 底部精简状态日志
        sub_card = self._make_card(parent, title="实时双语字幕（[临时] 仅预览，[定稿] 自动送入快速翻译）", padding=(14, 10))
        sub_card.master.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.live_text = scrolledtext.ScrolledText(
            sub_card, wrap=tk.WORD, font=("Microsoft YaHei UI", 11),
            bg=PALETTE["sub_bg"], fg=PALETTE["text"], relief="flat",
            padx=12, pady=10, state=tk.DISABLED,
        )
        self.live_text.pack(fill=tk.BOTH, expand=True)
        self.live_text.tag_configure("ts", font=("Consolas", 9), foreground=PALETTE["muted"])
        self.live_text.tag_configure("ja", font=("Microsoft YaHei UI", 11, "bold"), foreground=PALETTE["text"])
        self.live_text.tag_configure("zh", font=("Microsoft YaHei UI", 11), foreground=PALETTE["accent"])
        self.live_text.tag_configure("pending_zh", font=("Microsoft YaHei UI", 10, "italic"), foreground=PALETTE["muted"])
        self.live_text.tag_configure("draft", font=("Microsoft YaHei UI", 10, "italic"), foreground="#64748B")

        live_log_card = self._make_card(parent, padding=(10, 6))
        live_log_card.master.pack(fill=tk.X)
        live_log_head = ttk.Frame(live_log_card, style="Card.TFrame")
        live_log_head.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(live_log_head, text="实时日志", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Button(live_log_head, text="打开字幕 JSON", style="Secondary.TButton",
                   command=self.open_live_json).pack(side=tk.RIGHT)
        self.live_log = scrolledtext.ScrolledText(
            live_log_card, height=4, wrap=tk.WORD, font=("Consolas", 9),
            bg=PALETTE["log_bg"], fg=PALETTE["log_fg"], relief="flat", state=tk.DISABLED,
        )
        self.live_log.pack(fill=tk.X)

    def _build_batch_tab(self, parent: ttk.Frame) -> None:
        # 1. 音视频与辅助文件路径
        path_card = self._make_card(parent, title="音视频与辅助文件", padding=(14, 10))
        path_card.master.pack(fill=tk.X, pady=(0, 10))

        grid_frame = ttk.Frame(path_card, style="Card.TFrame")
        grid_frame.pack(fill=tk.X)
        self._add_file_row(grid_frame, 0, "音频/视频文件*", self.var_audio,
                           [("音视频文件", "*.mp3 *.wav *.aac *.m4a *.mp4 *.mkv *.flac"), ("所有文件", "*.*")])
        self._add_file_row(grid_frame, 1, "术语表 (JSON)", self.var_terms,
                           [("JSON 文件", "*.json"), ("所有文件", "*.*")])
        self._add_file_row(grid_frame, 2, "背景参考 (MD)", self.var_ref,
                           [("Markdown", "*.md"), ("所有文件", "*.*")])
        self._add_file_row(grid_frame, 3, "校对提示词 (MD)", self.var_prompt,
                           [("Markdown", "*.md"), ("所有文件", "*.*")])
        self._add_file_row(grid_frame, 4, "歌词参考 (LRC)", self.var_lyrics,
                           [("LRC 歌词", "*.lrc"), ("所有文件", "*.*")])
        grid_frame.columnconfigure(1, weight=1)

        # 2. 运行参数
        cfg_card = self._make_card(parent, title="批处理配置与运行参数（从 .env 读取）", padding=(14, 10))
        cfg_card.master.pack(fill=tk.X, pady=(0, 10))

        cfg_grid = ttk.Frame(cfg_card, style="Card.TFrame")
        cfg_grid.pack(fill=tk.X)

        ttk.Label(cfg_grid, text="ASR 后端:", style="Card.TLabel").grid(row=0, column=0, sticky=tk.W, padx=4, pady=3)
        ttk.Combobox(cfg_grid, textvariable=self.var_backend, values=("whisper", "qwen3"),
                     state="readonly", width=12).grid(row=0, column=1, sticky=tk.W, padx=4, pady=3)

        ttk.Label(cfg_grid, text="校对推理:", style="Card.TLabel").grid(row=0, column=2, sticky=tk.W, padx=4, pady=3)
        ttk.Combobox(cfg_grid, textvariable=self.var_thinking, values=("auto", "disabled"),
                     state="readonly", width=12).grid(row=0, column=3, sticky=tk.W, padx=4, pady=3)

        ttk.Checkbutton(cfg_grid, text="启用说话人分析 (-Diarize)", variable=self.var_diarize,
                        style="Card.TCheckbutton").grid(row=0, column=4, sticky=tk.W, padx=8, pady=3)
        ttk.Label(cfg_grid, text="人数:", style="Card.TLabel").grid(row=0, column=5, sticky=tk.W, padx=2)
        ttk.Entry(cfg_grid, textvariable=self.var_num_speakers, width=5).grid(row=0, column=6, sticky=tk.W, padx=2)

        ttk.Label(cfg_grid, text="出演名单:", style="Card.TLabel").grid(row=1, column=0, sticky=tk.W, padx=4, pady=3)
        ttk.Entry(cfg_grid, textvariable=self.var_speaker_cast, width=30).grid(
            row=1, column=1, columnspan=3, sticky=tk.EW, padx=4, pady=3)
        ttk.Checkbutton(cfg_grid, text="禁用 Qwen 辅助", variable=self.var_no_qwen_assist,
                        style="Card.TCheckbutton").grid(row=1, column=4, sticky=tk.W, padx=8, pady=3)
        ttk.Checkbutton(cfg_grid, text="离线 Qwen 缓存", variable=self.var_offline_qwen,
                        style="Card.TCheckbutton").grid(row=1, column=5, columnspan=2, sticky=tk.W, padx=4, pady=3)

        ttk.Label(cfg_grid, text="Ollama:", style="Muted.TLabel").grid(row=2, column=0, sticky=tk.W, padx=4, pady=3)
        ttk.Label(cfg_grid, textvariable=self.var_ollama_host, style="Card.TLabel").grid(
            row=2, column=1, columnspan=2, sticky=tk.W, padx=4)
        ttk.Label(cfg_grid, text="批处理初译模型:", style="Muted.TLabel").grid(row=2, column=3, sticky=tk.W, padx=4)
        ttk.Label(cfg_grid, textvariable=self.var_hy_model, style="Card.TLabel").grid(
            row=2, column=4, columnspan=3, sticky=tk.W, padx=4)
        cfg_grid.columnconfigure(2, weight=1)

        # 3. 控制栏与进度
        ctrl_card = self._make_card(parent, padding=(14, 8))
        ctrl_card.master.pack(fill=tk.X, pady=(0, 10))

        self.btn_run = ttk.Button(ctrl_card, text="▶ 开始批处理 (run_all.ps1)", style="Primary.TButton",
                                  command=self.start_pipeline)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_stop = ttk.Button(ctrl_card, text="■ 停止任务", style="Danger.TButton",
                                   command=self.stop_pipeline, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(ctrl_card, text="当前进度:", style="Muted.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(ctrl_card, textvariable=self.var_stage, style="CardTitle.TLabel").pack(side=tk.LEFT, padx=(0, 10))

        self.progress = ttk.Progressbar(ctrl_card, mode="indeterminate", length=180,
                                        style="Modern.Horizontal.TProgressbar")
        self.progress.pack(side=tk.LEFT, padx=(0, 12))

        ttk.Button(ctrl_card, text="VS Code 打开双语字幕", style="Secondary.TButton",
                   command=lambda: self.open_srt(".zh-ja.srt")).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ctrl_card, text="日文 SRT", style="Secondary.TButton",
                   command=lambda: self.open_srt(".ja.srt")).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ctrl_card, text="中文 SRT", style="Secondary.TButton",
                   command=lambda: self.open_srt(".zh.srt")).pack(side=tk.RIGHT, padx=(4, 0))

        # 4. 日志输出
        log_card = self._make_card(parent, title="运行日志", padding=(12, 8))
        log_card.master.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_card, wrap=tk.WORD, font=("Consolas", 9),
            bg=PALETTE["log_bg"], fg=PALETTE["log_fg"], relief="flat", state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _add_file_row(self, parent: ttk.Frame, row: int, label: str,
                      var: tk.StringVar, filetypes: list[tuple[str, str]]) -> None:
        ttk.Label(parent, text=label, style="Card.TLabel", width=16).grid(row=row, column=0, sticky=tk.W, padx=4, pady=3)
        ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky=tk.EW, padx=4, pady=3)
        ttk.Button(parent, text="浏览...", style="Secondary.TButton",
                   command=lambda: self._pick_file(var, filetypes)).grid(row=row, column=2, sticky=tk.E, padx=4, pady=3)

    def _pick_file(self, var: tk.StringVar, filetypes: list[tuple[str, str]]) -> None:
        chosen = filedialog.askopenfilename(initialdir=str(ROOT), filetypes=filetypes)
        if chosen:
            var.set(chosen)

    def _on_live_source_type_change(self) -> None:
        kind = self.var_live_source_type.get()
        if kind == "file":
            self.btn_live_browse.configure(text="选择文件...", state=tk.NORMAL)
            self.live_source_combo.configure(values=[])
        elif kind == "stream":
            self.btn_live_browse.configure(text="网络流无需浏览", state=tk.DISABLED)
            self.live_source_combo.configure(values=[])
        elif kind == "json":
            self.btn_live_browse.configure(text="选择 JSON...", state=tk.NORMAL)
            self.live_source_combo.configure(values=[])
        elif kind == "loopback":
            self.btn_live_browse.configure(text="刷新输出设备", state=tk.NORMAL)
            self.live_source_combo.configure(values=[])
            self._refresh_loopback_devices()
        else:
            self.btn_live_browse.configure(text="刷新设备", state=tk.NORMAL)
            self._refresh_dshow_devices()

    def _pick_live_source(self) -> None:
        kind = self.var_live_source_type.get()
        if kind == "file":
            self._pick_file(
                self.var_live_source,
                [("音视频文件", "*.mp3 *.wav *.aac *.m4a *.mp4 *.mkv *.flac"), ("所有文件", "*.*")],
            )
        elif kind == "json":
            self._pick_file(self.var_live_source, [("JSON 字幕", "*.json"), ("所有文件", "*.*")])
        elif kind == "loopback":
            self._refresh_loopback_devices()
        elif kind == "device":
            self._refresh_dshow_devices()

    def _refresh_loopback_devices(self) -> None:
        main_py = self.var_main_py.get()
        if not Path(main_py).is_file() or not LIVE_SCRIPT.is_file():
            return

        def worker() -> None:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [main_py, str(LIVE_SCRIPT), "--list-loopback"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            devs = [d.strip() for d in proc.stdout.splitlines() if d.strip()]
            self.log_queue.put(("loopback_devices", devs))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_dshow_devices(self) -> None:
        main_py = self.var_main_py.get()
        if not Path(main_py).is_file() or not LIVE_SCRIPT.is_file():
            return

        def worker() -> None:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.run(
                [main_py, str(LIVE_SCRIPT), "--list-devices"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            devs = [d.strip() for d in proc.stdout.splitlines() if d.strip()]
            self.log_queue.put(("devices", devs))

        threading.Thread(target=worker, daemon=True).start()

    def append_log(self, text: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def append_live_log(self, text: str) -> None:
        self.live_log.configure(state=tk.NORMAL)
        self.live_log.insert(tk.END, text)
        self.live_log.see(tk.END)
        self.live_log.configure(state=tk.DISABLED)

    def _update_gpu_status(self) -> None:
        self.var_live_gpu_status.set(
            f"ASR {self._live_gpu_parts['asr']} | LLM {self._live_gpu_parts['llm']}"
        )
        asr = self._live_gpu_parts["asr"]
        llm = self._live_gpu_parts["llm"]
        if asr == "-" and llm == "-":
            color = PALETTE["muted"]
        elif asr == "GPU" and llm == "GPU":
            color = PALETTE["success"]
        else:
            color = PALETTE["warning"]
        try:
            self.lbl_live_gpu.configure(foreground=color)
        except tk.TclError:
            pass

    def clear_live_subtitles(self) -> None:
        self.live_cue_marks.clear()
        self._live_cues.clear()
        self.live_text.configure(state=tk.NORMAL)
        self.live_text.delete("1.0", tk.END)
        self.live_text.configure(state=tk.DISABLED)
        if self.overlay is not None:
            self.overlay.clear()

    def toggle_overlay(self) -> None:
        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None
            return
        self.overlay = SubtitleOverlay(self, on_close=self._on_overlay_closed)

    def _on_overlay_closed(self) -> None:
        self.overlay = None

    def _render_live_draft(self, start: float, end: float, ja: str) -> None:
        self.live_text.configure(state=tk.NORMAL)
        try:
            self.live_text.delete("draft_start", "draft_end")
        except tk.TclError:
            pass
        self.live_text.mark_set("draft_start", tk.END)
        self.live_text.mark_gravity("draft_start", tk.LEFT)
        self.live_text.insert(tk.END, f"[临时 {start:.1f}s-{end:.1f}s] {ja}\n", "draft")
        self.live_text.mark_set("draft_end", tk.END)
        self.live_text.mark_gravity("draft_end", tk.RIGHT)
        if self.var_live_autoscroll.get():
            self.live_text.see(tk.END)
        self.live_text.configure(state=tk.DISABLED)

    def _render_live_final(self, cue_id: int, start: float, end: float, ja: str) -> None:
        self.live_text.configure(state=tk.NORMAL)
        try:
            self.live_text.delete("draft_start", "draft_end")
        except tk.TclError:
            pass
        self.live_text.insert(tk.END, f"[定稿 #{cue_id}  {start:.1f}s → {end:.1f}s]\n", "ts")
        self.live_text.insert(tk.END, f"JA  {ja}\n", "ja")

        mark_start = f"zh_start_{cue_id}"
        mark_end = f"zh_end_{cue_id}"
        self.live_text.mark_set(mark_start, tk.END)
        self.live_text.mark_gravity(mark_start, tk.LEFT)
        self.live_text.insert(tk.END, "ZH  翻译中...\n\n", "pending_zh")
        self.live_text.mark_set(mark_end, tk.END)
        self.live_text.mark_gravity(mark_end, tk.RIGHT)
        self.live_cue_marks[cue_id] = (mark_start, mark_end)

        if self.var_live_autoscroll.get():
            self.live_text.see(tk.END)
        self.live_text.configure(state=tk.DISABLED)

    def _render_live_translation(self, cue_id: int, zh: str) -> None:
        marks = self.live_cue_marks.get(cue_id)
        if not marks:
            return
        mark_start, mark_end = marks
        self.live_text.configure(state=tk.NORMAL)
        try:
            self.live_text.delete(mark_start, mark_end)
            self.live_text.insert(mark_start, f"ZH  {zh}\n\n", "zh")
        except tk.TclError:
            pass
        if self.var_live_autoscroll.get():
            self.live_text.see(tk.END)
        self.live_text.configure(state=tk.DISABLED)

    def reload_config(self) -> None:
        self.dotenv = parse_dotenv(ROOT / ".env")
        self.var_main_py.set(resolve_setting(self.dotenv, "MAIN_PYTHON", r"G:\Python\venv-whisper-radio\Scripts\python.exe"))
        self.var_qwen_py.set(resolve_setting(self.dotenv, "QWEN_PYTHON", r"G:\Python\venv-qwen-asr\Scripts\python.exe"))
        self.var_ollama_host.set(resolve_setting(self.dotenv, "OLLAMA_HOST_URL", "http://127.0.0.1:11434"))
        hy_model = resolve_setting(self.dotenv, "HY_MT_MODEL", "hy-mt1.5:7b")
        hy_fast = resolve_setting(self.dotenv, "HY_MT_MODEL_FAST", hy_model)
        self.var_hy_model.set(hy_model)
        self.var_hy_model_fast.set(hy_fast)
        self.var_backend.set(resolve_setting(self.dotenv, "ASR_BACKEND", "whisper"))
        self.var_thinking.set(resolve_setting(self.dotenv, "PROOFREAD_THINKING", "auto"))
        self.var_diarize.set(resolve_setting(self.dotenv, "DIARIZE_SPEAKERS", "0") == "1")
        self.var_live_beam.set(resolve_setting(self.dotenv, "WHISPER_BEAM_SIZE", "1"))
        whisper_dev = resolve_setting(self.dotenv, "WHISPER_DEVICE", "auto").strip().lower()
        self.var_live_asr_gpu.set(whisper_dev != "cpu")
        ollama_gpu = resolve_setting(self.dotenv, "OLLAMA_NUM_GPU", "auto").strip().lower()
        self.var_live_llm_gpu.set(ollama_gpu not in ("0", "cpu", "off", "disable"))
        has_key = bool(resolve_setting(self.dotenv, "DEEPSEEK_API_KEY", ""))
        self.var_deepseek_key_state.set("已配置" if has_key else "未配置")
        self._on_live_source_type_change()
        self.check_services()

    def check_services(self) -> None:
        main_py = self.var_main_py.get()
        qwen_py = self.var_qwen_py.get()
        ollama_host = self.var_ollama_host.get().rstrip("/")
        has_key = bool(resolve_setting(self.dotenv, "DEEPSEEK_API_KEY", ""))

        def worker() -> None:
            main_ok = Path(main_py).is_file()
            qwen_ok = Path(qwen_py).is_file()
            ffmpeg_ok = shutil.which("ffmpeg") is not None
            ollama_ok = False
            try:
                with urllib.request.urlopen(f"{ollama_host}/api/version", timeout=2) as resp:
                    ollama_ok = resp.status == 200
            except (urllib.error.URLError, TimeoutError, ValueError):
                ollama_ok = False

            self.log_queue.put(("status", {
                "main": ("就绪" if main_ok else "缺失", main_ok),
                "qwen": ("就绪" if qwen_ok else "未安装", qwen_ok),
                "ffmpeg": ("就绪" if ffmpeg_ok else "缺失", ffmpeg_ok),
                "ollama": ("运行中" if ollama_ok else "未运行(可自启)", "ok" if ollama_ok else "warn"),
                "deepseek": ("已配置" if has_key else "未配置", has_key),
            }))

        threading.Thread(target=worker, daemon=True).start()

    def start_live(self) -> None:
        if self.live_process is not None:
            return
        src = self.var_live_source.get().strip()
        src_type = self.var_live_source_type.get()
        if src_type == "loopback":
            if not src or src.lower().startswith("default") or "默认系统输出" in src:
                src = "default"
        else:
            if not src:
                messagebox.showwarning("缺少输入", "请先填写或选择实时音频源。")
                return
            if src_type in ("file", "json") and not Path(src).is_file():
                messagebox.showwarning("文件不存在", f"找不到输入文件: {src}")
                return
        main_py = self.var_main_py.get()
        if not Path(main_py).is_file() or not LIVE_SCRIPT.is_file():
            messagebox.showerror("环境缺失", "找不到主 Python 环境或 live_translate.py。")
            return

        cmd = [
            main_py, str(LIVE_SCRIPT), src,
            "--source-type", src_type,
            "--window-seconds", self.var_live_window.get().strip() or "6",
            "--overlap-seconds", self.var_live_overlap.get().strip() or "2",
            "--beam-size", self.var_live_beam.get().strip() or "1",
            "--pace", self.var_live_pace.get().strip() or "1.0",
            "--device", "cuda" if self.var_live_asr_gpu.get() else "cpu",
            "--ollama-num-gpu", "99" if self.var_live_llm_gpu.get() else "0",
            "--emit-events",
        ]
        if self.var_terms.get().strip():
            cmd += ["--terms-file", self.var_terms.get().strip()]
        if self.var_ref.get().strip():
            cmd += ["--reference-file", self.var_ref.get().strip()]

        self.clear_live_subtitles()
        self.live_saved_paths.clear()
        self._live_gpu_parts = {"asr": "-", "llm": "-"}
        self._update_gpu_status()
        self.var_live_status.set("启动中...")
        self.var_live_audio_sec.set("0.0s")
        self.var_live_asr_ms.set("-")
        self.var_live_trans_ms.set("-")
        self.var_live_queue.set("0")
        self.btn_live_start.configure(state=tk.DISABLED)
        self.btn_live_stop.configure(state=tk.NORMAL)
        if self.var_live_overlay_auto.get() and self.overlay is None:
            self.toggle_overlay()
        self.append_live_log(f"启动实时翻译: {' '.join(cmd)}\n")

        def run_live() -> None:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.live_process = proc

                def read_err() -> None:
                    assert proc.stderr is not None
                    for line in proc.stderr:
                        self.log_queue.put(("live_log", line))

                err_t = threading.Thread(target=read_err, daemon=True)
                err_t.start()

                assert proc.stdout is not None
                for line in proc.stdout:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                        self.log_queue.put(("live_event", evt))
                    except json.JSONDecodeError:
                        self.log_queue.put(("live_log", line + "\n"))

                err_t.join(timeout=2)
                code = proc.wait()
                self.log_queue.put(("live_done", code))
            except Exception as exc:
                self.log_queue.put(("live_error", str(exc)))

        self.live_worker = threading.Thread(target=run_live, daemon=True)
        self.live_worker.start()

    def stop_live(self) -> None:
        proc = self.live_process
        if proc is None:
            return
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True, check=False)
            else:
                proc.terminate()
            self.append_live_log("[已请求停止实时翻译]\n")
        except Exception as exc:
            self.append_live_log(f"[停止失败: {exc}]\n")

    def open_live_srt(self) -> None:
        target = self.live_saved_paths.get("bilingual") or self.live_saved_paths.get("ja")
        if not target or not Path(target).is_file():
            messagebox.showinfo("未生成字幕", "当前实时会话尚未生成 SRT 文件。")
            return
        code_cmd = shutil.which("code")
        if code_cmd:
            subprocess.Popen([code_cmd, target],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.startfile(target)  # type: ignore[attr-defined]

    def open_live_json(self) -> None:
        target = self.live_saved_paths.get("json")
        if not target or not Path(target).is_file():
            messagebox.showinfo("未生成 JSON", "当前实时会话尚未生成 JSON 文件。")
            return
        code_cmd = shutil.which("code")
        if code_cmd:
            subprocess.Popen([code_cmd, target],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.startfile(target)  # type: ignore[attr-defined]

    def start_pipeline(self) -> None:
        if self.process is not None:
            return
        audio = self.var_audio.get().strip()
        if not audio or not Path(audio).is_file():
            messagebox.showwarning("缺少输入", "请先选择有效的音频或视频文件。")
            return
        if not RUN_ALL.is_file():
            messagebox.showerror("缺少脚本", f"找不到 {RUN_ALL}")
            return

        ps = find_powershell()
        cmd = [ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(RUN_ALL), "-Audio", audio]
        if self.var_terms.get().strip():
            cmd += ["-TermsFile", self.var_terms.get().strip()]
        if self.var_ref.get().strip():
            cmd += ["-ReferenceFile", self.var_ref.get().strip()]
        if self.var_prompt.get().strip():
            cmd += ["-PromptFile", self.var_prompt.get().strip()]
        if self.var_lyrics.get().strip():
            cmd += ["-LyricsReferenceFile", self.var_lyrics.get().strip()]

        cmd += ["-AsrBackend", self.var_backend.get(), "-ProofreadThinking", self.var_thinking.get()]
        if self.var_no_qwen_assist.get():
            cmd.append("-NoQwenAssist")
        if self.var_offline_qwen.get():
            cmd.append("-OfflineQwen")
        if self.var_diarize.get():
            cmd.append("-Diarize")
            if self.var_num_speakers.get().strip():
                cmd += ["-NumSpeakers", self.var_num_speakers.get().strip()]
            if self.var_speaker_cast.get().strip():
                cmd += ["-SpeakerCast", self.var_speaker_cast.get().strip()]

        self.log_text.configure(state=tk.NORMAL)
        self.log_text.delete("1.0", tk.END)
        self.log_text.configure(state=tk.DISABLED)

        self.var_stage.set("正在启动...")
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.progress.start(12)
        self.append_log(f"执行命令: {' '.join(cmd)}\n\n")

        def run_worker() -> None:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                self.process = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    self.log_queue.put(("log", line))
                code = proc.wait()
                self.log_queue.put(("done", code))
            except Exception as exc:
                self.log_queue.put(("error", str(exc)))

        self.worker = threading.Thread(target=run_worker, daemon=True)
        self.worker.start()

    def stop_pipeline(self) -> None:
        proc = self.process
        if proc is None:
            return
        try:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True, check=False)
            else:
                proc.terminate()
            self.append_log("\n[已请求终止任务]\n")
        except Exception as exc:
            self.append_log(f"\n[终止失败: {exc}]\n")

    def open_srt(self, suffix: str) -> None:
        audio = self.var_audio.get().strip()
        if not audio:
            messagebox.showinfo("提示", "请先选择音频文件，以便定位对应的字幕。")
            return
        stem = Path(audio).stem
        candidates = [
            WORK_DIR / f"{stem}{suffix}",
            Path(audio).with_name(f"{stem}{suffix}"),
        ]
        target = next((p for p in candidates if p.is_file()), None)
        if target is None:
            messagebox.showinfo("未找到字幕", f"尚未找到 {stem}{suffix}，请先运行对应步骤。")
            return

        code_cmd = shutil.which("code")
        if code_cmd:
            subprocess.Popen([code_cmd, str(target)],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.startfile(str(target))  # type: ignore[attr-defined]

    def _handle_live_event(self, payload: dict) -> None:
        """Apply JSON events from live_translate.py; cues are matched strictly by cue_id."""
        etype = payload.get("type")
        if etype == "status":
            self.var_live_status.set(str(payload.get("stage", "运行中")))
            self.append_live_log(f"[{payload.get('stage')}] {payload.get('message', '')}\n")
        elif etype == "draft":
            start = float(payload.get("start", 0.0))
            end = float(payload.get("end", 0.0))
            ja = str(payload.get("ja") or payload.get("text") or "")
            self._render_live_draft(start, end, ja)
            if self.overlay is not None:
                self.overlay.apply_event(payload)
        elif etype == "final":
            raw_cue = payload.get("cue") if isinstance(payload.get("cue"), dict) else {}
            cue_id = int(raw_cue.get("cue_id", payload.get("cue_id")))
            cue = {
                "cue_id": cue_id,
                "start": float(raw_cue.get("start", payload.get("start", 0.0))),
                "end": float(raw_cue.get("end", payload.get("end", 0.0))),
                "ja": str(raw_cue.get("ja", payload.get("ja", ""))),
                "zh": str(raw_cue.get("zh", "")),
                "status": str(raw_cue.get("status", "pending")),
                "avg_logprob": raw_cue.get("avg_logprob", payload.get("avg_logprob")),
                "source": str(raw_cue.get("source", "asr")),
            }
            self._live_cues[cue_id] = cue
            self._render_live_final(cue_id, cue["start"], cue["end"], cue["ja"])
            if self.overlay is not None:
                self.overlay.apply_event({
                    "type": "final", "cue_id": cue_id, "ja": cue["ja"],
                    "start": cue["start"], "end": cue["end"],
                })
        elif etype in ("translation_delta", "translation"):
            cue_id = int(payload["cue_id"])
            zh = str(payload.get("zh", ""))
            cue = self._live_cues.setdefault(cue_id, {
                "cue_id": cue_id,
                "ja": str(payload.get("ja", "")),
                "zh": "",
                "status": "pending",
            })
            if not cue.get("ja") and payload.get("ja"):
                cue["ja"] = str(payload["ja"])
            cue["zh"] = zh
            cue["status"] = "translated" if etype == "translation" else "translating"
            self._render_live_translation(cue_id, zh)
            if self.overlay is not None:
                self.overlay.apply_event(payload)
            if etype == "translation":
                first_ms = payload.get("first_token_ms")
                latency_ms = payload.get("latency_ms")
                if first_ms is not None:
                    self.var_live_trans_ms.set(f"{first_ms}/{latency_ms}ms")
                elif latency_ms is not None:
                    self.var_live_trans_ms.set(f"{latency_ms}ms")
                self.var_live_queue.set(str(payload.get("queue_depth", 0)))
        elif etype == "metrics":
            self.var_live_audio_sec.set(f"{payload['audio_sec']}s")
            self.var_live_asr_ms.set(f"{payload['asr_ms']}ms")
            self.var_live_queue.set(str(payload.get("queue_depth", 0)))
            asr_dev = str(payload.get("asr_device", ""))
            if asr_dev:
                self._live_gpu_parts["asr"] = "GPU" if "cuda" in asr_dev.lower() else "CPU"
                self._update_gpu_status()
        elif etype == "gpu":
            component = str(payload.get("component", ""))
            device = str(payload.get("device", "")).lower()
            if component == "asr":
                label = "GPU" if "cuda" in device else "CPU"
            elif device == "gpu":
                label = "GPU"
            elif device == "partial":
                label = "GPU(部分)"
            elif device == "cpu":
                label = "CPU"
            else:
                label = device or "?"
            if component in self._live_gpu_parts:
                self._live_gpu_parts[component] = label
            self._update_gpu_status()
            self.append_live_log(f"[GPU] {payload.get('message', '')}\n")
        elif etype == "saved":
            self.live_saved_paths = {
                k: v for k, v in payload.items()
                if k in ("ja", "zh", "bilingual", "json")
            }
        elif etype == "error":
            self.append_live_log(f"[错误] {payload.get('message', '')}\n")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "status" and isinstance(payload, dict):
                    mapping = {
                        "main": self.var_status_main_py,
                        "qwen": self.var_status_qwen_py,
                        "ffmpeg": self.var_status_ffmpeg,
                        "ollama": self.var_status_ollama,
                        "deepseek": self.var_status_deepseek,
                    }
                    for key, var in mapping.items():
                        text, state = payload[key]
                        var.set(text)
                        lbl = self.status_labels.get(key)
                        if lbl is not None:
                            color = (PALETTE["warning"] if state == "warn"
                                     else PALETTE["success"] if state else PALETTE["danger"])
                            lbl.configure(fg=color)
                elif kind == "devices" and isinstance(payload, list):
                    self.live_source_combo.configure(values=payload)
                    if payload and not self.var_live_source.get().strip():
                        self.var_live_source.set(payload[0])
                elif kind == "loopback_devices" and isinstance(payload, list):
                    default_label = "default (跟随系统默认输出)"
                    values = [default_label] + payload
                    self.live_source_combo.configure(values=values)
                    if self.var_live_source_type.get() == "loopback":
                        current = self.var_live_source.get().strip()
                        if not current or current not in values:
                            self.var_live_source.set(default_label)
                elif kind == "live_event" and isinstance(payload, dict):
                    self._handle_live_event(payload)
                elif kind == "live_log" and isinstance(payload, str):
                    self.append_live_log(payload)
                elif kind == "live_done":
                    self.live_process = None
                    self.btn_live_start.configure(state=tk.NORMAL)
                    self.btn_live_stop.configure(state=tk.DISABLED)
                    self.var_live_status.set("已完成" if payload == 0 else f"结束({payload})")
                elif kind == "live_error":
                    self.live_process = None
                    self.btn_live_start.configure(state=tk.NORMAL)
                    self.btn_live_stop.configure(state=tk.DISABLED)
                    self.var_live_status.set("启动失败")
                    self.append_live_log(f"[错误] {payload}\n")
                elif kind == "log" and isinstance(payload, str):
                    self.append_log(payload)
                    self.var_stage.set(detect_stage(payload, self.var_stage.get()))
                elif kind == "done":
                    self.progress.stop()
                    self.process = None
                    self.btn_run.configure(state=tk.NORMAL)
                    self.btn_stop.configure(state=tk.DISABLED)
                    if payload == 0:
                        self.var_stage.set("已完成")
                        self.append_log("\n=== 处理完成 ===\n")
                    else:
                        self.var_stage.set(f"失败 (退出码 {payload})")
                        self.append_log(f"\n=== 任务结束，退出码: {payload} ===\n")
                elif kind == "error":
                    self.progress.stop()
                    self.process = None
                    self.btn_run.configure(state=tk.NORMAL)
                    self.btn_stop.configure(state=tk.DISABLED)
                    self.var_stage.set("启动失败")
                    self.append_log(f"\n[错误] {payload}\n")
        except queue.Empty:
            pass
        self.after(80, self._poll_queue)


if __name__ == "__main__":
    app = RadioConsoleApp()
    app.mainloop()
