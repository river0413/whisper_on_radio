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
import ctypes
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

ROOT = Path(__file__).resolve().parent
RUN_ALL = ROOT / "run_all.ps1"
LIVE_SCRIPT = ROOT / "scripts" / "07_live_translate.py"
WORK_DIR = ROOT / "work"
WORK_SUBTITLES_DIR = WORK_DIR / "subtitles"
WORK_TEMP_DIR = WORK_DIR / "temp"
WORK_LIVE_DIR = WORK_DIR / "live"

PALETTE = {
    "bg": "#F3F6FA",
    "card": "#FFFFFF",
    "border": "#D9E2EF",
    "border_strong": "#B9C7DA",
    "text": "#0F172A",
    "muted": "#64748B",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_soft": "#EFF6FF",
    "danger": "#DC2626",
    "danger_hover": "#B91C1C",
    "success": "#059669",
    "success_soft": "#ECFDF5",
    "warning": "#D97706",
    "warning_soft": "#FFF7ED",
    "danger_soft": "#FEF2F2",
    "sub_bg": "#F8FAFC",
    "log_bg": "#0F172A",
    "log_fg": "#E2E8F0",
}

UI_FONT_FAMILY = "Microsoft YaHei UI"
MONO_FONT_FAMILY = "Consolas"


class _WinRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _WinMonitorInfo(ctypes.Structure):
    _fields_ = [
        ("cb_size", ctypes.c_ulong),
        ("monitor", _WinRect),
        ("work", _WinRect),
        ("flags", ctypes.c_ulong),
    ]


def _scaled(value: float, factor: float) -> int:
    return max(1, int(round(value * factor)))


def enable_windows_dpi_awareness() -> bool:
    """Enable Per-Monitor DPI awareness before Tk creates its first window."""
    if sys.platform != "win32":
        return False

    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        set_context = getattr(user32, "SetProcessDpiAwarenessContext", None)
        if set_context is not None:
            set_context.argtypes = [ctypes.c_void_p]
            set_context.restype = ctypes.c_bool
            if set_context(ctypes.c_void_p(-4)):
                return True

        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        set_awareness = getattr(shcore, "SetProcessDpiAwareness", None)
        if set_awareness is not None:
            set_awareness.argtypes = [ctypes.c_int]
            set_awareness.restype = ctypes.c_long
            return set_awareness(2) == 0
    except (AttributeError, OSError, TypeError):
        return False
    return False


def get_window_dpi(window: tk.Misc) -> float:
    if sys.platform == "win32":
        try:
            window.update_idletasks()
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            get_dpi = getattr(user32, "GetDpiForWindow", None)
            if get_dpi is not None:
                get_dpi.argtypes = [ctypes.c_void_p]
                get_dpi.restype = ctypes.c_uint
                dpi = int(get_dpi(ctypes.c_void_p(window.winfo_id())))
                if dpi > 0:
                    return float(dpi)
        except (AttributeError, OSError, TypeError, tk.TclError):
            pass
    try:
        return float(window.winfo_fpixels("1i"))
    except tk.TclError:
        return 96.0


def get_window_monitor_metrics(
    window: tk.Misc,
) -> tuple[tuple[int, int, int, int], float]:
    """Return the nearest monitor work area and the window's current DPI."""
    dpi = get_window_dpi(window)
    if sys.platform == "win32":
        try:
            window.update_idletasks()
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            monitor_from_window = getattr(user32, "MonitorFromWindow", None)
            get_monitor_info = getattr(user32, "GetMonitorInfoW", None)
            if monitor_from_window is not None and get_monitor_info is not None:
                monitor_from_window.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
                monitor_from_window.restype = ctypes.c_void_p
                get_monitor_info.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(_WinMonitorInfo),
                ]
                get_monitor_info.restype = ctypes.c_int
                monitor = monitor_from_window(
                    ctypes.c_void_p(window.winfo_id()),
                    ctypes.c_ulong(2),
                )
                info = _WinMonitorInfo()
                info.cb_size = ctypes.sizeof(_WinMonitorInfo)
                if monitor and get_monitor_info(monitor, ctypes.byref(info)):
                    return (
                        (
                            int(info.work.left),
                            int(info.work.top),
                            int(info.work.right),
                            int(info.work.bottom),
                        ),
                        dpi,
                    )
        except (AttributeError, OSError, TypeError, tk.TclError):
            pass

    try:
        return (
            (
                0,
                0,
                max(1, int(window.winfo_screenwidth())),
                max(1, int(window.winfo_screenheight())),
            ),
            dpi,
        )
    except tk.TclError:
        return (0, 0, 1, 1), dpi


def fit_window_to_display(
    screen_width: int,
    screen_height: int,
    dpi: float,
    *,
    base_width: int = 1120,
    base_height: int = 820,
    base_min_width: int = 960,
    base_min_height: int = 700,
) -> tuple[int, int, int, int]:
    """Return a DPI-scaled, screen-clamped window and minimum size."""
    factor = max(0.85, min(dpi / 96.0, 3.0))
    max_width = max(640, int(screen_width * 0.94))
    max_height = max(480, int(screen_height * 0.90))
    width = min(_scaled(base_width, factor), max_width, max(1, screen_width))
    height = min(_scaled(base_height, factor), max_height, max(1, screen_height))
    min_width = min(_scaled(base_min_width, factor), width)
    min_height = min(_scaled(base_min_height, factor), height)
    return width, height, min_width, min_height


def fit_overlay_to_display(
    screen_width: int,
    screen_height: int,
    dpi: float,
) -> tuple[int, int]:
    """Return a high-DPI overlay size constrained to one monitor."""
    factor = max(0.85, min(dpi / 96.0, 3.0))
    screen_width = max(1, screen_width)
    screen_height = max(1, screen_height)
    max_width = max(1, min(screen_width, int(screen_width * 0.94)))
    max_height = max(1, min(screen_height, int(screen_height * 0.40)))
    minimum_width = min(_scaled(620, factor), max_width)
    width = min(max(minimum_width, _scaled(920, factor)), max_width)
    height = min(_scaled(178, factor), max_height)
    return width, height


def position_overlay(
    bounds: tuple[int, int, int, int],
    width: int,
    height: int,
    dpi: float,
) -> tuple[int, int]:
    """Choose a centered, bottom-biased location inside a monitor work area."""
    left, top, right, bottom = bounds
    factor = max(0.85, min(dpi / 96.0, 3.0))
    width = min(max(1, width), max(1, right - left))
    height = min(max(1, height), max(1, bottom - top))
    bottom_margin = min(_scaled(90, factor), max(0, (bottom - top - height) // 2))
    x = left + max(0, (right - left - width) // 2)
    y = top + max(_scaled(24, factor), bottom - top - height - bottom_margin)
    y = min(max(top, y), bottom - height)
    return x, y


def overlay_font_size(base_size: int, dpi: float, root_dpi: float) -> int:
    """Scale overlay point sizes relative to the Tcl interpreter's root DPI."""
    if root_dpi <= 0:
        root_dpi = 96.0
    return max(6, int(round(base_size * max(0.35, min(dpi / root_dpi, 3.0)))))


class BlockCheckbutton(tk.Frame):
    """Compact checkbox whose selected mark is a solid black square."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        text: str,
        variable: tk.BooleanVar,
        scale: float = 1.0,
        command=None,
        background: str = PALETTE["card"],
        foreground: str = PALETTE["text"],
        font=None,
        state: str = tk.NORMAL,
    ) -> None:
        super().__init__(
            master,
            bg=background,
            bd=0,
            highlightthickness=0,
            takefocus=1,
            cursor="hand2",
        )
        self.variable = variable
        self.command = command
        self._background = background
        self._foreground = foreground
        self._state = state
        self._scale = max(0.85, scale)
        self._hovered = False
        self._focused = False
        self._trace_id = self.variable.trace_add("write", self._redraw_from_trace)

        self.indicator = tk.Canvas(
            self,
            width=_scaled(16, self._scale),
            height=_scaled(16, self._scale),
            bg=background,
            bd=0,
            highlightthickness=0,
            takefocus=0,
            cursor="hand2",
        )
        self.indicator.pack(side=tk.LEFT)
        self.label = tk.Label(
            self,
            text=text,
            bg=background,
            fg=foreground,
            bd=0,
            font=font or (UI_FONT_FAMILY, 9),
            cursor="hand2",
            takefocus=0,
        )
        self.label.pack(side=tk.LEFT, padx=(_scaled(6, self._scale), 0))

        for widget in (self, self.indicator, self.label):
            widget.bind("<Button-1>", self._on_click, add="+")
            widget.bind("<Enter>", self._on_enter, add="+")
            widget.bind("<Leave>", self._on_leave, add="+")
        self.bind("<space>", self._on_keyboard_toggle)
        self.bind("<Return>", self._on_keyboard_toggle)
        self.bind("<FocusIn>", self._on_focus_in)
        self.bind("<FocusOut>", self._on_focus_out)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._draw()

    def set_scale(self, scale: float) -> None:
        self._scale = max(0.85, scale)
        self.indicator.configure(
            width=_scaled(16, self._scale),
            height=_scaled(16, self._scale),
        )
        self.label.pack_configure(padx=(_scaled(6, self._scale), 0))
        self._draw()

    def invoke(self) -> bool:
        if self._state == tk.DISABLED:
            return False
        self.variable.set(not bool(self.variable.get()))
        if self.command is not None:
            self.command()
        return True

    def _redraw_from_trace(self, *_args) -> None:
        if self.winfo_exists():
            self._draw()

    def _draw(self) -> None:
        size = _scaled(16, self._scale)
        inset = max(1, _scaled(1, self._scale))
        mark = max(inset + 2, _scaled(4, self._scale))
        checked = bool(self.variable.get())
        border = PALETTE["accent"] if checked or self._hovered or self._focused else PALETTE["border_strong"]
        line_width = max(1, _scaled(1, self._scale))
        self.indicator.delete("all")
        self.indicator.create_rectangle(
            inset,
            inset,
            size - inset,
            size - inset,
            fill="#FFFFFF",
            outline=border,
            width=line_width,
        )
        if checked:
            self.indicator.create_rectangle(
                mark,
                mark,
                size - mark,
                size - mark,
                fill="#0B0F19",
                outline="#0B0F19",
            )

    def _on_click(self, _event: tk.Event) -> str:
        self.focus_set()
        self.invoke()
        return "break"

    def _on_keyboard_toggle(self, _event: tk.Event) -> str:
        self.invoke()
        return "break"

    def _on_enter(self, _event: tk.Event) -> None:
        if self._state != tk.DISABLED:
            self._hovered = True
            self._draw()

    def _on_leave(self, _event: tk.Event) -> None:
        self._hovered = False
        self._draw()

    def _on_focus_in(self, _event: tk.Event) -> None:
        self._focused = True
        self._draw()

    def _on_focus_out(self, _event: tk.Event) -> None:
        self._focused = False
        self._draw()

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            try:
                self.variable.trace_remove("write", self._trace_id)
            except (tk.TclError, ValueError):
                pass


class FlowFrame(ttk.Frame):
    """A horizontal container that wraps its children when space is limited."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        style: str = "Card.TFrame",
        scale: float = 1.0,
        gap_x: int = 12,
        gap_y: int = 7,
    ) -> None:
        super().__init__(master, style=style)
        self._scale = max(0.85, scale)
        self._base_gap_x = gap_x
        self._base_gap_y = gap_y
        self._items: list[tk.Widget] = []
        self._reflow_job: str | None = None
        self.bind("<Configure>", self._schedule_reflow)
        self.after_idle(self._schedule_reflow)

    def add(self, widget: tk.Widget) -> tk.Widget:
        self._items.append(widget)
        widget.place(x=0, y=0)
        self._schedule_reflow()
        return widget

    def set_scale(self, scale: float) -> None:
        self._scale = max(0.85, scale)
        self._schedule_reflow()

    def _schedule_reflow(self, _event: tk.Event | None = None) -> None:
        if self._reflow_job is None:
            self._reflow_job = self.after_idle(self._reflow)

    def _reflow(self) -> None:
        self._reflow_job = None
        if not self.winfo_exists():
            return
        available = self.winfo_width()
        if available <= 1:
            return
        gap_x = _scaled(self._base_gap_x, self._scale)
        gap_y = _scaled(self._base_gap_y, self._scale)
        x = 0
        y = 0
        row_height = 0
        for widget in self._items:
            width = max(1, widget.winfo_reqwidth())
            height = max(1, widget.winfo_reqheight())
            if x and x + width > available:
                x = 0
                y += row_height + gap_y
                row_height = 0
            widget.place(x=x, y=y)
            x += width + gap_x
            row_height = max(row_height, height)
        required_height = max(1, y + row_height)
        if self.winfo_reqheight() != required_height:
            self.configure(height=required_height)


class ScrollableFrame(ttk.Frame):
    """Tab content with a compact vertical scrollbar for zoomed displays."""

    def __init__(self, master: tk.Misc, *, style: str = "App.TFrame", scale: float = 1.0) -> None:
        super().__init__(master, style=style)
        self._refresh_job: str | None = None
        self._scrollbar_visible = False
        self._scale = max(0.85, scale)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            self,
            bg=PALETTE["bg"],
            bd=0,
            highlightthickness=0,
            takefocus=0,
        )
        self.canvas.grid(row=0, column=0, sticky=tk.NSEW)
        self.scrollbar = ttk.Scrollbar(
            self,
            orient=tk.VERTICAL,
            command=self.canvas.yview,
            style="Modern.Vertical.TScrollbar",
        )
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.content = ttk.Frame(self.canvas, style=style)
        self.content_window = self.canvas.create_window((0, 0), window=self.content, anchor=tk.NW)
        self.content.bind("<Configure>", self._schedule_refresh, add="+")
        self.canvas.bind("<Configure>", self._schedule_refresh, add="+")
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._wheel_bind = self.winfo_toplevel().bind("<MouseWheel>", self._on_mousewheel, add="+")

    def set_scale(self, scale: float) -> None:
        self._scale = max(0.85, scale)
        self._schedule_refresh()

    def _schedule_refresh(self, _event: tk.Event | None = None) -> None:
        if self._refresh_job is None:
            self._refresh_job = self.after_idle(self._refresh_geometry)

    def _refresh_geometry(self) -> None:
        self._refresh_job = None
        if not self.winfo_exists():
            return
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        self.canvas.itemconfigure(self.content_window, width=canvas_width)
        requested_height = max(1, self.content.winfo_reqheight())
        target_height = max(canvas_height, requested_height)
        self.canvas.itemconfigure(self.content_window, height=target_height)
        self.canvas.configure(scrollregion=(0, 0, canvas_width, target_height))
        needs_scrollbar = requested_height > canvas_height + 1
        if needs_scrollbar != self._scrollbar_visible:
            self._scrollbar_visible = needs_scrollbar
            if needs_scrollbar:
                self.scrollbar.grid(row=0, column=1, sticky=tk.NS, padx=(_scaled(2, self._scale), 0))
            else:
                self.scrollbar.grid_remove()

    def _on_mousewheel(self, event: tk.Event) -> str | None:
        if not self.winfo_ismapped():
            return None
        target = self.winfo_containing(event.x_root, event.y_root)
        if target is None or isinstance(target, (tk.Text, tk.Listbox)):
            return None
        ancestor: tk.Misc | None = target
        while ancestor is not None and ancestor is not self:
            ancestor = getattr(ancestor, "master", None)
        if ancestor is not self or not self._scrollbar_visible:
            return None
        delta = int(event.delta)
        steps = -1 if delta > 0 else 1
        if abs(delta) >= 120:
            steps = -int(round(delta / 120))
        self.canvas.yview_scroll(steps, "units")
        return "break"

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self and self._wheel_bind:
            try:
                self.winfo_toplevel().unbind("<MouseWheel>", self._wheel_bind)
            except tk.TclError:
                pass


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


def fetch_ollama_models(ollama_host: str) -> list[str]:
    """Query locally installed Ollama models from /api/tags, falling back to `ollama list`."""
    host = ollama_host.rstrip("/")
    if host:
        try:
            with urllib.request.urlopen(f"{host}/api/tags", timeout=2) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    models = [
                        str(item.get("name") or item.get("model") or "").strip()
                        for item in data.get("models", [])
                        if isinstance(item, dict)
                    ]
                    models = [m for m in models if m]
                    if models:
                        return models
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError):
            pass

    ollama_cmd = shutil.which("ollama")
    if ollama_cmd:
        try:
            proc = subprocess.run(
                [ollama_cmd, "list"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
            if proc.returncode == 0:
                models = []
                for idx, line in enumerate(proc.stdout.splitlines()):
                    stripped = line.strip()
                    if not stripped or (idx == 0 and stripped.upper().startswith("NAME")):
                        continue
                    name = stripped.split()[0].strip()
                    if name:
                        models.append(name)
                if models:
                    return models
        except (OSError, subprocess.SubprocessError):
            pass
    return []


def pick_preferred_model(models: list[str], keywords: tuple[str, ...]) -> str:
    for kw in keywords:
        for name in models:
            if kw in name.lower():
                return name
    return models[0] if models else ""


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
        self.withdraw()
        self.pack_propagate(False)
        self._on_close = on_close
        self._drag_x = 0
        self._drag_y = 0
        self._pure_transparent = tk.BooleanVar(value=False)
        self._alpha = 0.78
        self._history: list[dict[str, object]] = []
        self._draft_text = ""
        self._root_dpi = max(
            72.0,
            float(getattr(master, "dpi", get_window_dpi(master))),
        )
        self._monitor_bounds, self._dpi = get_window_monitor_metrics(self)
        self._ui_scale = max(0.85, min(self._dpi / 96.0, 3.0))
        self._monitor_job: str | None = None
        self._layout_job: str | None = None
        self._target_width: int | None = None
        self._overlay_buttons: list[tk.Button] = []

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.configure(bg="#0B1120")
        ttk.Style(self).configure("Overlay.TFrame", background="#1E293B")

        monitor_left, monitor_top, monitor_right, monitor_bottom = self._monitor_bounds
        w, h = fit_overlay_to_display(
            monitor_right - monitor_left,
            monitor_bottom - monitor_top,
            self._dpi,
        )
        x, y = position_overlay(self._monitor_bounds, w, h, self._dpi)
        self._target_width = w
        self.geometry(f"{w}x{h}+{x}+{y}")

        self.topbar = FlowFrame(
            self,
            style="Overlay.TFrame",
            scale=self._ui_scale,
            gap_x=8,
            gap_y=4,
        )
        self.topbar.pack(fill=tk.X, side=tk.TOP)

        self.lbl_grip = tk.Label(
            self.topbar,
            text="⠿ 拖拽移动 · 实时悬浮字幕",
            bg="#1E293B",
            fg="#A8B4C7",
            font=self._font(8),
        )
        self.topbar.add(self.lbl_grip)

        self.chk_pure = BlockCheckbutton(
            self.topbar,
            text="纯透明无底色",
            variable=self._pure_transparent,
            command=self._apply_transparency,
            background="#1E293B",
            foreground="#E2E8F0",
            font=self._font(8),
            scale=self._ui_scale,
        )
        if sys.platform == "win32":
            self.topbar.add(self.chk_pure)

        self.btn_more_transparent = self._make_toolbar_button(
            "透明+",
            lambda: self._adjust_alpha(-0.1),
        )
        self.btn_less_transparent = self._make_toolbar_button(
            "透明-",
            lambda: self._adjust_alpha(0.1),
        )
        self.btn_close = self._make_toolbar_button(
            "✕ 关闭",
            self.close,
            background="#991B1B",
            foreground="#FFFFFF",
            bold=True,
        )

        self.body = tk.Frame(
            self,
            bg="#0B1120",
            padx=_scaled(16, self._ui_scale),
            pady=_scaled(8, self._ui_scale),
        )
        self.body.pack(fill=tk.BOTH, expand=True)

        self.lbl_ja = tk.Label(
            self.body,
            text="等待实时日语识别...",
            bg="#0B1120",
            fg="#F8FAFC",
            font=self._font(13, "bold"),
            justify=tk.CENTER,
            anchor="center",
            wraplength=w - _scaled(40, self._ui_scale),
        )
        self.lbl_ja.pack(fill=tk.X, pady=(_scaled(2, self._ui_scale), _scaled(4, self._ui_scale)))

        self.lbl_zh = tk.Label(
            self.body,
            text="",
            bg="#0B1120",
            fg="#38BDF8",
            font=self._font(15, "bold"),
            justify=tk.CENTER,
            anchor="center",
            wraplength=w - _scaled(40, self._ui_scale),
        )
        self.lbl_zh.pack(fill=tk.X, pady=(0, _scaled(4, self._ui_scale)))

        self.lbl_draft = tk.Label(
            self.body,
            text="",
            bg="#0B1120",
            fg="#A8B4C7",
            font=self._font(10, "italic"),
            justify=tk.CENTER,
            anchor="center",
            wraplength=w - _scaled(40, self._ui_scale),
        )
        self.lbl_draft.pack(fill=tk.X)

        for widget in (self, self.topbar, self.lbl_grip, self.body, self.lbl_ja, self.lbl_zh, self.lbl_draft):
            widget.bind("<ButtonPress-1>", self._start_drag)
            widget.bind("<B1-Motion>", self._on_drag)
        self.bind("<Configure>", self._on_resize)
        self.bind("<Destroy>", self._on_destroy, add="+")
        self._apply_transparency()
        self.after_idle(self._apply_ui_scale)
        self.after_idle(self._schedule_monitor_refresh)
        self.deiconify()

    def _font(self, base_size: int, *modifiers: str) -> tuple:
        return (
            UI_FONT_FAMILY,
            overlay_font_size(base_size, self._dpi, self._root_dpi),
            *modifiers,
        )

    def _make_toolbar_button(
        self,
        text: str,
        command,
        *,
        background: str = "#334155",
        foreground: str = "#E2E8F0",
        bold: bool = False,
    ) -> tk.Button:
        button = tk.Button(
            self.topbar,
            text=text,
            command=command,
            bg=background,
            fg=foreground,
            activebackground="#475569",
            activeforeground="#FFFFFF",
            bd=0,
            relief="flat",
            font=self._font(8, *(("bold",) if bold else ())),
            padx=_scaled(6, self._ui_scale),
            pady=_scaled(2, self._ui_scale),
            cursor="hand2",
        )
        self._overlay_buttons.append(button)
        self.topbar.add(button)
        return button

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x_root - self.winfo_x()
        self._drag_y = event.y_root - self.winfo_y()

    def _on_drag(self, event: tk.Event) -> None:
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.geometry(f"+{x}+{y}")

    def _on_resize(self, event: tk.Event) -> None:
        if self._target_width is not None and event.width == self._target_width:
            self._target_width = None
        wrap = max(_scaled(120, self._ui_scale), event.width - _scaled(32, self._ui_scale))
        self.lbl_ja.configure(wraplength=wrap)
        self.lbl_zh.configure(wraplength=wrap)
        self.lbl_draft.configure(wraplength=wrap)
        self._schedule_layout_adjust()
        self._schedule_monitor_refresh()

    def _schedule_monitor_refresh(self) -> None:
        if self._monitor_job is not None:
            try:
                self.after_cancel(self._monitor_job)
            except tk.TclError:
                pass
        try:
            self._monitor_job = self.after(160, self._refresh_monitor)
        except tk.TclError:
            self._monitor_job = None

    def _refresh_monitor(self) -> None:
        self._monitor_job = None
        if not self.winfo_exists():
            return
        bounds, dpi = get_window_monitor_metrics(self)
        if (
            abs(dpi - self._dpi) < 2.0
            and bounds == self._monitor_bounds
        ):
            self._clamp_to_monitor()
            return

        old_x = self.winfo_x()
        old_y = self.winfo_y()
        old_width = self.winfo_width()
        old_height = self.winfo_height()
        center_x = old_x + old_width / 2
        center_y = old_y + old_height / 2

        self._monitor_bounds = bounds
        self._dpi = dpi
        self._ui_scale = max(0.85, min(dpi / 96.0, 3.0))
        self._apply_ui_scale()

        monitor_width = max(1, bounds[2] - bounds[0])
        monitor_height = max(1, bounds[3] - bounds[1])
        width, height = fit_overlay_to_display(monitor_width, monitor_height, dpi)
        x = int(round(center_x - width / 2))
        y = int(round(center_y - height / 2))
        x = min(max(bounds[0], x), bounds[2] - width)
        y = min(max(bounds[1], y), bounds[3] - height)
        self._target_width = width
        self.geometry(f"{width}x{height}+{x}+{y}")
        self._schedule_layout_adjust()

    def _clamp_to_monitor(self) -> None:
        left, top, right, bottom = self._monitor_bounds
        width = min(self.winfo_width(), max(1, right - left))
        height = min(self.winfo_height(), max(1, bottom - top))
        x = min(max(left, self.winfo_x()), right - width)
        y = min(max(top, self.winfo_y()), bottom - height)
        if (
            (width, height, x, y)
            != (self.winfo_width(), self.winfo_height(), self.winfo_x(), self.winfo_y())
        ):
            self.geometry(f"{width}x{height}+{x}+{y}")

    def _apply_ui_scale(self) -> None:
        if not self.winfo_exists():
            return
        scale = self._ui_scale
        self.topbar.set_scale(scale)
        self.chk_pure.set_scale(scale)
        self.lbl_grip.configure(font=self._font(8))
        self.chk_pure.label.configure(font=self._font(8))
        for button in self._overlay_buttons:
            bold = button in (self.btn_close,)
            button.configure(
                font=self._font(8, *(("bold",) if bold else ())),
                padx=_scaled(6, scale),
                pady=_scaled(2, scale),
            )
        self.body.configure(
            padx=_scaled(16, scale),
            pady=_scaled(8, scale),
        )
        self.lbl_ja.configure(font=self._font(13, "bold"))
        self.lbl_zh.configure(font=self._font(15, "bold"))
        self.lbl_draft.configure(font=self._font(10, "italic"))
        self.lbl_ja.pack_configure(pady=(_scaled(2, scale), _scaled(4, scale)))
        self.lbl_zh.pack_configure(pady=(0, _scaled(4, scale)))
        self._schedule_layout_adjust()

    def _schedule_layout_adjust(self) -> None:
        if self._layout_job is not None:
            try:
                self.after_cancel(self._layout_job)
            except tk.TclError:
                pass
        try:
            self._layout_job = self.after_idle(self._adjust_content_height)
        except tk.TclError:
            self._layout_job = None

    def _adjust_content_height(self) -> None:
        self._layout_job = None
        if not self.winfo_exists() or self.winfo_width() <= 1:
            return
        width = self._target_width or self.winfo_width()
        wrap = max(_scaled(120, self._ui_scale), width - _scaled(32, self._ui_scale))
        self.lbl_ja.configure(wraplength=wrap)
        self.lbl_zh.configure(wraplength=wrap)
        self.lbl_draft.configure(wraplength=wrap)

        left, top, right, bottom = self._monitor_bounds
        _, base_height = fit_overlay_to_display(
            max(1, right - left),
            max(1, bottom - top),
            self._dpi,
        )
        requested = self.topbar.winfo_reqheight() + self.body.winfo_reqheight()
        maximum = min(bottom - top, max(base_height, int((bottom - top) * 0.50)))
        target_height = min(max(base_height, requested), maximum)
        if (
            abs(target_height - self.winfo_height()) <= 2
            and abs(width - self.winfo_width()) <= 1
        ):
            return
        x = min(max(left, self.winfo_x()), right - width)
        y = min(
            max(top, self.winfo_y()),
            bottom - target_height,
        )
        self.geometry(f"{width}x{target_height}+{x}+{y}")

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is not self:
            return
        for job in (self._monitor_job, self._layout_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass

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
        self._schedule_layout_adjust()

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
        elif etype == "translation":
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
        self._schedule_layout_adjust()

    def _refresh(self) -> None:
        if not self._history:
            return
        latest = self._history[-1]
        self.lbl_ja.configure(text=str(latest["ja"]))
        self.lbl_zh.configure(text=str(latest["zh"]))
        self.lbl_draft.configure(text=f"… {self._draft_text}" if self._draft_text else "")
        self._schedule_layout_adjust()

    def close(self) -> None:
        self._on_close()
        for job in (self._monitor_job, self._layout_job):
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass
        self.destroy()


class RadioConsoleApp(tk.Tk):
    def __init__(self) -> None:
        self._dpi_awareness_enabled = enable_windows_dpi_awareness()
        super().__init__()
        self.dpi = get_window_dpi(self)
        self.ui_scale = max(0.85, min(self.dpi / 96.0, 3.0))
        self.tk.call("tk", "scaling", self.dpi / 72.0)
        self.title("日语广播实时翻译控制台")
        width, height, min_width, min_height = fit_window_to_display(
            self.winfo_screenwidth(),
            self.winfo_screenheight(),
            self.dpi,
        )
        x = max(0, (self.winfo_screenwidth() - width) // 2)
        y = max(0, (self.winfo_screenheight() - height) // 2)
        self.geometry(f"{width}x{height}+{x}+{y}")
        self.minsize(min_width, min_height)
        self.configure(bg=PALETTE["bg"])

        self.log_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.process: subprocess.Popen[str] | None = None
        self.worker: threading.Thread | None = None

        self.live_process: subprocess.Popen[str] | None = None
        self.live_worker: threading.Thread | None = None
        self.live_saved_paths: dict[str, str] = {}
        self._live_kept: bool = False
        self._unkept_live_files: set[str] = set()
        self.live_cue_marks: dict[int, tuple[str, str]] = {}
        self._live_cues: dict[int, dict] = {}
        self._live_gpu_parts: dict[str, str] = {"asr": "-", "llm": "-"}
        self.overlay: SubtitleOverlay | None = None
        self.dotenv: dict[str, str] = {}

        self._setup_styles()
        self._init_vars()
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_app_close)
        self.reload_config()
        self.after(80, self._poll_queue)

    def _s(self, value: float) -> int:
        return _scaled(value, self.ui_scale)

    def _setup_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        self.style = style

        font_base = (UI_FONT_FAMILY, 9)
        font_bold = (UI_FONT_FAMILY, 9, "bold")
        font_title = (UI_FONT_FAMILY, 18, "bold")

        style.configure(".", font=font_base, background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["card"], relief="flat")
        style.configure("CardBorder.TFrame", background=PALETTE["border"])
        style.configure("HeaderTitle.TLabel", font=font_title, background=PALETTE["bg"], foreground=PALETTE["text"])
        style.configure("HeaderSub.TLabel", font=font_base, background=PALETTE["bg"], foreground=PALETTE["muted"])
        style.configure("CardTitle.TLabel", font=font_bold, background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Card.TLabel", font=font_base, background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure("Muted.TLabel", font=font_base, background=PALETTE["card"], foreground=PALETTE["muted"])
        style.configure("Card.TRadiobutton", background=PALETTE["card"], foreground=PALETTE["text"])
        style.configure(
            "TEntry",
            fieldbackground="#FFFFFF",
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            padding=(self._s(7), self._s(5)),
        )
        style.configure(
            "TCombobox",
            fieldbackground="#FFFFFF",
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            arrowsize=self._s(13),
            padding=(self._s(7), self._s(5)),
        )
        style.map(
            "TEntry",
            bordercolor=[("focus", PALETTE["accent"]), ("disabled", PALETTE["border"])],
            lightcolor=[("focus", PALETTE["accent"])],
            darkcolor=[("focus", PALETTE["accent"])],
        )

        style.configure(
            "Primary.TButton",
            font=font_bold,
            background=PALETTE["accent"],
            foreground="#FFFFFF",
            borderwidth=0,
            padding=(self._s(14), self._s(8)),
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
            padding=(self._s(12), self._s(8)),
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
            padding=(self._s(11), self._s(7)),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", "#CBD5E1"), ("pressed", "#94A3B8")],
            foreground=[("disabled", "#94A3B8")],
        )

        style.configure("TNotebook", background=PALETTE["bg"], borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            font=font_bold,
            padding=(self._s(18), self._s(9)),
            background="#E2E8F0",
            foreground=PALETTE["muted"],
        )
        style.map("TNotebook.Tab",
                  background=[("selected", PALETTE["card"])],
                  foreground=[("selected", PALETTE["accent"])])

        style.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor="#E2E8F0",
            background=PALETTE["accent"],
            thickness=self._s(8),
            borderwidth=0,
        )
        style.configure(
            "Modern.Vertical.TScrollbar",
            troughcolor=PALETTE["bg"],
            background="#CBD5E1",
            bordercolor=PALETTE["bg"],
            arrowcolor=PALETTE["muted"],
            arrowsize=self._s(10),
        )
        style.map("Modern.Vertical.TScrollbar", background=[("active", "#94A3B8")])

    def _make_card(self, parent: tk.Widget, title: str | None = None,
                   padding: tuple[int, int] = (14, 10)) -> ttk.Frame:
        outer = ttk.Frame(parent, style="CardBorder.TFrame", padding=self._s(1))
        inner = ttk.Frame(
            outer,
            style="Card.TFrame",
            padding=tuple(self._s(value) for value in padding),
        )
        inner.pack(fill=tk.BOTH, expand=True)
        if title:
            ttk.Label(inner, text=title, style="CardTitle.TLabel").pack(
                anchor=tk.W, pady=(0, self._s(8))
            )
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
        self.var_live_source_mode_label = tk.StringVar(value="系统播放音频 (仅系统声音)")
        self.var_status_summary = tk.StringVar(value="检测中...")
        self._status_expanded = False
        self._ollama_models: list[str] = []
        self.status_labels: dict[str, tk.Label] = {}

    _LIVE_SOURCE_MODES: tuple[tuple[str, str], ...] = (
        ("loopback", "系统播放音频 (仅系统声音)"),
        ("file", "本地文件 (边播边译)"),
        ("stream", "网络流 URL"),
        ("device", "本机录音设备"),
        ("json", "ASR JSON 回放"),
    )

    def _build_ui(self) -> None:
        container = ttk.Frame(
            self,
            style="App.TFrame",
            padding=(self._s(18), self._s(14)),
        )
        container.pack(fill=tk.BOTH, expand=True)

        # 顶部标题与服务状态栏
        self.header_frame = ttk.Frame(container, style="App.TFrame")
        self.header_frame.pack(fill=tk.X, pady=(0, self._s(10)))

        title_col = ttk.Frame(self.header_frame, style="App.TFrame")
        title_col.pack(side=tk.LEFT, anchor=tk.CENTER)
        ttk.Label(title_col, text="日语广播实时翻译控制台", style="HeaderTitle.TLabel").pack(side=tk.LEFT)

        # 紧凑状态绿点（点击展开/收起具体状态）
        self.status_toggle_frame = tk.Frame(
            title_col,
            bg=PALETTE["bg"],
            cursor="hand2",
            padx=self._s(8),
            pady=self._s(3),
        )
        self.status_toggle_frame.pack(side=tk.LEFT, padx=(self._s(12), 0))
        dot_size = self._s(12)
        self.status_dot_canvas = tk.Canvas(
            self.status_toggle_frame,
            width=dot_size,
            height=dot_size,
            bg=PALETTE["bg"],
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.status_dot_canvas.pack(side=tk.LEFT, pady=self._s(1))
        self._status_dot_id = self.status_dot_canvas.create_oval(
            self._s(1),
            self._s(1),
            dot_size - self._s(1),
            dot_size - self._s(1),
            fill="#94A3B8",
            outline="",
        )
        self.status_summary_label = tk.Label(
            self.status_toggle_frame,
            textvariable=self.var_status_summary,
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=(UI_FONT_FAMILY, 9),
            cursor="hand2",
        )
        self.status_summary_label.pack(side=tk.LEFT, padx=(self._s(5), self._s(2)))
        self.status_chevron_label = tk.Label(
            self.status_toggle_frame,
            text="▸",
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=(UI_FONT_FAMILY, 9),
            cursor="hand2",
        )
        self.status_chevron_label.pack(side=tk.LEFT)
        for widget in (
            self.status_toggle_frame,
            self.status_dot_canvas,
            self.status_summary_label,
            self.status_chevron_label,
        ):
            widget.bind("<Button-1>", self._toggle_status_details)

        btn_col = ttk.Frame(self.header_frame, style="App.TFrame")
        btn_col.pack(side=tk.RIGHT, anchor=tk.CENTER)
        ttk.Button(btn_col, text="重载 .env", style="Secondary.TButton", command=self.reload_config).pack(
            side=tk.RIGHT, padx=(self._s(7), 0))
        ttk.Button(btn_col, text="刷新状态", style="Secondary.TButton", command=self.check_services).pack(
            side=tk.RIGHT)

        # 服务状态胶囊卡片（默认折叠，点击绿点展开）
        status_card = self._make_card(container, padding=(14, 8))
        self.status_card_outer = status_card.master

        items = [
            ("main", "主 Python", self.var_status_main_py),
            ("qwen", "Qwen Python", self.var_status_qwen_py),
            ("ffmpeg", "FFmpeg", self.var_status_ffmpeg),
            ("ollama", "Ollama", self.var_status_ollama),
            ("deepseek", "DeepSeek", self.var_status_deepseek),
        ]
        status_flow = FlowFrame(status_card, style="Card.TFrame", scale=self.ui_scale, gap_x=18, gap_y=5)
        status_flow.pack(fill=tk.X)
        for key, label, var in items:
            cell = ttk.Frame(status_flow, style="Card.TFrame")
            ttk.Label(cell, text=f"{label}", style="Muted.TLabel").pack(
                side=tk.LEFT, padx=(0, self._s(6))
            )
            lbl = tk.Label(
                cell,
                textvariable=var,
                bg="#F1F5F9",
                fg=PALETTE["muted"],
                font=(UI_FONT_FAMILY, 8, "bold"),
                bd=0,
                padx=self._s(8),
                pady=self._s(3),
                highlightthickness=self._s(1),
                highlightbackground="#E2E8F0",
            )
            lbl.pack(side=tk.LEFT)
            self.status_labels[key] = lbl
            status_flow.add(cell)

        # 模式切换 Notebook
        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.live_scroll = ScrollableFrame(self.notebook, style="App.TFrame", scale=self.ui_scale)
        self.batch_scroll = ScrollableFrame(self.notebook, style="App.TFrame", scale=self.ui_scale)
        self.settings_scroll = ScrollableFrame(self.notebook, style="App.TFrame", scale=self.ui_scale)
        self.tab_live = self.live_scroll.content
        self.tab_batch = self.batch_scroll.content
        self.tab_settings = self.settings_scroll.content
        self.tab_live.configure(padding=(0, self._s(8), 0, 0))
        self.tab_batch.configure(padding=(0, self._s(8), 0, 0))
        self.tab_settings.configure(padding=(0, self._s(8), 0, 0))
        self.notebook.add(self.live_scroll, text="  实时翻译 (Live)  ")
        self.notebook.add(self.batch_scroll, text="  离线批处理 (Batch)  ")
        self.notebook.add(self.settings_scroll, text="  设置 (Settings)  ")

        self._build_live_tab(self.tab_live)
        self._build_batch_tab(self.tab_batch)
        self._build_settings_tab(self.tab_settings)

    def _toggle_status_details(self, _event: tk.Event | None = None) -> None:
        self._status_expanded = not self._status_expanded
        if self._status_expanded:
            self.status_card_outer.pack(
                fill=tk.X,
                pady=(0, self._s(10)),
                after=self.header_frame,
            )
            self.status_chevron_label.configure(text="▾")
        else:
            self.status_card_outer.pack_forget()
            self.status_chevron_label.configure(text="▸")

    def _build_live_tab(self, parent: ttk.Frame) -> None:
        # 1. 音频源卡片
        src_card = self._make_card(parent, title="实时节目源", padding=(14, 10))
        src_card.master.pack(fill=tk.X, pady=(0, self._s(10)))

        mode_row = ttk.Frame(src_card, style="Card.TFrame")
        mode_row.pack(fill=tk.X, pady=(0, self._s(8)))
        ttk.Label(mode_row, text="输入模式:", style="Card.TLabel", width=12).pack(
            side=tk.LEFT, padx=(0, self._s(6))
        )
        self.live_mode_combo = ttk.Combobox(
            mode_row,
            textvariable=self.var_live_source_mode_label,
            values=[label for _, label in self._LIVE_SOURCE_MODES],
            state="readonly",
            width=30,
        )
        self.live_mode_combo.pack(side=tk.LEFT)
        self.live_mode_combo.bind("<<ComboboxSelected>>", self._on_live_mode_selected)

        input_row = ttk.Frame(src_card, style="Card.TFrame")
        input_row.pack(fill=tk.X)
        input_row.columnconfigure(1, weight=1)
        ttk.Label(input_row, text="音频源:", style="Card.TLabel", width=12).grid(
            row=0, column=0, sticky=tk.W, padx=(0, self._s(6))
        )
        self.live_source_combo = ttk.Combobox(input_row, textvariable=self.var_live_source)
        self.live_source_combo.grid(
            row=0, column=1, sticky=tk.EW, padx=(0, self._s(8))
        )
        self.btn_live_browse = ttk.Button(
            input_row,
            text="选择文件...",
            style="Secondary.TButton",
            command=self._pick_live_source,
        )
        self.btn_live_browse.grid(row=0, column=2, sticky=tk.E)

        # 2. 控制栏与实时指标
        ctrl_card = self._make_card(parent, padding=(14, 8))
        ctrl_card.master.pack(fill=tk.X, pady=(0, self._s(10)))
        control_flow = FlowFrame(
            ctrl_card,
            style="Card.TFrame",
            scale=self.ui_scale,
            gap_x=10,
            gap_y=8,
        )
        control_flow.pack(fill=tk.X)

        self.btn_live_start = ttk.Button(
            control_flow,
            text="▶ 开始实时翻译",
            style="Primary.TButton",
            command=self.start_live,
        )
        control_flow.add(self.btn_live_start)
        self.btn_live_stop = ttk.Button(
            control_flow,
            text="■ 停止",
            style="Danger.TButton",
            command=self.stop_live,
            state=tk.DISABLED,
        )
        control_flow.add(self.btn_live_stop)

        for label, var in (
            ("状态", self.var_live_status),
            ("音频进度", self.var_live_audio_sec),
            ("ASR耗时", self.var_live_asr_ms),
            ("翻译延时(首/总)", self.var_live_trans_ms),
            ("队列积压", self.var_live_queue),
        ):
            metric = ttk.Frame(control_flow, style="Card.TFrame")
            ttk.Label(metric, text=f"{label}:", style="Muted.TLabel").pack(
                side=tk.LEFT, padx=(0, self._s(3))
            )
            ttk.Label(metric, textvariable=var, style="CardTitle.TLabel").pack(side=tk.LEFT)
            control_flow.add(metric)

        control_flow.add(
            BlockCheckbutton(
                control_flow,
                text="自动滚动",
                variable=self.var_live_autoscroll,
                scale=self.ui_scale,
            )
        )
        control_flow.add(
            BlockCheckbutton(
                control_flow,
                text="启动时悬浮",
                variable=self.var_live_overlay_auto,
                scale=self.ui_scale,
            )
        )
        self.btn_overlay = ttk.Button(
            control_flow,
            text="透明悬浮字幕",
            style="Secondary.TButton",
            command=self.toggle_overlay,
        )
        control_flow.add(self.btn_overlay)
        control_flow.add(
            ttk.Button(
                control_flow,
                text="清空字幕",
                style="Secondary.TButton",
                command=self.clear_live_subtitles,
            )
        )
        control_flow.add(
            ttk.Button(
                control_flow,
                text="打开双语 SRT",
                style="Secondary.TButton",
                command=self.open_live_srt,
            )
        )
        control_flow.add(
            ttk.Button(
                control_flow,
                text="导出字幕...",
                style="Secondary.TButton",
                command=self.export_live_srt,
            )
        )

        # 3. 实时双语字幕主面板 + 底部精简状态日志
        sub_card = self._make_card(parent, title="实时双语字幕（[临时] 仅预览，[定稿] 自动送入快速翻译）", padding=(14, 10))
        sub_card.master.pack(fill=tk.BOTH, expand=True, pady=(0, self._s(8)))

        self.live_text = scrolledtext.ScrolledText(
            sub_card,
            height=13,
            wrap=tk.WORD,
            font=(UI_FONT_FAMILY, 11),
            bg=PALETTE["sub_bg"], fg=PALETTE["text"], relief="flat",
            padx=self._s(13),
            pady=self._s(10),
            highlightthickness=self._s(1),
            highlightbackground=PALETTE["border"],
            highlightcolor=PALETTE["accent"],
            state=tk.DISABLED,
        )
        self.live_text.pack(fill=tk.BOTH, expand=True)
        self.live_text.tag_configure("ts", font=(MONO_FONT_FAMILY, 9), foreground=PALETTE["muted"], spacing1=2)
        self.live_text.tag_configure("ja", font=(UI_FONT_FAMILY, 11, "bold"), foreground=PALETTE["text"], spacing1=2)
        self.live_text.tag_configure("zh", font=(UI_FONT_FAMILY, 11), foreground=PALETTE["accent"], spacing3=4)
        self.live_text.tag_configure("pending_zh", font=(UI_FONT_FAMILY, 10, "italic"), foreground=PALETTE["muted"])
        self.live_text.tag_configure("draft", font=(UI_FONT_FAMILY, 10, "italic"), foreground="#64748B")

        live_log_card = self._make_card(parent, padding=(10, 6))
        live_log_card.master.pack(fill=tk.X)
        live_log_head = ttk.Frame(live_log_card, style="Card.TFrame")
        live_log_head.pack(fill=tk.X, pady=(0, self._s(4)))
        ttk.Label(live_log_head, text="实时日志", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Button(
            live_log_head,
            text="打开字幕 JSON",
            style="Secondary.TButton",
            command=self.open_live_json,
        ).pack(side=tk.RIGHT)
        self.live_log = scrolledtext.ScrolledText(
            live_log_card,
            height=4,
            wrap=tk.WORD,
            font=(MONO_FONT_FAMILY, 9),
            bg=PALETTE["log_bg"],
            fg=PALETTE["log_fg"],
            relief="flat",
            padx=self._s(10),
            pady=self._s(6),
            state=tk.DISABLED,
        )
        self.live_log.pack(fill=tk.X)

    def _build_batch_tab(self, parent: ttk.Frame) -> None:
        # 1. 音视频文件路径
        path_card = self._make_card(parent, title="音视频文件", padding=(14, 10))
        path_card.master.pack(fill=tk.X, pady=(0, self._s(10)))

        grid_frame = ttk.Frame(path_card, style="Card.TFrame")
        grid_frame.pack(fill=tk.X)
        self._add_file_row(grid_frame, 0, "音频/视频文件*", self.var_audio,
                           [("音视频文件", "*.mp3 *.wav *.aac *.m4a *.mp4 *.mkv *.flac"), ("所有文件", "*.*")])
        grid_frame.columnconfigure(1, weight=1)

        # 2. 控制栏与进度
        ctrl_card = self._make_card(parent, padding=(14, 8))
        ctrl_card.master.pack(fill=tk.X, pady=(0, self._s(10)))
        control_flow = FlowFrame(
            ctrl_card,
            style="Card.TFrame",
            scale=self.ui_scale,
            gap_x=10,
            gap_y=8,
        )
        control_flow.pack(fill=tk.X)

        self.btn_run = ttk.Button(
            control_flow,
            text="▶ 开始批处理 (run_all.ps1)",
            style="Primary.TButton",
            command=self.start_pipeline,
        )
        control_flow.add(self.btn_run)

        self.btn_stop = ttk.Button(
            control_flow,
            text="■ 停止任务",
            style="Danger.TButton",
            command=self.stop_pipeline,
            state=tk.DISABLED,
        )
        control_flow.add(self.btn_stop)

        progress_group = ttk.Frame(control_flow, style="Card.TFrame")
        ttk.Label(progress_group, text="当前进度:", style="Muted.TLabel").pack(
            side=tk.LEFT, padx=(0, self._s(4))
        )
        ttk.Label(progress_group, textvariable=self.var_stage, style="CardTitle.TLabel").pack(
            side=tk.LEFT, padx=(0, self._s(8))
        )
        self.progress = ttk.Progressbar(
            progress_group,
            mode="indeterminate",
            length=self._s(180),
            style="Modern.Horizontal.TProgressbar",
        )
        self.progress.pack(side=tk.LEFT)
        control_flow.add(progress_group)

        control_flow.add(
            ttk.Button(
                control_flow,
                text="VS Code 打开双语字幕",
                style="Secondary.TButton",
                command=lambda: self.open_srt(".zh-ja.srt"),
            )
        )
        control_flow.add(
            ttk.Button(
                control_flow,
                text="打开罗马音字幕",
                style="Secondary.TButton",
                command=lambda: self.open_srt(".zh-ja-romaji.srt"),
            )
        )
        control_flow.add(
            ttk.Button(
                control_flow,
                text="打开字幕目录",
                style="Secondary.TButton",
                command=self.open_subtitles_dir,
            )
        )

        # 4. 日志输出
        log_card = self._make_card(parent, title="运行日志", padding=(12, 8))
        log_card.master.pack(fill=tk.BOTH, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_card,
            height=11,
            wrap=tk.WORD,
            font=(MONO_FONT_FAMILY, 9),
            bg=PALETTE["log_bg"],
            fg=PALETTE["log_fg"],
            relief="flat",
            padx=self._s(10),
            pady=self._s(7),
            highlightthickness=0,
            state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _build_settings_tab(self, parent: ttk.Frame) -> None:
        # 1. 实时翻译参数
        live_cfg_card = self._make_card(parent, title="实时翻译参数", padding=(14, 10))
        live_cfg_card.master.pack(fill=tk.X, pady=(0, self._s(10)))

        opt_row = FlowFrame(live_cfg_card, style="Card.TFrame", scale=self.ui_scale, gap_x=18, gap_y=8)
        opt_row.pack(fill=tk.X)

        model_group = ttk.Frame(opt_row, style="Card.TFrame")
        ttk.Label(model_group, text="快速翻译模型:", style="Card.TLabel").pack(side=tk.LEFT)
        self.live_model_combo = ttk.Combobox(
            model_group,
            textvariable=self.var_hy_model_fast,
            width=30,
        )
        self.live_model_combo.pack(side=tk.LEFT, padx=(self._s(5), self._s(6)))
        ttk.Button(
            model_group,
            text="刷新本机模型",
            style="Secondary.TButton",
            command=self.refresh_ollama_models,
        ).pack(side=tk.LEFT)
        opt_row.add(model_group)

        for label, variable, width in (
            ("窗口(秒)", self.var_live_window, 5),
            ("重叠(秒)", self.var_live_overlap, 5),
            ("Beam", self.var_live_beam, 4),
            ("文件倍速(0=全速)", self.var_live_pace, 5),
        ):
            group = ttk.Frame(opt_row, style="Card.TFrame")
            ttk.Label(group, text=f"{label}:", style="Muted.TLabel").pack(side=tk.LEFT)
            ttk.Entry(group, textvariable=variable, width=width).pack(
                side=tk.LEFT, padx=(self._s(5), 0)
            )
            opt_row.add(group)

        gpu_row = FlowFrame(live_cfg_card, style="Card.TFrame", scale=self.ui_scale, gap_x=14, gap_y=7)
        gpu_row.pack(fill=tk.X, pady=(self._s(8), 0))
        gpu_row.add(ttk.Label(gpu_row, text="GPU 加速:", style="Muted.TLabel"))
        gpu_row.add(
            BlockCheckbutton(
                gpu_row,
                text="ASR (Whisper) 使用 GPU",
                variable=self.var_live_asr_gpu,
                scale=self.ui_scale,
            )
        )
        gpu_row.add(
            BlockCheckbutton(
                gpu_row,
                text="翻译 LLM (Ollama) 使用 GPU",
                variable=self.var_live_llm_gpu,
                scale=self.ui_scale,
            )
        )
        gpu_state = ttk.Frame(gpu_row, style="Card.TFrame")
        ttk.Label(gpu_state, text="实际运行:", style="Muted.TLabel").pack(side=tk.LEFT)
        self.lbl_live_gpu = ttk.Label(
            gpu_state,
            textvariable=self.var_live_gpu_status,
            style="CardTitle.TLabel",
            foreground=PALETTE["muted"],
        )
        self.lbl_live_gpu.pack(side=tk.LEFT, padx=(self._s(5), 0))
        gpu_row.add(gpu_state)

        # 2. 辅助文件路径（实时与批处理共用）
        aux_card = self._make_card(parent, title="辅助文件（实时翻译与批处理共用）", padding=(14, 10))
        aux_card.master.pack(fill=tk.X, pady=(0, self._s(10)))

        aux_grid = ttk.Frame(aux_card, style="Card.TFrame")
        aux_grid.pack(fill=tk.X)
        self._add_file_row(aux_grid, 0, "术语表 (JSON)", self.var_terms,
                           [("JSON 文件", "*.json"), ("所有文件", "*.*")])
        self._add_file_row(aux_grid, 1, "背景参考 (MD)", self.var_ref,
                           [("Markdown", "*.md"), ("所有文件", "*.*")])
        self._add_file_row(aux_grid, 2, "校对提示词 (MD)", self.var_prompt,
                           [("Markdown", "*.md"), ("所有文件", "*.*")])
        self._add_file_row(aux_grid, 3, "歌词参考 (LRC)", self.var_lyrics,
                           [("LRC 歌词", "*.lrc"), ("所有文件", "*.*")])
        aux_grid.columnconfigure(1, weight=1)

        # 3. 批处理配置与运行参数
        cfg_card = self._make_card(parent, title="批处理配置与运行参数", padding=(14, 10))
        cfg_card.master.pack(fill=tk.X)
        cfg_flow = FlowFrame(cfg_card, style="Card.TFrame", scale=self.ui_scale, gap_x=18, gap_y=9)
        cfg_flow.pack(fill=tk.X)

        asr_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        ttk.Label(asr_group, text="ASR 后端:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            asr_group,
            textvariable=self.var_backend,
            values=("whisper", "qwen3"),
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(self._s(5), 0))
        cfg_flow.add(asr_group)

        thinking_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        ttk.Label(thinking_group, text="校对推理:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Combobox(
            thinking_group,
            textvariable=self.var_thinking,
            values=("auto", "disabled"),
            state="readonly",
            width=12,
        ).pack(side=tk.LEFT, padx=(self._s(5), 0))
        cfg_flow.add(thinking_group)

        diarize_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        BlockCheckbutton(
            diarize_group,
            text="启用说话人分析 (-Diarize)",
            variable=self.var_diarize,
            scale=self.ui_scale,
        ).pack(side=tk.LEFT)
        ttk.Label(diarize_group, text="人数:", style="Card.TLabel").pack(
            side=tk.LEFT, padx=(self._s(9), self._s(4))
        )
        ttk.Entry(diarize_group, textvariable=self.var_num_speakers, width=5).pack(side=tk.LEFT)
        cfg_flow.add(diarize_group)

        cast_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        ttk.Label(cast_group, text="出演名单:", style="Card.TLabel").pack(side=tk.LEFT)
        ttk.Entry(cast_group, textvariable=self.var_speaker_cast, width=30).pack(
            side=tk.LEFT, padx=(self._s(5), 0)
        )
        cfg_flow.add(cast_group)

        cfg_flow.add(
            BlockCheckbutton(
                cfg_flow,
                text="禁用 Qwen 辅助",
                variable=self.var_no_qwen_assist,
                scale=self.ui_scale,
            )
        )
        cfg_flow.add(
            BlockCheckbutton(
                cfg_flow,
                text="离线 Qwen 缓存",
                variable=self.var_offline_qwen,
                scale=self.ui_scale,
            )
        )

        ollama_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        ttk.Label(ollama_group, text="Ollama:", style="Muted.TLabel").pack(side=tk.LEFT)
        ttk.Label(
            ollama_group,
            textvariable=self.var_ollama_host,
            style="Card.TLabel",
        ).pack(side=tk.LEFT, padx=(self._s(5), 0))
        cfg_flow.add(ollama_group)

        model_group = ttk.Frame(cfg_flow, style="Card.TFrame")
        ttk.Label(model_group, text="批处理初译模型:", style="Card.TLabel").pack(side=tk.LEFT)
        self.batch_model_combo = ttk.Combobox(
            model_group,
            textvariable=self.var_hy_model,
            width=32,
        )
        self.batch_model_combo.pack(side=tk.LEFT, padx=(self._s(5), 0))
        cfg_flow.add(model_group)

    def _add_file_row(self, parent: ttk.Frame, row: int, label: str,
                      var: tk.StringVar, filetypes: list[tuple[str, str]]) -> None:
        ttk.Label(
            parent,
            text=label,
            style="Card.TLabel",
            width=16,
        ).grid(
            row=row,
            column=0,
            sticky=tk.W,
            padx=self._s(4),
            pady=self._s(3),
        )
        ttk.Entry(parent, textvariable=var).grid(
            row=row,
            column=1,
            sticky=tk.EW,
            padx=self._s(4),
            pady=self._s(3),
        )
        ttk.Button(
            parent,
            text="浏览...",
            style="Secondary.TButton",
            command=lambda: self._pick_file(var, filetypes),
        ).grid(
            row=row,
            column=2,
            sticky=tk.E,
            padx=self._s(4),
            pady=self._s(3),
        )

    def _pick_file(self, var: tk.StringVar, filetypes: list[tuple[str, str]]) -> None:
        chosen = filedialog.askopenfilename(initialdir=str(ROOT), filetypes=filetypes)
        if chosen:
            var.set(chosen)

    def _on_live_mode_selected(self, _event: tk.Event | None = None) -> None:
        selected_label = self.var_live_source_mode_label.get()
        for val, label in self._LIVE_SOURCE_MODES:
            if label == selected_label:
                self.var_live_source_type.set(val)
                break
        self._on_live_source_type_change()

    def _on_live_source_type_change(self) -> None:
        kind = self.var_live_source_type.get()
        for val, label in self._LIVE_SOURCE_MODES:
            if val == kind:
                self.var_live_source_mode_label.set(label)
                break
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

    @staticmethod
    def _style_status_pill(label: tk.Label, state: object) -> None:
        if state == "warn":
            foreground = PALETTE["warning"]
            background = PALETTE["warning_soft"]
        elif bool(state):
            foreground = PALETTE["success"]
            background = PALETTE["success_soft"]
        else:
            foreground = PALETTE["danger"]
            background = PALETTE["danger_soft"]
        label.configure(
            fg=foreground,
            bg=background,
            highlightbackground=foreground,
        )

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

    def refresh_ollama_models(self) -> None:
        ollama_host = self.var_ollama_host.get().rstrip("/")

        def worker() -> None:
            models = fetch_ollama_models(ollama_host)
            self.log_queue.put(("ollama_models", models))

        threading.Thread(target=worker, daemon=True).start()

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
            models = fetch_ollama_models(ollama_host)

            self.log_queue.put(("status", {
                "main": ("就绪" if main_ok else "缺失", main_ok),
                "qwen": ("就绪" if qwen_ok else "未安装", qwen_ok),
                "ffmpeg": ("就绪" if ffmpeg_ok else "缺失", ffmpeg_ok),
                "ollama": ("运行中" if ollama_ok else "未运行(可自启)", "ok" if ollama_ok else "warn"),
                "deepseek": ("已配置" if has_key else "未配置", has_key),
            }))
            self.log_queue.put(("ollama_models", models))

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
            messagebox.showerror("环境缺失", "找不到主 Python 环境或 07_live_translate.py。")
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
        if self.var_hy_model_fast.get().strip():
            cmd += ["--ollama-model", self.var_hy_model_fast.get().strip()]
        if self.var_terms.get().strip():
            cmd += ["--terms-file", self.var_terms.get().strip()]
        if self.var_ref.get().strip():
            cmd += ["--reference-file", self.var_ref.get().strip()]

        self.clear_live_subtitles()
        self.live_saved_paths.clear()
        self._live_kept = False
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

    def _mark_live_kept(self) -> None:
        self._live_kept = True
        for path in self.live_saved_paths.values():
            self._unkept_live_files.discard(path)

    def open_live_srt(self) -> None:
        target = self.live_saved_paths.get("bilingual") or self.live_saved_paths.get("ja")
        if not target or not Path(target).is_file():
            messagebox.showinfo("未生成字幕", "当前实时会话尚未生成 SRT 文件。")
            return
        self._mark_live_kept()
        code_cmd = shutil.which("code")
        if code_cmd:
            subprocess.Popen([code_cmd, target],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.startfile(target)  # type: ignore[attr-defined]

    def export_live_srt(self) -> None:
        target = self.live_saved_paths.get("bilingual") or self.live_saved_paths.get("json")
        if not target or not Path(target).is_file():
            messagebox.showinfo("未生成字幕", "当前实时会话尚未生成可导出的字幕文件。")
            return
        src = Path(target)
        dest = filedialog.asksaveasfilename(
            initialdir=str(ROOT),
            initialfile=src.name,
            defaultextension=".srt",
            filetypes=[("SRT 字幕", "*.srt"), ("JSON 字幕", "*.json"), ("所有文件", "*.*")],
        )
        if not dest:
            return
        shutil.copy2(src, dest)
        self._mark_live_kept()
        self.append_live_log(f"[已导出] {dest}\n")

    def open_live_json(self) -> None:
        target = self.live_saved_paths.get("json")
        if not target or not Path(target).is_file():
            messagebox.showinfo("未生成 JSON", "当前实时会话尚未生成 JSON 文件。")
            return
        self._mark_live_kept()
        code_cmd = shutil.which("code")
        if code_cmd:
            subprocess.Popen([code_cmd, target],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.startfile(target)  # type: ignore[attr-defined]

    def _on_app_close(self) -> None:
        if self.live_process is not None or self.process is not None:
            if not messagebox.askyesno(
                "确认关闭",
                "当前仍有任务正在运行，确认停止任务并关闭窗口吗？",
                default=messagebox.NO,
            ):
                return
            if self.live_process is not None:
                self.stop_live()
                if self.live_worker is not None:
                    self.live_worker.join(timeout=2.0)
            if self.process is not None:
                self.stop_pipeline()
                if self.worker is not None:
                    self.worker.join(timeout=2.0)

        unkept = [Path(p) for p in sorted(self._unkept_live_files) if Path(p).is_file()]
        if unkept:
            preview = "\n".join(p.name for p in unkept[:8])
            if len(unkept) > 8:
                preview += f"\n... 共 {len(unkept)} 个文件"
            answer = messagebox.askyesnocancel(
                "清理未导出的实时翻译文件",
                "以下实时翻译文件尚未导出或打开：\n\n"
                f"{preview}\n\n"
                "关闭窗口时是否删除这些临时实时翻译文件？\n"
                "• 是：删除并关闭\n"
                "• 否：保留在 work\\live 并关闭\n"
                "• 取消：返回控制台",
                default=messagebox.YES,
            )
            if answer is None:
                return
            if answer:
                for p in unkept:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._unkept_live_files.clear()

        if self.overlay is not None:
            self.overlay.close()
            self.overlay = None
        self.destroy()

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
            if self.var_hy_model.get().strip():
                env["HY_MT_MODEL"] = self.var_hy_model.get().strip()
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

    def open_subtitles_dir(self) -> None:
        WORK_SUBTITLES_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(WORK_SUBTITLES_DIR))  # type: ignore[attr-defined]

    def open_srt(self, suffix: str) -> None:
        audio = self.var_audio.get().strip()
        if not audio:
            messagebox.showinfo("提示", "请先选择音频文件，以便定位对应的字幕。")
            return
        stem = Path(audio).stem
        candidates = [
            WORK_SUBTITLES_DIR / f"{stem}{suffix}",
            WORK_DIR / f"{stem}{suffix}",
            WORK_TEMP_DIR / f"{stem}{suffix}",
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
        """Apply JSON events from 07_live_translate.py; cues are matched strictly by cue_id."""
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
            if etype == "translation":
                self._render_live_translation(cue_id, zh)
                if self.overlay is not None:
                    self.overlay.apply_event(payload)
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
            if not self._live_kept:
                for path in self.live_saved_paths.values():
                    self._unkept_live_files.add(path)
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
                    has_error = False
                    has_warn = False
                    for key, var in mapping.items():
                        text, state = payload[key]
                        var.set(text)
                        lbl = self.status_labels.get(key)
                        if lbl is not None:
                            self._style_status_pill(lbl, state)
                        if state == "warn":
                            has_warn = True
                        elif not bool(state):
                            has_error = True
                    if has_error:
                        dot_color = PALETTE["danger"]
                        summary = "环境异常"
                    elif has_warn:
                        dot_color = PALETTE["warning"]
                        summary = "部分警告"
                    else:
                        dot_color = PALETTE["success"]
                        summary = "环境就绪"
                    self.status_dot_canvas.itemconfigure(self._status_dot_id, fill=dot_color)
                    self.var_status_summary.set(summary)
                    self.status_summary_label.configure(fg=dot_color)
                elif kind == "ollama_models" and isinstance(payload, list):
                    self._ollama_models = payload
                    self.live_model_combo.configure(values=payload)
                    self.batch_model_combo.configure(values=payload)
                    if payload:
                        cur_fast = self.var_hy_model_fast.get().strip()
                        if cur_fast not in payload:
                            self.var_hy_model_fast.set(
                                pick_preferred_model(payload, ("1.8b", "fast", "hy-mt"))
                            )
                        cur_batch = self.var_hy_model.get().strip()
                        if cur_batch not in payload:
                            self.var_hy_model.set(
                                pick_preferred_model(payload, ("7b", "hy-mt2", "hy-mt"))
                            )
                    else:
                        if not self.var_hy_model.get().strip():
                            self.var_hy_model.set(resolve_setting(self.dotenv, "HY_MT_MODEL", "hy-mt1.5:7b"))
                        if not self.var_hy_model_fast.get().strip():
                            self.var_hy_model_fast.set(
                                resolve_setting(self.dotenv, "HY_MT_MODEL_FAST", self.var_hy_model.get())
                            )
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
