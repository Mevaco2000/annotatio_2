"""Visual theme of annotat.io: colour palette, ttk styles and icons.

Icons are glyphs of the Windows icon font (Segoe Fluent Icons on Windows 11, Segoe MDL2
Assets on Windows 10) rendered with Pillow into ``PhotoImage`` objects, so they can be
used on ttk buttons and tinted freely. When neither the font nor Pillow is available,
``IconFactory.get`` returns ``None`` and widgets fall back to plain text.
"""

from __future__ import annotations

import os
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except ImportError:  # pragma: no cover - Pillow is a hard requirement of the app, but stay importable
    Image = None
    ImageDraw = None
    ImageFont = None
    ImageTk = None


class Palette:
    # Window chrome and sidebar (dark).
    CHROME = "#0f172a"
    CHROME_DIVIDER = "#1e293b"
    SIDEBAR = "#0f172a"
    SIDEBAR_HOVER = "#1e293b"
    SIDEBAR_ACTIVE = "#1e2540"
    SIDEBAR_TEXT = "#cbd5e1"
    SIDEBAR_TEXT_ACTIVE = "#ffffff"
    SIDEBAR_MUTED = "#64748b"
    SIDEBAR_ICON = "#94a3b8"
    SIDEBAR_ICON_ACTIVE = "#a5b4fc"
    SIDEBAR_INDICATOR = "#818cf8"

    # Content area (light).
    APP_BG = "#f1f5f9"
    SURFACE = "#ffffff"
    SURFACE_ALT = "#f8fafc"
    PREVIEW_BG = "#eef2f7"
    BORDER = "#e2e8f0"
    BORDER_STRONG = "#cbd5e1"
    TEXT = "#0f172a"
    TEXT_SECONDARY = "#334155"
    TEXT_MUTED = "#64748b"
    TEXT_DISABLED = "#94a3b8"

    ACCENT = "#6366f1"
    ACCENT_HOVER = "#4f46e5"
    ACCENT_PRESSED = "#4338ca"
    ACCENT_SOFT = "#eef2ff"
    ACCENT_SOFT_BORDER = "#c7d2fe"
    ACCENT_TEXT = "#4338ca"
    ACCENT_SECONDARY = "#a855f7"

    DANGER = "#dc2626"
    DANGER_SOFT = "#fef2f2"
    DANGER_BORDER = "#fecaca"
    DANGER_TEXT = "#b91c1c"

    SUCCESS = "#059669"
    SUCCESS_SOFT = "#ecfdf5"
    WARNING = "#d97706"

    CANVAS_BG = "#0f172a"
    TOOLTIP_BG = "#1e293b"
    TOOLTIP_TEXT = "#f8fafc"


# Segoe Fluent Icons / Segoe MDL2 Assets code points.
GLYPHS: dict[str, str] = {
    "home": "\ue80f",
    "projects": "\ue8b7",
    "folder_open": "\ue838",
    "settings": "\ue713",
    "checks": "\ue9d5",
    "docs": "\ue736",
    "info": "\ue946",
    "menu": "\ue700",
    "chevron_left": "\ue76b",
    "chevron_right": "\ue76c",
    "minimize": "\ue921",
    "maximize": "\ue922",
    "restore": "\ue923",
    "close": "\ue8bb",
    "add": "\ue710",
    "delete": "\ue74d",
    "edit": "\ue70f",
    "back": "\ue72b",
    "forward": "\ue72a",
    "move_to_folder": "\ue8de",
    "import": "\ue896",
    "export": "\ue898",
    "bolt": "\ue945",
    "repeat": "\ue72c",
    "train": "\ue7be",
    "play": "\ue768",
    "tune": "\ue9e9",
    "undo": "\ue7a7",
    "copy": "\ue8c8",
    "zoom_in": "\ue8a3",
    "zoom_out": "\ue71f",
    "fit": "\ue9a6",
    "eraser": "\ue75c",
    "move": "\ue7c2",
    "eye": "\ue7b3",
    "tag": "\ue8ec",
    "merge": "\ue81e",
    "split": "\ue8c6",
    "open": "\ue8a7",
    "image": "\ue91b",
    "check": "\ue73e",
    "search": "\ue721",
    "layers": "\ue81e",
    "chart": "\ue9d2",
    "pulse": "\ue9d9",
    "swap": "\ue8ab",
}

ICON_FONT_FILES = ("SegoeIcons.ttf", "segmdl2.ttf")


def _find_icon_font_file() -> Path | None:
    fonts_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for file_name in ICON_FONT_FILES:
        candidate = fonts_dir / file_name
        if candidate.exists():
            return candidate
    return None


class IconFactory:
    """Renders and caches tinted icon images for the lifetime of the application."""

    SUPERSAMPLE = 4

    def __init__(self, master: tk.Misc) -> None:
        self._master = master
        self._cache: dict[tuple[str, int, str], object] = {}
        self._font_file = _find_icon_font_file() if Image is not None else None
        self._fonts: dict[int, object] = {}

    @property
    def available(self) -> bool:
        return self._font_file is not None

    def get(self, name: str, size: int = 16, color: str = Palette.TEXT_SECONDARY):
        glyph = GLYPHS.get(name)
        if glyph is None or self._font_file is None:
            return None
        key = (name, int(size), color)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            image = self._render_glyph(glyph, int(size), color)
            photo = ImageTk.PhotoImage(image, master=self._master)
        except (OSError, ValueError, tk.TclError):
            return None
        self._cache[key] = photo
        return photo

    def _get_font(self, pixel_size: int):
        font = self._fonts.get(pixel_size)
        if font is None:
            font = ImageFont.truetype(str(self._font_file), pixel_size)
            self._fonts[pixel_size] = font
        return font

    def _render_glyph(self, glyph: str, size: int, color: str):
        big = size * self.SUPERSAMPLE
        mask = Image.new("L", (big, big), 0)
        draw = ImageDraw.Draw(mask)
        draw.text((big / 2, big / 2), glyph, font=self._get_font(big), fill=255, anchor="mm")
        mask = mask.resize((size, size), Image.LANCZOS)
        image = Image.new("RGBA", (size, size), color)
        image.putalpha(mask)
        return image

    def tile(self, name: str, size: int = 44, fg: str = Palette.ACCENT, bg: str = Palette.ACCENT_SOFT, outer: str = Palette.APP_BG):
        """Icon centred on a rounded square, composited on ``outer`` (the parent's background)."""
        glyph = GLYPHS.get(name)
        if glyph is None or self._font_file is None:
            return None
        key = (f"__tile__{name}|{bg}|{outer}", int(size), fg)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        try:
            scale = self.SUPERSAMPLE
            big = int(size) * scale
            canvas = Image.new("RGBA", (big, big), outer)
            ImageDraw.Draw(canvas).rounded_rectangle((0, 0, big - 1, big - 1), radius=int(big * 0.28), fill=bg)
            canvas = canvas.resize((int(size), int(size)), Image.LANCZOS)
            glyph_size = max(8, int(size * 0.5))
            glyph_image = self._render_glyph(glyph, glyph_size, fg)
            offset = ((int(size) - glyph_size) // 2, (int(size) - glyph_size) // 2)
            canvas.alpha_composite(glyph_image, offset)
            photo = ImageTk.PhotoImage(canvas, master=self._master)
        except (OSError, ValueError, tk.TclError):
            return None
        self._cache[key] = photo
        return photo

    def logo(self, size: int = 28):
        key = ("__logo__", int(size), "")
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if Image is None:
            return None
        try:
            photo = ImageTk.PhotoImage(render_logo(int(size)), master=self._master)
        except (OSError, ValueError, tk.TclError):
            return None
        self._cache[key] = photo
        return photo

    def window_icons(self) -> list:
        """The app mark in the sizes the system uses for window icons (title bars, taskbar, Alt+Tab), largest first."""
        icons = []
        for size in sorted(LOGO_ICON_SIZES, reverse=True):
            photo = self.logo(size)
            if photo is not None:
                icons.append(photo)
        return icons


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


LOGO_ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def render_logo(size: int):
    """App mark: rounded gradient tile with bounding-box corner brackets and a keypoint.

    Small sizes (window title bars, taskbar) get bolder strokes so the mark stays readable.
    """
    scale = 4
    big = size * scale
    start = _hex_to_rgb(Palette.ACCENT)
    end = _hex_to_rgb(Palette.ACCENT_SECONDARY)
    # The diagonal gradient is linear, so it is computed on a small grid and scaled up.
    steps = 32
    ramp = Image.new("RGBA", (steps, steps))
    ramp_pixels = ramp.load()
    for y_pos in range(steps):
        for x_pos in range(steps):
            t = (x_pos + y_pos) / (2 * (steps - 1))
            ramp_pixels[x_pos, y_pos] = (
                int(start[0] + (end[0] - start[0]) * t),
                int(start[1] + (end[1] - start[1]) * t),
                int(start[2] + (end[2] - start[2]) * t),
                255,
            )
    gradient = ramp.resize((big, big), Image.BILINEAR)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=int(big * 0.26), fill=255)
    tile = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    tile.paste(gradient, (0, 0), mask)

    draw = ImageDraw.Draw(tile)
    small = size < 32
    stroke = big * (0.1 if small else 0.075)
    # Outer corner of each bracket; the brackets are drawn as two bars meeting in a clean L.
    inset = big * 0.24 - stroke / 2
    arm = big * (0.2 if small else 0.17) + stroke / 2
    white = (255, 255, 255, 255)
    for x_dir, y_dir in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        x_corner = inset if x_dir > 0 else big - inset
        y_corner = inset if y_dir > 0 else big - inset
        for bar_width, bar_height in ((arm, stroke), (stroke, arm)):
            x_end = x_corner + bar_width * x_dir
            y_end = y_corner + bar_height * y_dir
            draw.rectangle(
                (min(x_corner, x_end), min(y_corner, y_end), max(x_corner, x_end) - 1, max(y_corner, y_end) - 1),
                fill=white,
            )
    radius = big * (0.1 if small else 0.085)
    center = big / 2
    draw.ellipse((center - radius, center - radius, center + radius, center + radius), fill=white)
    return tile.resize((size, size), Image.LANCZOS)


def pick_font_family(root: tk.Misc) -> tuple[str, str]:
    """Return (regular, semibold) font families available on this system."""
    try:
        families = set(tkfont.families(root))
    except tk.TclError:
        families = set()
    regular = "Segoe UI" if "Segoe UI" in families else "TkDefaultFont"
    semibold = "Segoe UI Semibold" if "Segoe UI Semibold" in families else regular
    return regular, semibold


class Fonts:
    REGULAR = "Segoe UI"
    SEMIBOLD = "Segoe UI Semibold"

    @classmethod
    def body(cls, size: int = 10) -> tuple:
        return (cls.REGULAR, size)

    @classmethod
    def strong(cls, size: int = 10) -> tuple:
        return (cls.SEMIBOLD, size) if cls.SEMIBOLD != cls.REGULAR else (cls.REGULAR, size, "bold")

    @classmethod
    def bold(cls, size: int = 10) -> tuple:
        return (cls.REGULAR, size, "bold")


def apply_theme(root: tk.Tk) -> ttk.Style:
    Fonts.REGULAR, Fonts.SEMIBOLD = pick_font_family(root)
    P = Palette
    base_font = Fonts.body(10)

    for font_name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(font_name, root).configure(family=Fonts.REGULAR, size=10)
        except tk.TclError:
            pass

    # Classic Tk widgets (dialogs, scroll canvases, listboxes) follow the palette too.
    # No global "*Font" here: ttk widgets have a -font option that would override style fonts.
    root.option_add("*Toplevel.background", P.APP_BG)
    root.option_add("*Frame.background", P.APP_BG)
    root.option_add("*Label.background", P.APP_BG)
    root.option_add("*Label.foreground", P.TEXT)
    root.option_add("*Canvas.background", P.APP_BG)
    root.option_add("*Canvas.highlightThickness", 0)
    for widget_class in ("Listbox", "Text"):
        root.option_add(f"*{widget_class}.background", P.SURFACE)
        root.option_add(f"*{widget_class}.foreground", P.TEXT)
        root.option_add(f"*{widget_class}.selectBackground", P.ACCENT)
        root.option_add(f"*{widget_class}.selectForeground", "#ffffff")
        root.option_add(f"*{widget_class}.relief", "flat")
        root.option_add(f"*{widget_class}.borderWidth", 0)
        root.option_add(f"*{widget_class}.highlightThickness", 1)
        root.option_add(f"*{widget_class}.highlightBackground", P.BORDER_STRONG)
        root.option_add(f"*{widget_class}.highlightColor", P.ACCENT)
    root.option_add("*TCombobox*Listbox.background", P.SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", P.TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", P.ACCENT_SOFT)
    root.option_add("*TCombobox*Listbox.selectForeground", P.ACCENT_TEXT)
    root.option_add("*TCombobox*Listbox.highlightThickness", 0)
    root.option_add("*TCombobox*Listbox.font", base_font)

    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")

    style.configure(
        ".",
        background=P.APP_BG,
        foreground=P.TEXT,
        font=base_font,
        bordercolor=P.BORDER_STRONG,
        lightcolor=P.APP_BG,
        darkcolor=P.APP_BG,
        troughcolor=P.BORDER,
        focuscolor=P.ACCENT_SOFT_BORDER,
        selectbackground=P.ACCENT,
        selectforeground="#ffffff",
        fieldbackground=P.SURFACE,
        insertcolor=P.TEXT,
        arrowcolor=P.TEXT_MUTED,
    )
    style.map(".", foreground=[("disabled", P.TEXT_DISABLED)])
    style.configure("TFrame", background=P.APP_BG)
    style.configure("TLabel", background=P.APP_BG, foreground=P.TEXT, space=8)
    style.configure("Muted.TLabel", foreground=P.TEXT_MUTED)
    style.configure("Header.TLabel", font=Fonts.strong(20), foreground=P.TEXT)
    style.configure("PageSubtitle.TLabel", font=Fonts.body(10), foreground=P.TEXT_MUTED)
    style.configure("SubHeader.TLabel", font=Fonts.strong(11), foreground=P.TEXT)
    style.configure("Section.TLabel", font=Fonts.bold(8), foreground=P.TEXT_MUTED)
    style.configure("Status.TLabel", foreground=P.TEXT_SECONDARY, background=P.SURFACE, padding=(10, 7))
    style.configure("TaskHeader.TLabel", font=Fonts.strong(15), foreground=P.TEXT)
    style.configure("Badge.TLabel", background=P.ACCENT_SOFT, foreground=P.ACCENT_TEXT, font=Fonts.strong(10), padding=(10, 3))
    style.configure("Toolbar.TFrame", background=P.APP_BG)
    style.configure("Divider.TFrame", background=P.BORDER_STRONG)

    # Buttons.
    button_padding = (12, 6)
    style.configure(
        "TButton",
        background=P.SURFACE,
        foreground=P.TEXT_SECONDARY,
        bordercolor=P.BORDER_STRONG,
        lightcolor=P.SURFACE,
        darkcolor=P.SURFACE,
        focuscolor=P.SURFACE,
        focusthickness=0,
        padding=button_padding,
        font=Fonts.body(10),
        space=7,
    )
    style.map(
        "TButton",
        background=[("disabled", P.SURFACE_ALT), ("pressed", P.BORDER), ("active", P.SURFACE_ALT)],
        lightcolor=[("disabled", P.SURFACE_ALT), ("pressed", P.BORDER), ("active", P.SURFACE_ALT)],
        darkcolor=[("disabled", P.SURFACE_ALT), ("pressed", P.BORDER), ("active", P.SURFACE_ALT)],
        bordercolor=[("disabled", P.BORDER), ("active", "#94a3b8")],
        foreground=[("disabled", P.TEXT_DISABLED), ("active", P.TEXT)],
    )
    style.configure(
        "Accent.TButton",
        background=P.ACCENT,
        foreground="#ffffff",
        bordercolor=P.ACCENT,
        lightcolor=P.ACCENT,
        darkcolor=P.ACCENT,
        focuscolor=P.ACCENT,
        font=Fonts.strong(10),
    )
    style.map(
        "Accent.TButton",
        background=[("disabled", P.ACCENT_SOFT_BORDER), ("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        lightcolor=[("disabled", P.ACCENT_SOFT_BORDER), ("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        darkcolor=[("disabled", P.ACCENT_SOFT_BORDER), ("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        bordercolor=[("disabled", P.ACCENT_SOFT_BORDER), ("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        foreground=[("disabled", "#ffffff"), ("active", "#ffffff")],
    )
    style.configure(
        "Danger.TButton",
        background=P.SURFACE,
        foreground=P.DANGER_TEXT,
        bordercolor=P.DANGER_BORDER,
        lightcolor=P.SURFACE,
        darkcolor=P.SURFACE,
    )
    style.map(
        "Danger.TButton",
        background=[("pressed", "#fee2e2"), ("active", P.DANGER_SOFT)],
        lightcolor=[("pressed", "#fee2e2"), ("active", P.DANGER_SOFT)],
        darkcolor=[("pressed", "#fee2e2"), ("active", P.DANGER_SOFT)],
        bordercolor=[("active", "#fca5a5")],
        foreground=[("disabled", P.TEXT_DISABLED), ("active", P.DANGER)],
    )
    style.configure(
        "Soft.TButton",
        background=P.ACCENT_SOFT,
        foreground=P.ACCENT_TEXT,
        bordercolor=P.ACCENT_SOFT_BORDER,
        lightcolor=P.ACCENT_SOFT,
        darkcolor=P.ACCENT_SOFT,
        font=Fonts.strong(10),
    )
    style.map(
        "Soft.TButton",
        background=[("pressed", P.ACCENT_SOFT_BORDER), ("active", "#e0e7ff")],
        lightcolor=[("pressed", P.ACCENT_SOFT_BORDER), ("active", "#e0e7ff")],
        darkcolor=[("pressed", P.ACCENT_SOFT_BORDER), ("active", "#e0e7ff")],
        bordercolor=[("active", "#a5b4fc")],
        foreground=[("disabled", P.TEXT_DISABLED), ("active", P.ACCENT_PRESSED)],
    )
    style.configure("Icon.TButton", padding=(7, 6))
    style.configure("Tool.TButton", anchor="w", padding=(10, 7))
    style.configure(
        "AccentTool.TButton",
        anchor="w",
        padding=(10, 7),
        background=P.ACCENT,
        foreground="#ffffff",
        bordercolor=P.ACCENT,
        lightcolor=P.ACCENT,
        darkcolor=P.ACCENT,
        focuscolor=P.ACCENT,
        font=Fonts.strong(10),
    )
    style.map(
        "AccentTool.TButton",
        background=[("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        lightcolor=[("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        darkcolor=[("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        bordercolor=[("pressed", P.ACCENT_PRESSED), ("active", P.ACCENT_HOVER)],
        foreground=[("active", "#ffffff")],
    )
    style.configure("Link.TButton", background=P.APP_BG, bordercolor=P.APP_BG, lightcolor=P.APP_BG, darkcolor=P.APP_BG, padding=(4, 4))
    style.map(
        "Link.TButton",
        background=[("pressed", P.BORDER), ("active", P.BORDER)],
        lightcolor=[("pressed", P.BORDER), ("active", P.BORDER)],
        darkcolor=[("pressed", P.BORDER), ("active", P.BORDER)],
        bordercolor=[("pressed", P.BORDER), ("active", P.BORDER)],
    )

    # Inputs.
    for input_style in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            input_style,
            fieldbackground=P.SURFACE,
            background=P.SURFACE,
            foreground=P.TEXT,
            bordercolor=P.BORDER_STRONG,
            lightcolor=P.SURFACE,
            darkcolor=P.SURFACE,
            arrowcolor=P.TEXT_MUTED,
            padding=(8, 5),
        )
        style.map(
            input_style,
            bordercolor=[("focus", P.ACCENT), ("hover", "#94a3b8")],
            lightcolor=[("focus", P.ACCENT_SOFT_BORDER)],
            fieldbackground=[("readonly", P.SURFACE), ("disabled", P.SURFACE_ALT)],
            foreground=[("disabled", P.TEXT_DISABLED)],
            arrowcolor=[("disabled", P.TEXT_DISABLED), ("hover", P.ACCENT)],
        )
    style.map(
        "TCombobox",
        selectbackground=[("readonly", P.SURFACE)],
        selectforeground=[("readonly", P.TEXT)],
        background=[("readonly", P.SURFACE), ("hover", P.SURFACE)],
    )
    for check_style in ("TCheckbutton", "TRadiobutton"):
        style.configure(
            check_style,
            background=P.APP_BG,
            foreground=P.TEXT,
            indicatorbackground=P.SURFACE,
            indicatorforeground=P.ACCENT,
            upperbordercolor=P.BORDER_STRONG,
            lowerbordercolor=P.BORDER_STRONG,
            focuscolor=P.APP_BG,
            padding=(2, 3),
        )
        style.map(
            check_style,
            background=[("active", P.APP_BG)],
            indicatorbackground=[("selected", P.ACCENT_SOFT), ("pressed", P.ACCENT_SOFT)],
            upperbordercolor=[("selected", P.ACCENT), ("active", P.ACCENT)],
            lowerbordercolor=[("selected", P.ACCENT), ("active", P.ACCENT)],
        )

    # Lists, tables and scrollbars.
    style.configure(
        "Treeview",
        background=P.SURFACE,
        fieldbackground=P.SURFACE,
        foreground=P.TEXT,
        bordercolor=P.BORDER,
        lightcolor=P.SURFACE,
        darkcolor=P.SURFACE,
        rowheight=30,
        font=Fonts.body(10),
    )
    style.map(
        "Treeview",
        background=[("selected", P.ACCENT_SOFT)],
        foreground=[("selected", P.ACCENT_TEXT)],
    )
    style.configure(
        "Treeview.Heading",
        background=P.SURFACE_ALT,
        foreground=P.TEXT_MUTED,
        bordercolor=P.BORDER,
        lightcolor=P.SURFACE_ALT,
        darkcolor=P.SURFACE_ALT,
        relief="flat",
        font=Fonts.strong(9),
        padding=(8, 6),
    )
    style.map("Treeview.Heading", background=[("active", P.BORDER)], lightcolor=[("active", P.BORDER)], darkcolor=[("active", P.BORDER)])
    for orient in ("Vertical", "Horizontal"):
        style.configure(
            f"{orient}.TScrollbar",
            background=P.BORDER_STRONG,
            troughcolor=P.APP_BG,
            bordercolor=P.APP_BG,
            lightcolor=P.BORDER_STRONG,
            darkcolor=P.BORDER_STRONG,
            arrowcolor=P.TEXT_MUTED,
            gripcount=0,
            arrowsize=12,
        )
        style.map(
            f"{orient}.TScrollbar",
            background=[("pressed", P.TEXT_MUTED), ("active", "#94a3b8")],
            lightcolor=[("pressed", P.TEXT_MUTED), ("active", "#94a3b8")],
            darkcolor=[("pressed", P.TEXT_MUTED), ("active", "#94a3b8")],
        )
    style.configure(
        "TProgressbar",
        background=P.ACCENT,
        troughcolor=P.BORDER,
        bordercolor=P.BORDER,
        lightcolor=P.ACCENT,
        darkcolor=P.ACCENT,
        thickness=10,
    )
    style.configure("TNotebook", background=P.APP_BG, bordercolor=P.BORDER, tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", background=P.BORDER, foreground=P.TEXT_MUTED, bordercolor=P.BORDER, padding=(14, 6))
    style.map(
        "TNotebook.Tab",
        background=[("selected", P.SURFACE), ("active", P.SURFACE_ALT)],
        foreground=[("selected", P.TEXT)],
        lightcolor=[("selected", P.SURFACE)],
    )
    style.configure("TLabelframe", background=P.APP_BG, bordercolor=P.BORDER_STRONG, lightcolor=P.APP_BG, darkcolor=P.APP_BG)
    style.configure("TLabelframe.Label", background=P.APP_BG, foreground=P.TEXT_SECONDARY, font=Fonts.strong(10))
    style.configure("TSeparator", background=P.BORDER)
    style.configure("TScale", background=P.ACCENT, troughcolor=P.BORDER, bordercolor=P.BORDER, lightcolor=P.ACCENT, darkcolor=P.ACCENT)
    style.configure("TPanedwindow", background=P.APP_BG)

    # Cards (project/task lists, result galleries).
    style.configure("Card.TFrame", background=P.SURFACE, bordercolor=P.BORDER, lightcolor=P.SURFACE, darkcolor=P.SURFACE, relief="solid", borderwidth=1)
    style.configure("SelectedCard.TFrame", background=P.ACCENT_SOFT, bordercolor=P.ACCENT, lightcolor=P.ACCENT_SOFT, darkcolor=P.ACCENT_SOFT, relief="solid", borderwidth=1)
    style.configure("HoverCard.TFrame", background=P.SURFACE, bordercolor="#a5b4fc", lightcolor=P.SURFACE, darkcolor=P.SURFACE, relief="solid", borderwidth=1)
    style.configure("CardInner.TFrame", background=P.SURFACE)
    style.configure("SelectedCardInner.TFrame", background=P.ACCENT_SOFT)
    style.configure("Preview.TFrame", background=P.PREVIEW_BG, relief="flat", borderwidth=0)
    style.configure("SelectedPreview.TFrame", background="#e0e7ff", relief="flat", borderwidth=0)
    style.configure("CardTitle.TLabel", background=P.SURFACE, foreground=P.TEXT, font=Fonts.strong(12))
    style.configure("CardBody.TLabel", background=P.SURFACE, foreground=P.TEXT_SECONDARY)
    style.configure("CardMuted.TLabel", background=P.SURFACE, foreground=P.TEXT_MUTED, font=Fonts.body(9))
    style.configure("CardChip.TLabel", background=P.SURFACE_ALT, foreground=P.TEXT_SECONDARY, font=Fonts.body(9), padding=(8, 2))
    style.configure("SelectedCardTitle.TLabel", background=P.ACCENT_SOFT, foreground=P.ACCENT_TEXT, font=Fonts.strong(12))
    style.configure("SelectedCardBody.TLabel", background=P.ACCENT_SOFT, foreground=P.TEXT_SECONDARY)
    style.configure("SelectedCardMuted.TLabel", background=P.ACCENT_SOFT, foreground=P.TEXT_MUTED, font=Fonts.body(9))
    style.configure("SelectedCardChip.TLabel", background="#e0e7ff", foreground=P.ACCENT_TEXT, font=Fonts.body(9), padding=(8, 2))
    style.configure("Card.TCheckbutton", background=P.SURFACE)
    style.map("Card.TCheckbutton", background=[("active", P.SURFACE)])
    style.configure("Card.TRadiobutton", background=P.SURFACE)
    style.map("Card.TRadiobutton", background=[("active", P.SURFACE)])
    style.configure("Panel.TFrame", background=P.SURFACE, bordercolor=P.BORDER, lightcolor=P.SURFACE, darkcolor=P.SURFACE, relief="solid", borderwidth=1)
    style.configure("PanelInner.TFrame", background=P.SURFACE)
    style.configure("PanelTitle.TLabel", background=P.SURFACE, foreground=P.TEXT, font=Fonts.strong(11))
    style.configure("PanelSection.TLabel", background=P.SURFACE, foreground=P.TEXT_MUTED, font=Fonts.bold(8))
    style.configure("PanelBody.TLabel", background=P.SURFACE, foreground=P.TEXT_SECONDARY)
    style.configure("PanelMuted.TLabel", background=P.SURFACE, foreground=P.TEXT_MUTED, font=Fonts.body(9))
    style.configure("PanelDanger.TLabel", background=P.SURFACE, foreground=P.DANGER_TEXT, font=Fonts.body(9))
    return style
