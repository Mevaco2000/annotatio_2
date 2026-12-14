"""Interactive map of label positions (label position analysis page).

The map shows a density or coverage grid of a label class over the image area (in the
proportions of the task's images), the typical region of the class, optionally every label of
the class as a dot, and the flagged labels as markers (errors: red circles, warnings: amber
triangles). Hovering a point outlines its label and shows what it is; clicking it calls
``on_open(target)``, so the page can open that label in the editor.

A target is a dict with ``kind`` ("error", "warning" or "label"), ``bbox`` (normalised
x0, y0, x1, y1), ``annotation_id``, ``image_id``, ``title`` and ``lines`` (tooltip text).
"""

from __future__ import annotations

import math
import tkinter as tk

try:
    from PIL import Image, ImageTk
except ImportError:  # pragma: no cover - Pillow is a hard requirement of the app
    Image = None
    ImageTk = None

from gui.i18n import tr
from gui.theme import Fonts, Palette

# Sequential ramp, one hue from light to dark; zero recedes to the surface colour.
DENSITY_STOPS = (
    (0.0, "#f8fafc"),
    (0.06, "#cce3fd"),
    (0.25, "#9dc8f7"),
    (0.45, "#519ced"),
    (0.65, "#2370cd"),
    (0.85, "#1757ac"),
    (1.0, "#0e3d7e"),
)
ERROR_COLOR = "#dc3c3d"
WARNING_COLOR = "#fbb315"
WARNING_OUTLINE = "#92400e"
POINT_COLOR = "#0f172a"
RING_COLOR = "#ffffff"
HIGHLIGHT_COLOR = Palette.ACCENT_PRESSED
REGION_COLOR = "#0f172a"


def _hex_rgb(value: str) -> tuple[int, int, int]:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def _build_lut() -> list[int]:
    stops = [(position, _hex_rgb(color)) for position, color in DENSITY_STOPS]
    lut: list[int] = []
    for index in range(256):
        value = index / 255
        for (start, start_color), (end, end_color) in zip(stops, stops[1:]):
            if value <= end:
                fraction = 0.0 if end == start else (value - start) / (end - start)
                lut.extend(round(start_color[channel] + (end_color[channel] - start_color[channel]) * fraction) for channel in range(3))
                break
    return lut


_LUT = _build_lut()


def render_grid(grid: list[list[float]] | None, size: tuple[int, int]):
    """RGB image of a 0-1 grid; square root, so sparse regions stay visible next to hot spots."""
    width, height = max(1, int(size[0])), max(1, int(size[1]))
    rows = len(grid or [])
    columns = len(grid[0]) if rows else 0
    if not rows or not columns:
        return Image.new("RGB", (width, height), DENSITY_STOPS[0][1])
    small = Image.new("L", (columns, rows))
    small.putdata([round(math.sqrt(max(0.0, min(1.0, float(value)))) * 255) for row in grid for value in row])
    image = small.resize((width, height), Image.Resampling.BILINEAR)
    image.putpalette(_LUT)
    return image.convert("RGB")


def build_position_legend(parent: tk.Misc, background: str = Palette.SURFACE) -> tk.Frame:
    """Two-line legend: the colour scale and the meaning of the marks."""
    frame = tk.Frame(parent, bg=background)
    label_options = {"bg": background, "fg": Palette.TEXT_MUTED, "font": Fonts.body(8)}

    scale_row = tk.Frame(frame, bg=background)
    scale_row.grid(row=0, column=0, sticky="w")
    tk.Label(scale_row, text="rzadko", **label_options).pack(side="left")
    if Image is not None and ImageTk is not None:
        gradient = Image.new("L", (110, 10))
        gradient.putdata([round(math.sqrt(column / 109) * 255) for _row in range(10) for column in range(110)])
        gradient.putpalette(_LUT)
        photo = ImageTk.PhotoImage(gradient.convert("RGB"))
        swatch = tk.Label(scale_row, image=photo, bd=0, bg=Palette.BORDER_STRONG, padx=1, pady=1)
        swatch._legend_photo = photo
        swatch.pack(side="left", padx=6)
    tk.Label(scale_row, text="często", **label_options).pack(side="left")

    marks_row = tk.Frame(frame, bg=background)
    marks_row.grid(row=1, column=0, sticky="w", pady=(4, 0))

    def mark(draw, text: str) -> None:
        canvas = tk.Canvas(marks_row, width=16, height=16, bg=background, highlightthickness=0)
        draw(canvas)
        canvas.pack(side="left")
        tk.Label(marks_row, text=text, **label_options).pack(side="left", padx=(2, 10))

    mark(lambda canvas: canvas.create_oval(3, 3, 13, 13, fill=ERROR_COLOR, outline=RING_COLOR, width=1), "błąd")
    mark(lambda canvas: canvas.create_polygon(8, 2, 14, 13, 2, 13, fill=WARNING_COLOR, outline=WARNING_OUTLINE), "ostrzeżenie")
    mark(lambda canvas: canvas.create_oval(6, 6, 10, 10, fill=POINT_COLOR, outline=""), "etykieta")
    mark(lambda canvas: canvas.create_rectangle(2, 3, 14, 13, outline=REGION_COLOR, dash=(3, 2)), "typowy obszar środków (25-75%)")
    return frame


class PositionMap(tk.Canvas):
    HIT_RADIUS = 7
    MARKER_LIMIT = 4000
    PADDING = 6

    def __init__(self, parent: tk.Misc, on_open=None, aspect: float = 4 / 3, **kwargs) -> None:
        kwargs.setdefault("background", Palette.SURFACE)
        super().__init__(parent, highlightthickness=0, **kwargs)
        self._on_open = on_open
        self._aspect = float(aspect) if aspect and aspect > 0 else 4 / 3
        self._grid: list[list[float]] | None = None
        self._points: list[dict] = []
        self._markers: list[dict] = []
        self._region: tuple[float, float, float, float] | None = None
        self._median: tuple[float, float] | None = None
        self._empty_text = ""
        self._photo = None
        self._area = (0, 0, 1, 1)
        self._targets: dict[int, dict] = {}
        self._positions: dict[int, tuple[float, float]] = {}
        self._markers_by_annotation: dict[int, dict] = {}
        self._hovered: dict | None = None
        self._external_annotation_id: int | None = None
        self._redraw_job: str | None = None
        self.bind("<Configure>", lambda _event: self._schedule_redraw())
        self.bind("<Motion>", self._on_motion)
        self.bind("<Leave>", lambda _event: self._show_hover(None))
        self.bind("<Button-1>", self._on_click)

    # ------------------------------------------------------------------ content

    def set_content(
        self,
        grid: list[list[float]] | None,
        points: list[dict],
        markers: list[dict],
        region: tuple[float, float, float, float] | None = None,
        median: tuple[float, float] | None = None,
        empty_text: str = "",
    ) -> None:
        self._grid = grid
        self._points = list(points)
        # Errors are drawn last, so they lie on top of the warnings.
        limited = list(markers)[: self.MARKER_LIMIT]
        self._markers = [marker for marker in limited if marker.get("kind") != "error"] + [
            marker for marker in limited if marker.get("kind") == "error"
        ]
        self._markers_by_annotation = {int(marker["annotation_id"]): marker for marker in self._markers}
        self._region = tuple(region) if region else None
        self._median = tuple(median) if median else None
        self._empty_text = empty_text
        self.redraw()

    def highlight(self, annotation_id: int | None) -> None:
        """Outline the label of a list entry (``None`` clears it)."""
        if annotation_id == self._external_annotation_id:
            return
        self._external_annotation_id = annotation_id
        self._draw_external_highlight()

    # ------------------------------------------------------------------ drawing

    def _schedule_redraw(self) -> None:
        if self._redraw_job is not None:
            self.after_cancel(self._redraw_job)
        self._redraw_job = self.after(60, self.redraw)

    def redraw(self) -> None:
        self._redraw_job = None
        self.delete("all")
        self._targets.clear()
        self._positions.clear()
        self._hovered = None
        width, height = self.winfo_width(), self.winfo_height()
        if width < 20 or height < 20 or Image is None or ImageTk is None:
            return
        available_width = width - 2 * self.PADDING
        available_height = height - 2 * self.PADDING
        if available_width / max(1, available_height) > self._aspect:
            area_height = available_height
            area_width = area_height * self._aspect
        else:
            area_width = available_width
            area_height = area_width / self._aspect
        area_width, area_height = max(1, int(area_width)), max(1, int(area_height))
        left, top = (width - area_width) // 2, (height - area_height) // 2
        self._area = (left, top, area_width, area_height)

        self._photo = ImageTk.PhotoImage(render_grid(self._grid, (area_width, area_height)))
        self.create_image(left, top, image=self._photo, anchor="nw")
        self.create_rectangle(left - 1, top - 1, left + area_width, top + area_height, outline=Palette.BORDER_STRONG)
        if self._empty_text and not self._points and not self._markers:
            self.create_text(
                left + area_width / 2,
                top + area_height / 2,
                text=tr(self._empty_text),
                fill=Palette.TEXT_MUTED,
                font=Fonts.body(9),
                width=max(80, area_width - 40),
                justify="center",
            )

        if self._region:
            x0, y0 = self._to_canvas(self._region[0], self._region[1])
            x1, y1 = self._to_canvas(self._region[2], self._region[3])
            self.create_rectangle(x0, y0, x1, y1, outline=RING_COLOR, width=3)
            self.create_rectangle(x0, y0, x1, y1, outline=REGION_COLOR, width=1, dash=(4, 3))
        if self._median:
            center_x, center_y = self._to_canvas(*self._median)
            for color, line_width in ((RING_COLOR, 4), (REGION_COLOR, 2)):
                self.create_line(center_x - 6, center_y, center_x + 6, center_y, fill=color, width=line_width)
                self.create_line(center_x, center_y - 6, center_x, center_y + 6, fill=color, width=line_width)

        for point in self._points:
            x_value, y_value = self._center_on_canvas(point)
            item = self.create_oval(x_value - 2, y_value - 2, x_value + 2, y_value + 2, fill=POINT_COLOR, outline="")
            self._add_target(item, point, x_value, y_value)
        for marker in self._markers:
            x_value, y_value = self._center_on_canvas(marker)
            if marker.get("kind") == "error":
                item = self.create_oval(x_value - 5, y_value - 5, x_value + 5, y_value + 5, fill=ERROR_COLOR, outline=RING_COLOR, width=2)
                self._add_target(item, marker, x_value, y_value)
            else:
                corners = (x_value, y_value - 6.5, x_value + 6, y_value + 4.5, x_value - 6, y_value + 4.5)
                halo = self.create_polygon(*corners, fill=RING_COLOR, outline=RING_COLOR, width=4)
                item = self.create_polygon(*corners, fill=WARNING_COLOR, outline=WARNING_OUTLINE, width=1)
                self._add_target(halo, marker, x_value, y_value)
                self._add_target(item, marker, x_value, y_value)
        self._draw_external_highlight()

    def _add_target(self, item: int, target: dict, x_value: float, y_value: float) -> None:
        self._targets[item] = target
        self._positions[id(target)] = (x_value, y_value)

    def _to_canvas(self, x_value: float, y_value: float) -> tuple[float, float]:
        left, top, width, height = self._area
        return left + min(1.0, max(0.0, float(x_value))) * width, top + min(1.0, max(0.0, float(y_value))) * height

    def _center_on_canvas(self, target: dict) -> tuple[float, float]:
        x0, y0, x1, y1 = target["bbox"]
        # Labels reaching outside the image are pinned to its border.
        return self._to_canvas((float(x0) + float(x1)) / 2, (float(y0) + float(y1)) / 2)

    def _draw_target_outline(self, target: dict, tag: str) -> None:
        left, top, width, height = self._area
        canvas_width, canvas_height = self.winfo_width(), self.winfo_height()
        x0, y0, x1, y1 = (float(value) for value in target["bbox"])
        box = (
            min(canvas_width, max(0.0, left + x0 * width)),
            min(canvas_height, max(0.0, top + y0 * height)),
            min(canvas_width, max(0.0, left + x1 * width)),
            min(canvas_height, max(0.0, top + y1 * height)),
        )
        if box[2] - box[0] >= 3 or box[3] - box[1] >= 3:
            self.create_rectangle(*box, outline=RING_COLOR, width=4, tags=(tag,))
            self.create_rectangle(*box, outline=HIGHLIGHT_COLOR, width=2, tags=(tag,))
        position = self._positions.get(id(target))
        if position is not None:
            x_value, y_value = position
            self.create_oval(x_value - 9, y_value - 9, x_value + 9, y_value + 9, outline=RING_COLOR, width=4, tags=(tag,))
            self.create_oval(x_value - 9, y_value - 9, x_value + 9, y_value + 9, outline=HIGHLIGHT_COLOR, width=2, tags=(tag,))

    def _draw_external_highlight(self) -> None:
        self.delete("external")
        if self._external_annotation_id is None:
            return
        target = self._markers_by_annotation.get(int(self._external_annotation_id))
        if target is not None and id(target) in self._positions:
            self._draw_target_outline(target, "external")
            self.tag_raise("hover")

    # ------------------------------------------------------------------ interaction

    def _target_at(self, x_value: float, y_value: float) -> dict | None:
        radius = self.HIT_RADIUS
        priorities = {"error": 0, "warning": 1}
        best: dict | None = None
        best_key: tuple[int, float] | None = None
        for item in self.find_overlapping(x_value - radius, y_value - radius, x_value + radius, y_value + radius):
            target = self._targets.get(item)
            if target is None:
                continue
            target_x, target_y = self._positions[id(target)]
            key = (priorities.get(str(target.get("kind")), 2), (target_x - x_value) ** 2 + (target_y - y_value) ** 2)
            if best_key is None or key < best_key:
                best, best_key = target, key
        return best

    def _on_motion(self, event: tk.Event) -> None:
        self._show_hover(self._target_at(event.x, event.y), event.x, event.y)

    def _on_click(self, event: tk.Event) -> None:
        target = self._target_at(event.x, event.y)
        if target is not None and self._on_open is not None:
            self._on_open(target)

    def _show_hover(self, target: dict | None, x_value: float = 0, y_value: float = 0) -> None:
        self.delete("hover")
        self._hovered = target
        if target is None:
            self.configure(cursor="")
            return
        self.configure(cursor="hand2")
        self._draw_target_outline(target, "hover")
        lines = [tr(str(target.get("title") or ""))]
        lines.extend(tr(str(line)) for line in target.get("lines") or [])
        lines.append(tr("Kliknij, aby otworzyć etykietę w edytorze."))
        text_item = self.create_text(
            0,
            0,
            text="\n".join(line for line in lines if line),
            anchor="nw",
            fill=Palette.TOOLTIP_TEXT,
            font=Fonts.body(9),
            width=320,
            tags=("hover",),
        )
        text_box = self.bbox(text_item)
        if not text_box:
            return
        box_width = text_box[2] - text_box[0] + 16
        box_height = text_box[3] - text_box[1] + 12
        left = x_value + 16
        top = y_value + 16
        if left + box_width > self.winfo_width():
            left = x_value - 16 - box_width
        if top + box_height > self.winfo_height():
            top = y_value - 16 - box_height
        left, top = max(2, left), max(2, top)
        self.coords(text_item, left + 8, top + 6)
        background = self.create_rectangle(
            left, top, left + box_width, top + box_height, fill=Palette.TOOLTIP_BG, outline=Palette.TOOLTIP_BG, tags=("hover",)
        )
        self.tag_raise(text_item, background)
