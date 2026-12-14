"""Collapsible tool rail of the annotation page.

Collapsed, the rail is a narrow strip of icons next to the image. Expanded, it shows the
texts as well and is drawn *over* the image (it is placed, not gridded), so opening it
never shrinks or re-scales the picture.
"""

from __future__ import annotations

import tkinter as tk

from gui.theme import Fonts, Palette


class RailButton(tk.Frame):
    """Icon + text button of the tool rail. ``configure(text=...)`` changes the caption."""

    HEIGHT = 36
    ICON_SIZE = 18
    VARIANTS = {
        # variant: (background, hover background, foreground)
        "default": (Palette.SURFACE, Palette.BORDER, Palette.TEXT_SECONDARY),
        "accent": (Palette.ACCENT, Palette.ACCENT_HOVER, "#ffffff"),
        "danger": (Palette.SURFACE, Palette.DANGER_SOFT, Palette.DANGER_TEXT),
        "active": (Palette.ACCENT_SOFT, "#e0e7ff", Palette.ACCENT_TEXT),
    }

    def __init__(
        self,
        rail: "ToolRail",
        parent: tk.Misc,
        text: str,
        icon_name: str | None,
        command,
        variant: str = "default",
    ) -> None:
        super().__init__(parent, height=self.HEIGHT, cursor="hand2", bd=0, highlightthickness=0)
        self.grid_propagate(False)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self._rail = rail
        self._command = command
        self._variant = variant if variant in self.VARIANTS else "default"
        self._base_variant = self._variant
        self._hover = False
        self._icon_name = icon_name
        self._fallback = (text.strip()[:2] or "?") if text else "?"
        self._icon_label = tk.Label(self, bd=0, cursor="hand2", width=1)
        self._icon_label.grid(row=0, column=0, sticky="nsw")
        self._text_label = tk.Label(self, text=text, anchor="w", bd=0, cursor="hand2", font=Fonts.body(10))
        self._text_label.grid(row=0, column=1, sticky="ew", padx=(2, 10))
        for widget in (self, self._icon_label, self._text_label):
            widget.bind("<Enter>", self._on_enter, add="+")
            widget.bind("<Leave>", self._on_leave, add="+")
            widget.bind("<ButtonRelease-1>", self._on_click, add="+")
        self._paint()

    # ------------------------------------------------------------------ public API

    def configure(self, cnf=None, **kw):  # noqa: D401 - tkinter API name
        if isinstance(cnf, dict):
            kw = {**cnf, **kw}
            cnf = None
        if "text" in kw:
            self._text_label.configure(text=kw.pop("text"))
        if not kw and cnf is None:
            return None
        return super().configure(cnf, **kw)

    config = configure

    def text(self) -> str:
        return str(self._text_label.cget("text"))

    @property
    def hover_target(self) -> tk.Label:
        """Widget that carries the tooltip (the icon is the only visible part of a collapsed rail)."""
        return self._icon_label

    def set_active(self, active: bool) -> None:
        self._variant = "active" if active else self._base_variant
        self._paint()

    def set_compact(self, compact: bool) -> None:
        if compact:
            self._text_label.grid_remove()
        else:
            self._text_label.grid()
        self._paint()

    # ------------------------------------------------------------------ painting and events

    def _paint(self) -> None:
        background, hover_background, foreground = self.VARIANTS[self._variant]
        color = hover_background if self._hover else background
        icon = self._rail.icon(self._icon_name, self.ICON_SIZE, foreground)
        icon_width = ToolRail.COLLAPSED_WIDTH - 2 * ToolRail.BUTTON_PADX - 2
        self._icon_label.configure(
            image=icon if icon is not None else "",
            text="" if icon is not None else self._fallback,
            width=icon_width if icon is not None else 3,
            bg=color,
            fg=foreground,
        )
        self._text_label.configure(
            bg=color,
            fg=foreground,
            font=Fonts.strong(10) if self._variant in {"accent", "active"} else Fonts.body(10),
        )
        super().configure(bg=color)

    def _on_enter(self, _event=None) -> None:
        self._hover = True
        self._paint()

    def _on_leave(self, _event=None) -> None:
        widget = self._rail.widget_under_pointer()
        if widget in (self, self._icon_label, self._text_label):
            return
        self._hover = False
        self._paint()

    def _on_click(self, _event=None) -> None:
        if self._rail.widget_under_pointer() not in (self, self._icon_label, self._text_label):
            return
        if self._command is not None:
            self._command()


class ToolRail(tk.Frame):
    COLLAPSED_WIDTH = 52
    EXPANDED_WIDTH = 296
    BUTTON_PADX = 6

    def __init__(self, parent: tk.Misc, icons, tooltip_factory, title: str, on_toggle=None) -> None:
        super().__init__(parent, bg=Palette.SURFACE, highlightthickness=1, highlightbackground=Palette.BORDER_STRONG, bd=0)
        self._icons = icons
        self._tooltip_factory = tooltip_factory
        self._on_toggle = on_toggle
        self._expanded = False
        self._title = title
        self._section_labels: list[tk.Label] = []
        self._buttons: list[RailButton] = []
        self._footer: tk.Label | None = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        self.toggle_button = RailButton(self, self, title, "menu", self.toggle)
        self.toggle_button.grid(row=0, column=0, sticky="ew", padx=self.BUTTON_PADX, pady=(6, 4))
        self._tooltip_factory(
            self.toggle_button.hover_target,
            lambda: "Rozwiń narzędzia" if not self._expanded else "Zwiń narzędzia",
        )
        tk.Frame(self, bg=Palette.BORDER, height=1).grid(row=1, column=0, sticky="ew", padx=self.BUTTON_PADX, pady=(0, 4))
        self.body = tk.Frame(self, bg=Palette.SURFACE)
        self.body.grid(row=2, column=0, sticky="nsew")
        self.body.columnconfigure(0, weight=1)
        self._next_row = 0
        self._apply_state()

    # ------------------------------------------------------------------ building

    def icon(self, name: str | None, size: int, color: str):
        if not name or self._icons is None:
            return None
        return self._icons.get(name, size, color)

    def widget_under_pointer(self):
        try:
            return self.winfo_containing(*self.winfo_pointerxy())
        except (KeyError, tk.TclError):
            return None

    def add_section(self, title: str) -> None:
        if self._next_row > 0:
            tk.Frame(self.body, bg=Palette.BORDER, height=1).grid(
                row=self._next_row, column=0, sticky="ew", padx=self.BUTTON_PADX + 4, pady=(7, 3)
            )
            self._next_row += 1
        label = tk.Label(self.body, text=title, bg=Palette.SURFACE, fg=Palette.TEXT_MUTED, font=Fonts.bold(8), anchor="w")
        label.grid(row=self._next_row, column=0, sticky="ew", padx=(self.BUTTON_PADX + 8, 6), pady=(2, 2))
        self._section_labels.append(label)
        self._next_row += 1
        self._apply_state()

    def add_button(self, text: str, icon_name: str | None, command, tooltip=None, variant: str = "default") -> RailButton:
        button = RailButton(self, self.body, text, icon_name, command, variant)
        button.grid(row=self._next_row, column=0, sticky="ew", padx=self.BUTTON_PADX, pady=1)
        self._next_row += 1
        self._buttons.append(button)
        # Collapsed: the tooltip names the tool; expanded: only the optional longer description.
        self._tooltip_factory(
            button.hover_target,
            lambda: (tooltip() if callable(tooltip) else tooltip) if self._expanded else (
                (tooltip() if callable(tooltip) else tooltip) or button.text()
            ),
        )
        button.set_compact(not self._expanded)
        return button

    def add_footer(self, text: str) -> None:
        self.body.rowconfigure(self._next_row, weight=1)
        self._next_row += 1
        self._footer = tk.Label(
            self.body,
            text=text,
            bg=Palette.SURFACE,
            fg=Palette.TEXT_MUTED,
            font=Fonts.body(9),
            justify="left",
            anchor="sw",
            wraplength=self.EXPANDED_WIDTH - 30,
        )
        self._footer.grid(row=self._next_row, column=0, sticky="sew", padx=(self.BUTTON_PADX + 8, 8), pady=(8, 10))
        self._next_row += 1
        self._apply_state()

    # ------------------------------------------------------------------ state

    @property
    def expanded(self) -> bool:
        return self._expanded

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)
        if self._on_toggle is not None:
            self._on_toggle(self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        if bool(expanded) == self._expanded and self.winfo_manager() == "place":
            return
        self._expanded = bool(expanded)
        self._apply_state()

    def collapse(self) -> bool:
        """Collapse an expanded rail; True when it was expanded (and the toggle callback ran)."""
        if not self._expanded:
            return False
        self.toggle()
        return True

    def _apply_state(self) -> None:
        compact = not self._expanded
        self.toggle_button.set_compact(compact)
        for button in self._buttons:
            button.set_compact(compact)
        for label in self._section_labels:
            if compact:
                label.grid_remove()
            else:
                label.grid()
        if self._footer is not None:
            if compact:
                self._footer.grid_remove()
            else:
                self._footer.grid()
        if self.winfo_manager() == "place":
            self.place_configure(width=self.EXPANDED_WIDTH if self._expanded else self.COLLAPSED_WIDTH)
            self.lift()
