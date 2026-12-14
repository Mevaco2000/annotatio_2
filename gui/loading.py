"""Loading screen shown over the main window while a long operation runs in a worker thread.

``LoadingOverlay`` covers the application body (sidebar and page, the title bar stays usable),
so the page cannot be clicked while data is being changed in the background. Its API mirrors
``gui.dialogs.BatchProgressDialog`` (``status_var``, ``counter_var``, ``details_var``,
``progress``, ``set_indeterminate``, ``update_progress``, ``enable_cancel``, ``close``), so the
controller's polling loops work with either of them.
"""

from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

from gui.i18n import TrStringVar
from gui.theme import Fonts, Palette


class LoadingOverlay(tk.Frame):
    SPINNER_SIZE = 46
    SPINNER_STEP_MS = 28
    ELAPSED_STEP_MS = 500
    # ``set_fraction`` works on a fixed scale, fine enough for a smooth bar.
    FRACTION_SCALE = 1000

    def __init__(self, parent: tk.Misc, title: str, total_steps: int = 1, status: str = "") -> None:
        super().__init__(parent, bg=Palette.APP_BG, cursor="watch", bd=0, highlightthickness=0)
        self.total_steps = max(1, int(total_steps))
        self.status_var = TrStringVar(value=status or "Trwa operacja...")
        self.counter_var = TrStringVar(value="")
        self.details_var = TrStringVar(value="")
        self._cancel_callback = None
        self._cancel_requested = False
        self._spinner_angle = 0
        self._spinner_after_id: str | None = None
        self._elapsed_after_id: str | None = None
        self._started_at = time.monotonic()
        self._indeterminate = False
        try:
            self._previous_focus = self.focus_get()
        except (KeyError, tk.TclError):
            self._previous_focus = None

        card = tk.Frame(
            self,
            bg=Palette.SURFACE,
            highlightthickness=1,
            highlightbackground=Palette.BORDER_STRONG,
            padx=40,
            pady=30,
        )
        card.place(relx=0.5, rely=0.45, anchor="center")
        card.columnconfigure(0, weight=1)

        self._spinner = tk.Canvas(
            card,
            width=self.SPINNER_SIZE,
            height=self.SPINNER_SIZE,
            bg=Palette.SURFACE,
            highlightthickness=0,
            bd=0,
        )
        self._spinner.grid(row=0, column=0, pady=(0, 16))
        inset = 4
        size = self.SPINNER_SIZE - inset
        self._spinner.create_oval(inset, inset, size, size, outline=Palette.ACCENT_SOFT, width=5)
        self._spinner_arc = self._spinner.create_arc(
            inset, inset, size, size, start=90, extent=100, style="arc", outline=Palette.ACCENT, width=5
        )

        tk.Label(card, text=title, bg=Palette.SURFACE, fg=Palette.TEXT, font=Fonts.strong(14)).grid(row=1, column=0)
        tk.Label(
            card,
            textvariable=self.status_var,
            bg=Palette.SURFACE,
            fg=Palette.TEXT_SECONDARY,
            font=Fonts.body(10),
            wraplength=460,
            justify="center",
        ).grid(row=2, column=0, pady=(6, 0))
        self.progress = ttk.Progressbar(card, mode="determinate", maximum=self.total_steps, value=0, length=440)
        self.progress.grid(row=3, column=0, pady=(16, 6))
        tk.Label(card, textvariable=self.counter_var, bg=Palette.SURFACE, fg=Palette.TEXT_MUTED, font=Fonts.body(9)).grid(
            row=4, column=0
        )
        tk.Label(
            card,
            textvariable=self.details_var,
            bg=Palette.SURFACE,
            fg=Palette.TEXT_MUTED,
            font=Fonts.body(9),
            wraplength=460,
            justify="center",
        ).grid(row=5, column=0, pady=(4, 0))
        self.cancel_button = ttk.Button(card, text="Anuluj", command=self._request_cancel)

        self.place(x=0, y=0, relwidth=1.0, relheight=1.0)
        self.lift()
        # Keyboard focus goes to the overlay; without the toplevel in its bind tags the page's
        # window-level shortcuts (A/D, Delete, Enter...) do not fire while the operation runs.
        self.configure(takefocus=1)
        self.bindtags((str(self), "all"))
        try:
            self.focus_set()
        except tk.TclError:
            pass
        self._animate_spinner()
        self._update_elapsed()
        self.update_idletasks()

    # ------------------------------------------------------------------ BatchProgressDialog API

    def set_indeterminate(self, enabled: bool) -> None:
        if not self.winfo_exists():
            return
        if enabled and not self._indeterminate:
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        elif not enabled and self._indeterminate:
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self._indeterminate = bool(enabled)
        if self._indeterminate:
            self._show_elapsed()

    def set_progress(self, completed: int, total: int) -> None:
        if not self.winfo_exists():
            return
        safe_total = max(1, int(total))
        self.set_indeterminate(False)
        self.progress.configure(maximum=safe_total, value=max(0, min(int(completed), safe_total)))
        self.counter_var.set(f"{int(completed)} / {int(total)}")

    def set_fraction(self, fraction: float, counter: str = "") -> None:
        """Show ``fraction`` (0-1) of the whole operation; ``counter`` describes the current step (e.g. "120 / 800")."""
        if not self.winfo_exists():
            return
        bounded = max(0.0, min(float(fraction), 1.0))
        self.set_indeterminate(False)
        self.progress.configure(maximum=self.FRACTION_SCALE, value=round(bounded * self.FRACTION_SCALE))
        percent = f"{bounded * 100:.0f}%"
        self.counter_var.set(f"{percent}  ·  {counter}" if counter else percent)

    def update_progress(self, completed_steps: int, current_image_name: str, total_annotations: int) -> None:
        bounded_steps = max(0, min(int(completed_steps), self.total_steps))
        self.set_progress(bounded_steps, self.total_steps)
        self.status_var.set(f"Autolabeling obrazu {bounded_steps}/{self.total_steps}: {current_image_name}")
        self.details_var.set(f"Dodane annotacje lacznie: {total_annotations}")

    def enable_cancel(self, callback) -> None:
        self._cancel_callback = callback
        self.cancel_button.grid(row=6, column=0, pady=(18, 0))

    def _request_cancel(self) -> None:
        if self._cancel_callback is None or self._cancel_requested:
            return
        self._cancel_requested = True
        self.cancel_button.state(["disabled"])
        self.status_var.set("Anulowanie...")
        self.details_var.set("Kończenie bieżącego kroku obliczeń.")
        self._cancel_callback()

    def _refresh(self) -> None:
        if self.winfo_exists():
            self.update_idletasks()

    def close(self) -> None:
        for attribute in ("_spinner_after_id", "_elapsed_after_id"):
            after_id = getattr(self, attribute)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, attribute, None)
        if not self.winfo_exists():
            return
        self.progress.stop()
        previous_focus = self._previous_focus
        self.destroy()
        try:
            if previous_focus is not None and previous_focus.winfo_exists():
                previous_focus.focus_set()
        except (KeyError, tk.TclError):
            pass

    # ------------------------------------------------------------------ elapsed time

    def _show_elapsed(self) -> None:
        """While the length of the work is unknown, the counter shows how long it has been running."""
        elapsed = int(time.monotonic() - self._started_at)
        minutes, seconds = divmod(elapsed, 60)
        self.counter_var.set(f"Czas: {minutes}:{seconds:02d}")

    def _update_elapsed(self) -> None:
        self._elapsed_after_id = None
        if not self.winfo_exists():
            return
        if self._indeterminate:
            self._show_elapsed()
        self._elapsed_after_id = self.after(self.ELAPSED_STEP_MS, self._update_elapsed)

    # ------------------------------------------------------------------ spinner

    def _animate_spinner(self) -> None:
        self._spinner_after_id = None
        if not self.winfo_exists():
            return
        self._spinner_angle = (self._spinner_angle - 12) % 360
        # The arc also "breathes" so the motion is visible even when the event loop stutters.
        extent = 70 + 50 * abs(((self._spinner_angle // 6) % 30) - 15) / 15
        self._spinner.itemconfigure(self._spinner_arc, start=self._spinner_angle, extent=extent)
        self._spinner_after_id = self.after(self.SPINNER_STEP_MS, self._animate_spinner)
