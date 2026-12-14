from __future__ import annotations

from collections import OrderedDict
import ctypes
import ctypes.wintypes
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import tkinter as tk
from tkinter import ttk

from gui.i18n import LANGUAGE_NAMES, TrStringVar, get_language, tr
from gui.loading import LoadingOverlay
from gui.position_map import PositionMap, build_position_legend
from gui.theme import Fonts, IconFactory, Palette, apply_theme
from gui.tool_rail import ToolRail
from model.entities import AnnotationRecord, LabelTemplate, ProjectDetails, ProjectSummary, SessionState, TaskSummary

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError:
    Image = None
    ImageOps = None
    ImageTk = None


class HoverToolTip:
    def __init__(self, widget: tk.Widget, text_provider, side: str = "bottom") -> None:
        self.widget = widget
        self.text_provider = text_provider
        self.side = side
        self.tip_window: tk.Toplevel | None = None
        self.widget.bind("<Enter>", self._show, add="+")
        self.widget.bind("<Leave>", self._hide, add="+")
        self.widget.bind("<ButtonPress>", self._hide, add="+")
        self.widget.bind("<Destroy>", self._hide, add="+")

    def _show(self, _event=None) -> None:
        text = self.text_provider() if callable(self.text_provider) else str(self.text_provider)
        if not text:
            return
        self._hide()
        if self.side == "right":
            x_pos = self.widget.winfo_rootx() + self.widget.winfo_width() + 8
            y_pos = self.widget.winfo_rooty() + max(0, self.widget.winfo_height() // 2 - 14)
        else:
            x_pos = self.widget.winfo_rootx() + 16
            y_pos = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)
        self.tip_window.wm_geometry(f"+{x_pos}+{y_pos}")
        try:
            self.tip_window.attributes("-topmost", True)
        except tk.TclError:
            pass
        tk.Label(
            self.tip_window,
            text=text,
            justify="left",
            wraplength=360,
            background=Palette.TOOLTIP_BG,
            foreground=Palette.TOOLTIP_TEXT,
            font=Fonts.body(9),
            borderwidth=0,
            padx=10,
            pady=6,
        ).pack()

    def _hide(self, _event=None) -> None:
        if self.tip_window is not None:
            self.tip_window.destroy()
            self.tip_window = None


class AppView(tk.Tk):
    SIDEBAR_EXPANDED_WIDTH = 212
    SIDEBAR_COLLAPSED_WIDTH = 64
    TITLEBAR_HEIGHT = 42
    TASK_CANVAS_WIDTH = 900
    TASK_CANVAS_HEIGHT = 620
    TASK_MAX_BITMAP_PIXELS = 16_000_000
    TASK_MAX_BITMAP_EDGE = 4096
    SPLASH_DURATION_MS = 1100

    def __init__(self) -> None:
        self._set_windows_app_id()
        super().__init__()
        self.title("annotat.io")
        self.minsize(1200, 800)
        self.configure(background=Palette.CHROME)
        self.icons = IconFactory(self)
        self._apply_window_icon()

        self._nav_callback = None
        self._create_project_callback = None
        self._edit_project_callback = None
        self._export_project_callback = None
        self._import_dataset_callback = None
        self._open_project_callback = None
        self._back_to_projects_callback = None
        self._create_task_callback = None
        self._open_task_callback = None
        self._delete_project_callback = None
        self._delete_task_callback = None
        self._merge_projects_callback = None
        self._merge_tasks_callback = None
        self._move_task_callback = None
        self._split_task_callback = None
        # (project_id, task_id | None): rename / delete labels of the project or of one task.
        self._manage_labels_callback = None
        self._train_yolo_callback = None
        self._finetune_yolo_callback = None
        self._resume_yolo_training_callback = None
        self._add_annotation_callback = None
        self._update_annotation_callback = None
        self._update_annotations_callback = None
        self._toggle_annotation_callback = None
        self._delete_annotation_callback = None
        self._clear_image_annotations_callback = None
        self._delete_image_callback = None
        self._auto_label_callback = None
        self._auto_label_task_callback = None
        self._run_last_model_callback = None
        self._copy_previous_annotation_callback = None
        self._change_image_callback = None
        self._next_unlabeled_image_callback = None
        self._previous_unlabeled_image_callback = None
        self._open_checks_project_callback = None
        self._open_checks_task_callback = None
        self._find_duplicates_callback = None
        self._find_annotation_overlaps_callback = None
        self._run_model_loop_callback = None
        self._open_checked_image_callback = None
        self._delete_checked_image_callback = None
        self._delete_duplicate_group_callback = None
        self._delete_similarity_group_callback = None
        self._delete_all_duplicates_callback = None
        self._return_model_loop_results_callback = None
        self._run_keypoint_validation_callback = None
        self._move_image_callback = None
        self._change_move_image_target_callback = None
        self._change_language_callback = None
        self._show_model_result_dialog_callback = None
        self._delete_selected_images_callback = None
        self._delete_overlapping_annotations_callback = None
        self._run_label_position_callback = None
        self._move_image_target_text: str | None = None
        self._task_move_image_button = None
        # Auto-labeling model box of the task page (state from the controller, see refresh_auto_label_model_box).
        self._auto_label_model_state_provider = None
        self._select_auto_label_model_callback = None
        self._choose_auto_label_model_callback = None
        self._forget_auto_label_model_callback = None
        self._task_model_entries: list[dict[str, object]] = []
        self._task_model_combo: ttk.Combobox | None = None
        self._task_model_details_label: ttk.Label | None = None
        self._task_model_buttons: dict[str, ttk.Button] = {}
        self._keypoint_results_only_flagged = True
        # Filters, selection, page and scroll position of the similarity-group gallery; kept while
        # an image is open on the annotation page, so "back to results" restores the same view.
        self._duplicate_view_state: dict[str, object] = {}
        self._position_view_state: dict[str, object] = {}

        self.selected_project_id: int | None = None
        self.selected_task_id: int | None = None
        self.annotation_ids_by_row: dict[str, int] = {}
        self.current_task_annotation_labels: dict[str, int] = {}
        self._task_annotations_by_id: dict[int, AnnotationRecord] = {}
        self._image_cache = None
        self._projects_page_cache: list[ProjectSummary] = []
        self._project_page_project: ProjectDetails | None = None
        self._project_page_tasks: list[TaskSummary] = []
        self._task_label_templates_by_id: dict[int, LabelTemplate] = {}
        self._task_label_values: list[str] = []
        self._task_current_annotations: list[AnnotationRecord] = []
        self._task_current_image_path: str | None = None
        self._task_current_draft_points: list[dict[str, float]] = []
        self._task_image_render_box: tuple[float, float, float, float] | None = None
        self._task_image_photo = None
        self._task_source_image = None
        self._task_source_image_path: str | None = None
        self._task_image_zoom = 1.0
        self._task_pending_canvas_focus: tuple[float, float, float, float] | None = None
        self._task_pending_zoom_canvas_anchor: tuple[float, float, float, float] | None = None
        self._task_force_center_on_next_render = False
        self._task_canvas_resize_after_id: str | None = None
        self._task_zoom_var: tk.StringVar | None = None
        self._task_selected_label_value: str | None = None
        self._task_selected_annotation_id: int | None = None
        # Label to select (and start editing) when the next image page opens, e.g. after a click
        # on a point of the label position map.
        self._task_pending_focus_annotation_id: int | None = None
        self._task_editing_annotation_id: int | None = None
        self._task_selected_draft_point_index: int | None = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_status_var: tk.StringVar | None = None
        self._task_template_info_var: tk.StringVar | None = None
        self._task_template_preview_holder: ttk.Frame | None = None
        self._task_annotation_canvas: tk.Canvas | None = None
        self._task_annotations_tree: ttk.Treeview | None = None
        self._task_annotation_image_item: int | None = None
        self._task_submit_button = None
        self._task_tool_rail: ToolRail | None = None
        self._task_tools_expanded = False
        self._task_page_frame: ttk.Frame | None = None
        self._task_page_task_id: int | None = None
        self._task_page_project_id: int | None = None
        self._task_header_label: ttk.Label | None = None
        self._task_counter_label: ttk.Label | None = None
        self._task_image_name_label: ttk.Label | None = None
        self._task_pan_start: tuple[float, float] | None = None
        self._task_is_panning = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point: tuple[float, float] | None = None
        # Draft points when a body drag started; the drag offset is applied to them, not accumulated.
        self._task_drag_origin_points: list[dict[str, float]] = []
        self._task_canvas_cursor = "crosshair"
        # Single-shot shortcuts (W, S) ignore keyboard auto-repeat: key -> held / last press / last release time.
        self._task_held_shortcut_keys: set[str] = set()
        self._task_shortcut_press_times: dict[str, int] = {}
        self._task_shortcut_release_times: dict[str, int] = {}
        self._task_move_all_enabled = False
        self._task_move_all_start: tuple[float, float] | None = None
        self._task_move_all_original_definitions: dict[int, dict[str, object]] = {}
        self._task_move_all_button = None
        self._task_annotation_clipboard: tuple[int, str, dict[str, object] | None] | None = None
        self._task_tooltips: list[HoverToolTip] = []
        self._task_label_picker: tk.Toplevel | None = None
        self._task_syncing_tree_selection = False
        self._sidebar_expanded = True
        # True while the annotation page keeps the sidebar collapsed (the user's choice stays in
        # _sidebar_expanded and comes back on other pages).
        self._sidebar_auto_collapsed = False
        self._task_page_mode = False
        self._sidebar_toggle_button: tk.Label | None = None
        self._sidebar_nav_items: dict[str, dict[str, object]] = {}
        self._sidebar_section_label: tk.Label | None = None
        self._sidebar_footer: tk.Frame | None = None
        self._sidebar_footer_caption: tk.Label | None = None
        self._active_nav_page: str | None = None
        self._toast_window: tk.Frame | None = None
        self._toast_after_id: str | None = None
        self._title_bar: tk.Frame | None = None
        self._title_bar_label: tk.Label | None = None
        self._title_bar_logo: tk.Label | None = None
        self._minimize_button: tk.Label | None = None
        self._maximize_button: tk.Label | None = None
        self._close_button: tk.Label | None = None
        self._window_close_callback = None
        self._window_drag_offset: tuple[int, int] | None = None
        self._window_restore_geometry: str | None = None
        self._window_is_maximized = False
        self._startup_splash: tk.Toplevel | None = None
        self._dialogs_hidden_for_minimize: list[tk.Toplevel] = []

        self.withdraw()
        self._configure_style()
        self._show_startup_splash()
        self._build_shell()
        self._install_custom_window_chrome()
        self._enforce_launch_window_state()
        self.after(self.SPLASH_DURATION_MS, self._finish_startup)

    @staticmethod
    def _set_windows_app_id() -> None:
        """Own taskbar identity on Windows (set before the first window exists): without it the taskbar
        groups the app's windows under python.exe and shows the Python icon instead of the app's."""
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("annotatio.app")
        except (AttributeError, OSError):
            return

    def _apply_window_icon(self) -> None:
        """The app mark instead of the default Tk icon, for this window and every window opened later."""
        icons = self.icons.window_icons()
        if not icons:
            return
        try:
            self.iconphoto(True, *icons)
        except tk.TclError:
            return

    def _show_startup_splash(self) -> None:
        splash = tk.Toplevel(self)
        splash.overrideredirect(True)
        splash.attributes("-topmost", True)
        splash.configure(bg=Palette.CHROME)

        container = tk.Frame(splash, bg=Palette.CHROME, highlightthickness=1, highlightbackground=Palette.CHROME_DIVIDER)
        container.pack(fill="both", expand=True)

        logo = self.icons.logo(56)
        if logo is not None:
            tk.Label(container, image=logo, bg=Palette.CHROME, bd=0).pack(pady=(28, 12))
        tk.Label(
            container,
            text="annotat.io",
            bg=Palette.CHROME,
            fg="#f8fafc",
            font=Fonts.strong(18),
            padx=40,
            pady=0,
        ).pack(pady=(0 if logo is not None else 28, 4))
        tk.Label(
            container,
            text="Annotacja i weryfikacja zbiorów danych wizji komputerowej",
            bg=Palette.CHROME,
            fg=Palette.SIDEBAR_ICON,
            font=Fonts.body(9),
            padx=40,
            pady=0,
        ).pack(pady=(0, 18))

        track = tk.Frame(container, bg=Palette.CHROME_DIVIDER, height=3, width=220)
        track.pack(pady=(0, 26))
        track.pack_propagate(False)
        bar = tk.Frame(track, bg=Palette.ACCENT, height=3, width=60)
        bar.place(x=0, y=0, relheight=1.0, width=60)

        def animate(position: int = 0) -> None:
            if not bar.winfo_exists():
                return
            bar.place_configure(x=position)
            next_position = position + 6
            splash.after(16, animate, -60 if next_position > 220 else next_position)

        animate()

        splash.update_idletasks()
        width = max(380, splash.winfo_reqwidth())
        height = max(200, splash.winfo_reqheight())
        screen_width = splash.winfo_screenwidth()
        screen_height = splash.winfo_screenheight()
        pos_x = max(0, (screen_width - width) // 2)
        pos_y = max(0, (screen_height - height) // 2)
        splash.geometry(f"{width}x{height}+{pos_x}+{pos_y}")
        self._startup_splash = splash

    def _finish_startup(self) -> None:
        if self._startup_splash is not None and self._startup_splash.winfo_exists():
            self._startup_splash.destroy()
        self._startup_splash = None
        self.deiconify()
        self.lift()
        self.focus_force()
        self.attributes("-topmost", True)

    def _enforce_launch_window_state(self) -> None:
        self.attributes("-topmost", True)
        self._maximize_to_work_area()
        self._update_title_bar_buttons()

    def _get_work_area_geometry(self) -> tuple[int, int, int, int]:
        try:
            if self.tk.call("tk", "windowingsystem") == "win32":
                class MONITORINFO(ctypes.Structure):
                    _fields_ = [
                        ("cbSize", ctypes.wintypes.DWORD),
                        ("rcMonitor", ctypes.wintypes.RECT),
                        ("rcWork", ctypes.wintypes.RECT),
                        ("dwFlags", ctypes.wintypes.DWORD),
                    ]

                monitor_default_to_nearest = 2
                monitor = ctypes.windll.user32.MonitorFromWindow(int(self.winfo_id()), monitor_default_to_nearest)
                if monitor:
                    monitor_info = MONITORINFO()
                    monitor_info.cbSize = ctypes.sizeof(MONITORINFO)
                    if ctypes.windll.user32.GetMonitorInfoW(monitor, ctypes.byref(monitor_info)):
                        rect = monitor_info.rcWork
                        width = max(1, int(rect.right - rect.left))
                        height = max(1, int(rect.bottom - rect.top))
                        return int(rect.left), int(rect.top), width, height

                rect = ctypes.wintypes.RECT()
                spi_get_work_area = 48
                if ctypes.windll.user32.SystemParametersInfoW(spi_get_work_area, 0, ctypes.byref(rect), 0):
                    width = max(1, int(rect.right - rect.left))
                    height = max(1, int(rect.bottom - rect.top))
                    return int(rect.left), int(rect.top), width, height
        except Exception:
            pass

        return 0, 0, int(self.winfo_screenwidth()), int(self.winfo_screenheight())

    def _maximize_to_work_area(self) -> None:
        try:
            self.update_idletasks()
            x_pos, y_pos, width, height = self._get_work_area_geometry()
            width = max(width, self.winfo_reqwidth(), 1200)
            height = max(height, self.winfo_reqheight(), 800)
            self.geometry(f"{width}x{height}+{x_pos}+{y_pos}")
            self._window_is_maximized = True
        except tk.TclError:
            return

    def _is_window_maximized(self) -> bool:
        return self._window_is_maximized

    def _configure_style(self) -> None:
        apply_theme(self)

    def _icon(self, name: str | None, size: int = 16, color: str | None = None):
        if not name:
            return None
        return self.icons.get(name, size, color or Palette.TEXT_SECONDARY)

    def _make_chrome_button(self, parent: tk.Widget, icon_name: str, fallback_text: str, command, hover_bg: str) -> tk.Label:
        icon = self.icons.get(icon_name, 10, "#e2e8f0")
        button = tk.Label(
            parent,
            image=icon if icon is not None else "",
            text="" if icon is not None else fallback_text,
            bg=Palette.CHROME,
            fg="#e2e8f0",
            width=46 if icon is not None else 4,
            height=self.TITLEBAR_HEIGHT if icon is not None else 2,
            bd=0,
            cursor="hand2",
        )
        button.bind("<Enter>", lambda _event: button.configure(bg=hover_bg), add="+")
        button.bind("<Leave>", lambda _event: button.configure(bg=Palette.CHROME), add="+")
        button.bind("<ButtonRelease-1>", lambda _event: command(), add="+")
        return button

    def _build_shell(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._title_bar = tk.Frame(self, bg=Palette.CHROME, height=self.TITLEBAR_HEIGHT, highlightthickness=0, bd=0)
        self._title_bar.grid(row=0, column=0, sticky="ew")
        self._title_bar.grid_propagate(False)
        self._title_bar.columnconfigure(0, weight=1)
        self._title_bar.rowconfigure(0, weight=1)

        title_container = tk.Frame(self._title_bar, bg=Palette.CHROME, highlightthickness=0, bd=0)
        title_container.grid(row=0, column=0, sticky="nsew")
        title_container.columnconfigure(1, weight=1)
        title_container.rowconfigure(0, weight=1)

        logo = self.icons.logo(22)
        self._title_bar_logo = tk.Label(title_container, image=logo if logo is not None else "", bg=Palette.CHROME, bd=0)
        self._title_bar_logo.grid(row=0, column=0, padx=(16, 10))

        self._title_bar_label = tk.Label(
            title_container,
            text="annotat.io",
            bg=Palette.CHROME,
            fg="#f8fafc",
            padx=0,
            anchor="w",
            font=Fonts.strong(11),
        )
        self._title_bar_label.grid(row=0, column=1, sticky="ew")

        window_buttons = tk.Frame(title_container, bg=Palette.CHROME, highlightthickness=0, bd=0)
        window_buttons.grid(row=0, column=2, sticky="nse")

        self._minimize_button = self._make_chrome_button(window_buttons, "minimize", "_", self._minimize_window, Palette.CHROME_DIVIDER)
        self._minimize_button.grid(row=0, column=0, sticky="ns")
        self._maximize_button = self._make_chrome_button(window_buttons, "maximize", "[]", self._toggle_maximize_window, Palette.CHROME_DIVIDER)
        self._maximize_button.grid(row=0, column=1, sticky="ns")
        self._close_button = self._make_chrome_button(window_buttons, "close", "X", self._handle_window_close, "#dc2626")
        self._close_button.grid(row=0, column=2, sticky="ns")

        self._window_body = ttk.Frame(self)
        self._window_body.grid(row=1, column=0, sticky="nsew")
        self._window_body.columnconfigure(1, weight=1)
        self._window_body.rowconfigure(0, weight=1)

        self.sidebar = tk.Frame(self._window_body, bg=Palette.SIDEBAR, width=self.SIDEBAR_EXPANDED_WIDTH, bd=0, highlightthickness=0)
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.sidebar.grid_propagate(False)
        self.sidebar.columnconfigure(0, weight=1)

        sidebar_header = tk.Frame(self.sidebar, bg=Palette.SIDEBAR)
        sidebar_header.grid(row=0, column=0, sticky="ew", padx=(18, 10), pady=(14, 8))
        sidebar_header.columnconfigure(0, weight=1)
        self._sidebar_section_label = tk.Label(
            sidebar_header,
            text="NAWIGACJA",
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_MUTED,
            font=Fonts.bold(8),
            anchor="w",
        )
        self._sidebar_section_label.grid(row=0, column=0, sticky="w")

        toggle_icon = self.icons.get("menu", 16, Palette.SIDEBAR_ICON)
        self._sidebar_toggle_button = tk.Label(
            sidebar_header,
            image=toggle_icon if toggle_icon is not None else "",
            text="" if toggle_icon is not None else "<<",
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_TEXT,
            width=32 if toggle_icon is not None else 3,
            height=32 if toggle_icon is not None else 1,
            cursor="hand2",
            bd=0,
        )
        self._sidebar_toggle_button.grid(row=0, column=1, sticky="e")
        self._sidebar_toggle_button.bind("<Enter>", lambda _event: self._sidebar_toggle_button.configure(bg=Palette.SIDEBAR_HOVER))
        self._sidebar_toggle_button.bind("<Leave>", lambda _event: self._sidebar_toggle_button.configure(bg=Palette.SIDEBAR))
        self._sidebar_toggle_button.bind("<ButtonRelease-1>", lambda _event: self._toggle_sidebar())
        HoverToolTip(
            self._sidebar_toggle_button,
            lambda: "Zwiń menu" if self._sidebar_is_expanded() else "Rozwiń menu",
            side="right",
        )

        nav_items = [
            ("Start", "home", "home"),
            ("Projekty", "projects", "projects"),
            ("Ustawienia", "settings", "settings"),
            ("Weryfikacja annotacji", "labels-checks", "checks"),
            ("Dokumentacja", "docs", "docs"),
            ("Info", "info", "info"),
        ]
        for index, (label, page_name, icon_name) in enumerate(nav_items, start=1):
            self._create_sidebar_nav_item(index, label, page_name, icon_name)

        self.sidebar.rowconfigure(len(nav_items) + 1, weight=1)
        self._sidebar_footer = tk.Frame(self.sidebar, bg=Palette.SIDEBAR)
        self._sidebar_footer.grid(row=len(nav_items) + 2, column=0, sticky="ew", padx=18, pady=(0, 16))
        tk.Frame(self._sidebar_footer, bg=Palette.CHROME_DIVIDER, height=1).pack(fill="x", pady=(0, 10))
        tk.Label(
            self._sidebar_footer,
            text="annotat.io",
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_TEXT,
            font=Fonts.strong(9),
            anchor="w",
        ).pack(fill="x")
        self._sidebar_footer_caption = tk.Label(
            self._sidebar_footer,
            text="Lokalna baza SQLite",
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_MUTED,
            font=Fonts.body(8),
            anchor="w",
        )
        self._sidebar_footer_caption.pack(fill="x")

        self.content = ttk.Frame(self._window_body, padding=(26, 20, 26, 18))
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=1)
        self._apply_sidebar_state()

    def _create_sidebar_nav_item(self, row: int, label: str, page_name: str, icon_name: str) -> None:
        item = tk.Frame(self.sidebar, bg=Palette.SIDEBAR, cursor="hand2", height=42)
        item.grid(row=row, column=0, sticky="ew", padx=10, pady=2)
        item.grid_propagate(False)
        item.rowconfigure(0, weight=1)
        indicator = tk.Frame(item, bg=Palette.SIDEBAR, width=3)
        indicator.grid(row=0, column=0, sticky="ns", pady=8)
        normal_icon = self.icons.get(icon_name, 18, Palette.SIDEBAR_ICON)
        active_icon = self.icons.get(icon_name, 18, Palette.SIDEBAR_ICON_ACTIVE)
        icon_label = tk.Label(
            item,
            image=normal_icon if normal_icon is not None else "",
            text="" if normal_icon is not None else label[:2],
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_TEXT,
            bd=0,
            cursor="hand2",
        )
        icon_label.grid(row=0, column=1, padx=(10, 12))
        text_label = tk.Label(
            item,
            text=label,
            bg=Palette.SIDEBAR,
            fg=Palette.SIDEBAR_TEXT,
            font=Fonts.body(10),
            anchor="w",
            bd=0,
            cursor="hand2",
        )
        text_label.grid(row=0, column=2, sticky="ew")

        entry = {
            "frame": item,
            "indicator": indicator,
            "icon": icon_label,
            "text": text_label,
            "normal_icon": normal_icon,
            "active_icon": active_icon,
            "hover": False,
            "label": label,
        }
        self._sidebar_nav_items[page_name] = entry

        def on_enter(_event=None) -> None:
            entry["hover"] = True
            self._paint_sidebar_nav_item(page_name)

        def on_leave(_event=None) -> None:
            pointer_widget = self.winfo_containing(*self.winfo_pointerxy())
            if pointer_widget in (item, indicator, icon_label, text_label):
                return
            entry["hover"] = False
            self._paint_sidebar_nav_item(page_name)

        def on_click(_event=None) -> None:
            if self._nav_callback:
                self._nav_callback(page_name)

        for widget in (item, indicator, icon_label, text_label):
            widget.bind("<Enter>", on_enter, add="+")
            widget.bind("<Leave>", on_leave, add="+")
            widget.bind("<ButtonRelease-1>", on_click, add="+")
        HoverToolTip(icon_label, lambda: "" if self._sidebar_is_expanded() else label, side="right")

    def _paint_sidebar_nav_item(self, page_name: str) -> None:
        entry = self._sidebar_nav_items.get(page_name)
        if entry is None:
            return
        is_active = page_name == self._active_nav_page
        if is_active:
            background = Palette.SIDEBAR_ACTIVE
            foreground = Palette.SIDEBAR_TEXT_ACTIVE
            indicator = Palette.SIDEBAR_INDICATOR
        elif entry["hover"]:
            background = Palette.SIDEBAR_HOVER
            foreground = Palette.SIDEBAR_TEXT_ACTIVE
            indicator = Palette.SIDEBAR_HOVER
        else:
            background = Palette.SIDEBAR
            foreground = Palette.SIDEBAR_TEXT
            indicator = Palette.SIDEBAR
        entry["frame"].configure(bg=background)
        entry["indicator"].configure(bg=indicator)
        icon_image = entry["active_icon"] if (is_active or entry["hover"]) else entry["normal_icon"]
        entry["icon"].configure(bg=background, fg=foreground)
        if icon_image is not None:
            entry["icon"].configure(image=icon_image)
        entry["text"].configure(
            bg=background,
            fg=foreground,
            font=Fonts.strong(10) if is_active else Fonts.body(10),
        )

    def _set_active_nav(self, page_name: str | None) -> None:
        if self._active_nav_page == page_name:
            return
        self._active_nav_page = page_name
        for name in self._sidebar_nav_items:
            self._paint_sidebar_nav_item(name)

    # ------------------------------------------------------------------ building blocks

    def _widget_under_pointer(self) -> tk.Misc | None:
        try:
            return self.winfo_containing(*self.winfo_pointerxy())
        except (KeyError, tk.TclError):
            return None

    def _button(
        self,
        parent: tk.Widget,
        text: str,
        command,
        icon: str | None = None,
        style: str = "TButton",
        tooltip=None,
        icon_side: str = "left",
        fallback_text: str | None = None,
        **kwargs,
    ) -> ttk.Button:
        icon_color = {
            "Accent.TButton": "#ffffff",
            "AccentTool.TButton": "#ffffff",
            "Danger.TButton": Palette.DANGER_TEXT,
            "Soft.TButton": Palette.ACCENT_TEXT,
        }.get(style, Palette.TEXT_SECONDARY)
        image = self.icons.get(icon, 16, icon_color) if icon else None
        options = dict(text=text, command=command, style=style, **kwargs)
        if image is not None:
            options["image"] = image
            options["compound"] = icon_side if text else "image"
        elif not text:
            options["text"] = fallback_text or (tooltip if isinstance(tooltip, str) else "") or "..."
        button = ttk.Button(parent, **options)
        if tooltip:
            HoverToolTip(button, tooltip)
        return button

    def _resume_training_button(self, parent: tk.Widget) -> ttk.Button:
        return self._button(
            parent,
            "Wznów trening",
            lambda: self._resume_yolo_training_callback and self._resume_yolo_training_callback(),
            icon="play",
            tooltip="Kontynuuj wstrzymany trening YOLO (kolejny etap epok)",
        )

    def _build_page_header(
        self,
        parent: tk.Widget,
        title: str,
        subtitle: str | None = None,
        icon: str | None = None,
        row: int = 0,
        columnspan: int = 1,
        back_command=None,
        back_text: str = "Powrót",
    ) -> tuple[ttk.Frame, ttk.Frame]:
        header = ttk.Frame(parent)
        header.grid(row=row, column=0, columnspan=columnspan, sticky="ew", pady=(0, 18))
        header.columnconfigure(2, weight=1)
        if back_command is not None:
            self._button(header, back_text, back_command, icon="back").grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 16))
        tile = self.icons.tile(icon, 48) if icon else None
        if tile is not None:
            tk.Label(header, image=tile, bg=Palette.APP_BG, bd=0).grid(row=0, column=1, rowspan=2, sticky="w", padx=(0, 14))
        ttk.Label(header, text=title, style="Header.TLabel").grid(row=0, column=2, sticky="sw")
        if subtitle:
            ttk.Label(header, text=subtitle, style="PageSubtitle.TLabel").grid(row=1, column=2, sticky="nw")
        actions = ttk.Frame(header)
        actions.grid(row=0, column=3, rowspan=2, sticky="e")
        return header, actions

    def _create_scroll_area(self, parent: tk.Widget, row: int, column: int = 0) -> tuple[tk.Canvas, ttk.Frame]:
        canvas = tk.Canvas(parent, highlightthickness=0, bd=0, background=Palette.APP_BG)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas)
        inner_window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(inner_window, width=event.width))

        def on_scroll(first: str, last: str) -> None:
            scrollbar.set(first, last)
            if float(first) <= 0.0 and float(last) >= 1.0:
                scrollbar.grid_remove()
            else:
                scrollbar.grid()

        canvas.configure(yscrollcommand=on_scroll)
        canvas.grid(row=row, column=column, sticky="nsew")
        scrollbar.grid(row=row, column=column + 1, sticky="ns", padx=(6, 0))
        inner.columnconfigure(0, weight=1)
        return canvas, inner

    def _bind_card_hover(self, card: ttk.Frame, hover_style: str = "HoverCard.TFrame") -> None:
        normal_style = str(card.cget("style"))

        def contains_pointer() -> bool:
            widget = self._widget_under_pointer()
            while widget is not None:
                if widget is card:
                    return True
                widget = getattr(widget, "master", None)
            return False

        def on_enter(_event=None) -> None:
            if card.winfo_exists():
                card.configure(style=hover_style)

        def on_leave(_event=None) -> None:
            if card.winfo_exists() and not contains_pointer():
                card.configure(style=normal_style)

        def bind_tree(widget: tk.Misc) -> None:
            widget.bind("<Enter>", on_enter, add="+")
            widget.bind("<Leave>", on_leave, add="+")
            for child in widget.winfo_children():
                bind_tree(child)

        bind_tree(card)

    def _make_wrapping(self, label: ttk.Label, margin: int = 8) -> None:
        label.bind("<Configure>", lambda event: label.configure(wraplength=max(200, event.width - margin)), add="+")

    def _render_text_sections(self, parent: tk.Widget, text: str, start_row: int = 0) -> int:
        """Render "heading\nbody" paragraphs (separated by blank lines) as cards. Returns the next free row."""
        row = start_row
        for block in [item.strip("\n") for item in text.split("\n\n") if item.strip()]:
            lines = block.split("\n")
            heading = None
            first = lines[0].strip()
            if len(lines) > 1 and len(first) <= 80 and not first.startswith(("-", "\u2022")) and not first[:2].rstrip(".").isdigit():
                heading = first.rstrip(":")
                lines = lines[1:]
            body = "\n".join(
                "\u2022  " + line.strip()[2:] if line.strip().startswith("- ") else line
                for line in lines
            )
            card = ttk.Frame(parent, style="Card.TFrame", padding=(20, 16))
            card.grid(row=row, column=0, sticky="ew", pady=(0, 12))
            card.columnconfigure(0, weight=1)
            if heading:
                ttk.Label(card, text=heading, style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
            body_label = ttk.Label(card, text=body, style="CardBody.TLabel", justify="left", wraplength=900)
            body_label.grid(row=1, column=0, sticky="ew")
            self._make_wrapping(body_label)
            row += 1
        return row

    def show_toast(self, message: str, kind: str = "success", duration_ms: int = 4000) -> None:
        self._hide_toast()
        accent, icon_name = {
            "success": ("#34d399", "check"),
            "error": ("#f87171", "close"),
        }.get(kind, ("#a5b4fc", "info"))
        toast = tk.Frame(self._window_body, bg=Palette.TOOLTIP_BG, bd=0, highlightthickness=0, cursor="hand2")
        tk.Frame(toast, bg=accent, width=4).pack(side="left", fill="y")
        icon = self.icons.get(icon_name, 16, accent)
        if icon is not None:
            tk.Label(toast, image=icon, bg=Palette.TOOLTIP_BG, bd=0).pack(side="left", padx=(14, 0), pady=14)
        tk.Label(
            toast,
            text=message,
            bg=Palette.TOOLTIP_BG,
            fg=Palette.TOOLTIP_TEXT,
            font=Fonts.body(10),
            wraplength=460,
            justify="left",
        ).pack(side="left", padx=(10, 18), pady=14)
        # Top centre: over the page title, away from the toolbar and the image navigation buttons.
        toast.place(relx=0.5, y=14, anchor="n")
        toast.lift()
        for widget in [toast, *toast.winfo_children()]:
            widget.bind("<Button-1>", lambda _event: self._hide_toast(), add="+")
        self._toast_window = toast
        self._toast_after_id = self.after(duration_ms, self._hide_toast)

    def _hide_toast(self) -> None:
        if self._toast_after_id is not None:
            try:
                self.after_cancel(self._toast_after_id)
            except tk.TclError:
                pass
            self._toast_after_id = None
        if self._toast_window is not None:
            try:
                if self._toast_window.winfo_exists():
                    self._toast_window.destroy()
            except tk.TclError:
                pass
            self._toast_window = None

    def _install_custom_window_chrome(self) -> None:
        self.overrideredirect(True)
        self.bind("<Map>", self._on_window_map)
        self.bind("<Escape>", self._on_escape_restore)
        if self._title_bar is not None:
            self._bind_title_bar_drag(self._title_bar)
        if self._title_bar_label is not None:
            self._bind_title_bar_drag(self._title_bar_label)

    def _bind_title_bar_drag(self, widget: tk.Widget) -> None:
        widget.bind("<ButtonPress-1>", self._on_title_bar_press)
        widget.bind("<B1-Motion>", self._on_title_bar_drag)
        widget.bind("<Double-Button-1>", lambda _event: self._toggle_maximize_window())

    def _on_title_bar_press(self, event: tk.Event) -> None:
        if self._is_window_maximized():
            self._window_drag_offset = None
            return
        self._window_drag_offset = (int(event.x_root - self.winfo_x()), int(event.y_root - self.winfo_y()))

    def _on_title_bar_drag(self, event: tk.Event) -> None:
        if self._is_window_maximized() or self._window_drag_offset is None:
            return
        offset_x, offset_y = self._window_drag_offset
        new_x = int(event.x_root - offset_x)
        new_y = int(event.y_root - offset_y)
        self.geometry(f"+{new_x}+{new_y}")

    def _minimize_window(self) -> None:
        self._dialogs_hidden_for_minimize = []
        for widget in self.winfo_children():
            if not isinstance(widget, tk.Toplevel):
                continue
            # The training preview is minimized, not hidden, so it keeps its taskbar entry
            # (it comes back on its own when this window is restored).
            minimize_with_parent = getattr(widget, "minimize_with_parent", None)
            if callable(minimize_with_parent):
                minimize_with_parent()
                continue
            try:
                if widget.winfo_exists() and widget.state() != "withdrawn":
                    self._dialogs_hidden_for_minimize.append(widget)
                    widget.withdraw()
            except tk.TclError:
                continue
        self.overrideredirect(False)
        self.iconify()

    def _toggle_maximize_window(self) -> None:
        if self._is_window_maximized():
            self._window_is_maximized = False
            if self._window_restore_geometry is not None:
                self.geometry(self._window_restore_geometry)
        else:
            self._window_restore_geometry = self.geometry()
            self._maximize_to_work_area()
        self._update_title_bar_buttons()

    def _on_escape_restore(self, _event: tk.Event | None = None) -> str | None:
        if self._is_window_maximized():
            self._toggle_maximize_window()
            return "break"
        return None

    def _on_window_map(self, _event: tk.Event) -> None:
        if self.state() != "iconic":
            self.after_idle(self._restore_custom_window_chrome)
            hidden_dialogs = self._dialogs_hidden_for_minimize
            self._dialogs_hidden_for_minimize = []
            for dialog in hidden_dialogs:
                try:
                    if dialog.winfo_exists():
                        dialog.deiconify()
                        dialog.lift()
                except tk.TclError:
                    continue
        self._update_title_bar_buttons()

    def _restore_custom_window_chrome(self) -> None:
        try:
            self.overrideredirect(True)
        except tk.TclError:
            return

    def _update_title_bar_buttons(self) -> None:
        if self._maximize_button is None:
            return
        icon = self.icons.get("restore" if self._is_window_maximized() else "maximize", 10, "#e2e8f0")
        if icon is not None:
            self._maximize_button.configure(image=icon)
        else:
            self._maximize_button.configure(text="[]" if not self._is_window_maximized() else "<>")

    def _handle_window_close(self) -> None:
        if self._window_close_callback is not None:
            self._window_close_callback()
            return
        self.destroy()

    def _sidebar_is_expanded(self) -> bool:
        return self._sidebar_expanded and not self._sidebar_auto_collapsed

    def _toggle_sidebar(self) -> None:
        self._sidebar_expanded = not self._sidebar_is_expanded()
        self._sidebar_auto_collapsed = False
        self._apply_sidebar_state()

    def _set_task_page_mode(self, enabled: bool) -> None:
        """Annotation page: compact padding and the sidebar collapsed to icons (restored afterwards)."""
        enabled = bool(enabled)
        if enabled == self._task_page_mode:
            return
        self._task_page_mode = enabled
        self.content.configure(padding=(12, 10, 12, 10) if enabled else (26, 20, 26, 18))
        was_expanded = self._sidebar_is_expanded()
        self._sidebar_auto_collapsed = enabled and self._sidebar_expanded
        if was_expanded != self._sidebar_is_expanded():
            self._apply_sidebar_state()

    def _apply_sidebar_state(self) -> None:
        expanded = self._sidebar_is_expanded()
        sidebar_width = self.SIDEBAR_EXPANDED_WIDTH if expanded else self.SIDEBAR_COLLAPSED_WIDTH
        self.sidebar.configure(width=sidebar_width)

        if self._sidebar_section_label is not None:
            if expanded:
                self._sidebar_section_label.grid()
            else:
                self._sidebar_section_label.grid_remove()
        if self._sidebar_toggle_button is not None:
            header = self._sidebar_toggle_button.master
            header.grid_configure(padx=(18, 10) if expanded else (0, 0))
            header.columnconfigure(0, weight=1 if expanded else 0)
            header.columnconfigure(1, weight=0 if expanded else 1)
            self._sidebar_toggle_button.grid_configure(sticky="e" if expanded else "")
            if self._sidebar_toggle_button.cget("image") == "":
                self._sidebar_toggle_button.configure(text="<<" if expanded else ">>")
        if self._sidebar_footer is not None:
            if expanded:
                self._sidebar_footer.grid()
            else:
                self._sidebar_footer.grid_remove()

        for page_name, entry in self._sidebar_nav_items.items():
            frame = entry["frame"]
            if expanded:
                entry["text"].grid()
                entry["icon"].grid_configure(padx=(10, 12))
                frame.columnconfigure(1, weight=0)
                frame.columnconfigure(2, weight=1)
            else:
                entry["text"].grid_remove()
                entry["icon"].grid_configure(padx=(0, 3))
                frame.columnconfigure(1, weight=1)
                frame.columnconfigure(2, weight=0)
            self._paint_sidebar_nav_item(page_name)

        self.sidebar.update_idletasks()

    def apply_session_state(self, session: SessionState) -> None:
        self.geometry(f"{session.window_width}x{session.window_height}")
        self._enforce_launch_window_state()

    def set_navigation_callback(self, callback) -> None:
        self._nav_callback = callback

    def set_create_project_callback(self, callback) -> None:
        self._create_project_callback = callback

    def set_edit_project_callback(self, callback) -> None:
        self._edit_project_callback = callback

    def set_export_project_callback(self, callback) -> None:
        self._export_project_callback = callback

    def set_import_dataset_callback(self, callback) -> None:
        self._import_dataset_callback = callback

    def set_open_project_callback(self, callback) -> None:
        self._open_project_callback = callback

    def set_back_to_projects_callback(self, callback) -> None:
        self._back_to_projects_callback = callback

    def set_create_task_callback(self, callback) -> None:
        self._create_task_callback = callback

    def set_open_task_callback(self, callback) -> None:
        self._open_task_callback = callback

    def set_delete_project_callback(self, callback) -> None:
        self._delete_project_callback = callback

    def set_delete_task_callback(self, callback) -> None:
        self._delete_task_callback = callback

    def set_merge_projects_callback(self, callback) -> None:
        self._merge_projects_callback = callback

    def set_merge_tasks_callback(self, callback) -> None:
        self._merge_tasks_callback = callback

    def set_move_task_callback(self, callback) -> None:
        self._move_task_callback = callback

    def set_split_task_callback(self, callback) -> None:
        self._split_task_callback = callback

    def set_manage_labels_callback(self, callback) -> None:
        self._manage_labels_callback = callback

    def _request_manage_labels(self, project_id: int, task_id: int | None = None) -> None:
        if self._manage_labels_callback is not None:
            self._manage_labels_callback(project_id, task_id)

    def invalidate_task_page(self) -> None:
        """The next show_task_page builds the page anew (e.g. after the project's labels changed,
        which refresh_task_page does not cover: the label combobox and the label cache)."""
        self._task_page_task_id = None

    def set_train_yolo_callback(self, callback) -> None:
        self._train_yolo_callback = callback

    def set_finetune_yolo_callback(self, callback) -> None:
        self._finetune_yolo_callback = callback

    def set_resume_yolo_training_callback(self, callback) -> None:
        self._resume_yolo_training_callback = callback

    def set_add_annotation_callback(self, callback) -> None:
        self._add_annotation_callback = callback

    def set_update_annotation_callback(self, callback) -> None:
        self._update_annotation_callback = callback

    def set_update_annotations_callback(self, callback) -> None:
        self._update_annotations_callback = callback

    def set_toggle_annotation_callback(self, callback) -> None:
        self._toggle_annotation_callback = callback

    def set_delete_annotation_callback(self, callback) -> None:
        self._delete_annotation_callback = callback

    def set_clear_image_annotations_callback(self, callback) -> None:
        self._clear_image_annotations_callback = callback

    def set_delete_image_callback(self, callback) -> None:
        self._delete_image_callback = callback

    def set_auto_label_callback(self, callback) -> None:
        self._auto_label_callback = callback

    def set_auto_label_task_callback(self, callback) -> None:
        self._auto_label_task_callback = callback

    def set_run_last_model_callback(self, callback) -> None:
        self._run_last_model_callback = callback

    def set_auto_label_model_callbacks(self, state_provider, select_callback, choose_callback, forget_callback) -> None:
        """Model box of the task page: ``state_provider()`` returns ``{"entries", "active_index",
        "unavailable_text"}``; select/forget get the index of an entry, choose opens the model dialog."""
        self._auto_label_model_state_provider = state_provider
        self._select_auto_label_model_callback = select_callback
        self._choose_auto_label_model_callback = choose_callback
        self._forget_auto_label_model_callback = forget_callback

    def set_copy_previous_annotation_callback(self, callback) -> None:
        self._copy_previous_annotation_callback = callback

    def set_change_image_callback(self, callback) -> None:
        self._change_image_callback = callback

    def set_next_unlabeled_image_callback(self, callback) -> None:
        self._next_unlabeled_image_callback = callback

    def set_previous_unlabeled_image_callback(self, callback) -> None:
        self._previous_unlabeled_image_callback = callback

    def set_labels_checks_callbacks(
        self,
        open_project,
        open_task,
        find_duplicates,
        find_annotation_overlaps,
        run_model_loop,
        open_image,
        delete_image,
        delete_duplicate_group,
        delete_similarity_group,
        delete_all_duplicates,
        return_model_loop_results,
    ) -> None:
        self._open_checks_project_callback = open_project
        self._open_checks_task_callback = open_task
        self._find_duplicates_callback = find_duplicates
        self._find_annotation_overlaps_callback = find_annotation_overlaps
        self._run_model_loop_callback = run_model_loop
        self._open_checked_image_callback = open_image
        self._delete_checked_image_callback = delete_image
        self._delete_duplicate_group_callback = delete_duplicate_group
        self._delete_similarity_group_callback = delete_similarity_group
        self._delete_all_duplicates_callback = delete_all_duplicates
        self._return_model_loop_results_callback = return_model_loop_results

    def set_keypoint_validation_callback(self, callback) -> None:
        self._run_keypoint_validation_callback = callback

    def set_delete_selected_images_callback(self, callback) -> None:
        """``callback(task_id, image_ids, page)`` deletes the images selected in the similarity groups."""
        self._delete_selected_images_callback = callback

    def set_delete_overlapping_annotations_callback(self, callback) -> None:
        """``callback(task_id, image_ids)`` deletes overlapping labels (one of each group stays); ``image_ids=None`` means all images."""
        self._delete_overlapping_annotations_callback = callback

    def set_label_position_callback(self, callback) -> None:
        self._run_label_position_callback = callback

    def show_loading_overlay(self, title: str, total_steps: int = 1, status: str = "") -> LoadingOverlay:
        """Loading screen over the window body; ``close()`` it when the operation ends."""
        self._hide_toast()
        overlay = LoadingOverlay(self._window_body, title, total_steps, status)
        return overlay

    def reset_duplicate_view_state(self, task_id: int) -> None:
        """New similarity groups: forget filters, selection and page of the previous ones."""
        self._duplicate_view_state = {"task_id": int(task_id)}

    def forget_duplicate_selection(self, task_id: int, image_ids: list[int]) -> None:
        state = self._duplicate_view_state
        if int(state.get("task_id", -1)) != int(task_id):
            return
        selected = state.get("selected")
        if isinstance(selected, set):
            selected.difference_update(int(image_id) for image_id in image_ids)

    def reset_label_position_view_state(self) -> None:
        self._position_view_state = {}

    def set_move_image_callbacks(self, move_image, change_target) -> None:
        self._move_image_callback = move_image
        self._change_move_image_target_callback = change_target

    def set_change_language_callback(self, callback) -> None:
        self._change_language_callback = callback

    def set_show_model_result_dialog_callback(self, callback) -> None:
        self._show_model_result_dialog_callback = callback

    def refresh_language(self) -> None:
        """Re-apply texts of the window shell after a language change (pages are rebuilt by the controller)."""
        if self._sidebar_section_label is not None:
            self._sidebar_section_label.configure(text="NAWIGACJA")
        if self._sidebar_footer_caption is not None:
            self._sidebar_footer_caption.configure(text="Lokalna baza SQLite")
        for entry in self._sidebar_nav_items.values():
            entry["text"].configure(text=entry["label"])

    def set_move_image_target_text(self, text: str | None) -> None:
        """Destination shown on the task page's "move image" button (``None``: not chosen yet)."""
        self._move_image_target_text = text
        self._refresh_move_image_button()

    def _move_image_button_text(self) -> str:
        target = self._move_image_target_text
        if not target:
            return "Przenieś do projektu... (W)"
        if len(target) > 34:
            target = target[:33] + "\u2026"
        return f"Przenieś do: {target} (W)"

    def _refresh_move_image_button(self) -> None:
        button = self._task_move_image_button
        if button is not None and button.winfo_exists():
            button.configure(text=self._move_image_button_text())

    def _describe_move_image_target(self) -> str:
        if self._move_image_target_text:
            return f"Przenieś bieżące zdjęcie (z etykietami) do: {self._move_image_target_text} (W)"
        return "Przenieś bieżące zdjęcie (z etykietami) do innego projektu (W).\nPrzy pierwszym użyciu wybierzesz projekt i task docelowy."

    def set_close_callback(self, callback) -> None:
        self._window_close_callback = callback
        self.protocol("WM_DELETE_WINDOW", callback)

    def get_selected_project_id(self) -> int | None:
        return self.selected_project_id

    def get_selected_task_id(self) -> int | None:
        return self.selected_task_id

    def show_start_page(self, description: str) -> None:
        self._set_active_nav("home")
        frame = self._reset_content()
        frame.rowconfigure(1, weight=1)
        self._build_page_header(
            frame,
            "Witaj w annotat.io",
            "Annotacja, weryfikacja i trenowanie modeli na zbiorach danych wizji komputerowej",
            icon="home",
        )
        canvas, body = self._create_scroll_area(frame, row=1)

        tiles = ttk.Frame(body)
        tiles.grid(row=0, column=0, sticky="ew", pady=(0, 18))
        shortcuts = [
            ("projects", "Projekty", "Twórz projekty, dodawaj taski i annotuj zdjęcia.", "projects"),
            ("checks", "Weryfikacja annotacji", "Duplikaty, konflikty etykiet, model in the loop.", "labels-checks"),
            ("docs", "Dokumentacja", "Funkcje aplikacji i obsługiwane formaty.", "docs"),
            ("info", "Skróty i dane", "Skróty klawiszowe i lokalizacje plików.", "info"),
        ]
        for column, (icon_name, title, text, page_name) in enumerate(shortcuts):
            tiles.columnconfigure(column, weight=1, uniform="start_tiles")
            card = ttk.Frame(tiles, style="Card.TFrame", padding=(18, 18), cursor="hand2")
            card.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 12, 0))
            card.columnconfigure(0, weight=1)
            tile = self.icons.tile(icon_name, 44, outer=Palette.SURFACE)
            if tile is not None:
                tk.Label(card, image=tile, bg=Palette.SURFACE, bd=0).grid(row=0, column=0, sticky="w", pady=(0, 14))
            ttk.Label(card, text=title, style="CardTitle.TLabel").grid(row=1, column=0, sticky="w")
            description_label = ttk.Label(card, text=text, style="CardMuted.TLabel", wraplength=220, justify="left")
            description_label.grid(row=2, column=0, sticky="ew", pady=(4, 0))
            self._make_wrapping(description_label)
            self._bind_card_interactions(
                [card],
                lambda _event, value=page_name: self._nav_callback and self._nav_callback(value),
                lambda _event: None,
            )
            self._bind_card_hover(card)

        ttk.Label(body, text="O APLIKACJI", style="Section.TLabel").grid(row=1, column=0, sticky="w", pady=(0, 8))
        sections = ttk.Frame(body)
        sections.grid(row=2, column=0, sticky="ew")
        sections.columnconfigure(0, weight=1)
        self._render_text_sections(sections, description)
        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_projects_page(self, projects: list[ProjectSummary]) -> None:
        self._set_active_nav("projects")
        self._projects_page_cache = list(projects)
        available_ids = {project.id for project in projects}
        if self.selected_project_id not in available_ids:
            self.selected_project_id = None

        frame = self._reset_content()
        frame.rowconfigure(2, weight=1)
        total_images = sum(project.image_count for project in projects)
        total_annotations = sum(project.annotation_count for project in projects)
        _header, header_actions = self._build_page_header(
            frame,
            "Projekty",
            f"Projekty: {len(projects)}  \u00b7  obrazy: {total_images}  \u00b7  adnotacje: {total_annotations}",
            icon="projects",
            columnspan=2,
        )
        self._resume_training_button(header_actions).pack(side="left")
        self._button(header_actions, "Importuj dataset", self._import_dataset_callback, icon="import").pack(side="left", padx=(8, 0))
        self._button(
            header_actions,
            "Nowy projekt",
            self._create_project_callback,
            icon="add",
            style="Accent.TButton",
        ).pack(side="left", padx=(8, 0))

        toolbar = ttk.Frame(frame)
        toolbar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        self._button(toolbar, "Eksportuj dataset", self._export_project_callback, icon="export").pack(side="left")
        self._button(toolbar, "Scal projekty", self._merge_projects_callback, icon="merge").pack(side="left", padx=(8, 0))
        self._button(toolbar, "Trenuj YOLO", self._train_yolo_callback, icon="train").pack(side="left", padx=(8, 0))
        self._button(toolbar, "Dotrenuj YOLO", self._finetune_yolo_callback, icon="tune").pack(side="left", padx=(8, 0))
        self._button(
            toolbar,
            "Usun projekt",
            self._delete_project_callback,
            icon="delete",
            style="Danger.TButton",
            tooltip="Usuń zaznaczony projekt",
        ).pack(side="right")
        ttk.Label(
            toolbar,
            text="Kliknij kartę, aby ją zaznaczyć; dwuklik otwiera projekt.",
            style="Muted.TLabel",
        ).pack(side="right", padx=(0, 14))

        canvas, scrollable = self._create_scroll_area(frame, row=2)

        if not projects:
            empty = ttk.Frame(scrollable, style="Card.TFrame", padding=(24, 28))
            empty.grid(row=0, column=0, sticky="ew", padx=2, pady=4)
            ttk.Label(empty, text="Brak projektów", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(
                empty,
                text="Użyj przycisku 'Nowy projekt' albo 'Importuj dataset', aby zacząć.",
                style="CardMuted.TLabel",
            ).grid(row=1, column=0, sticky="w", pady=(4, 0))
            self._bind_mousewheel_scrolling(canvas, canvas)
            return

        for index, project in enumerate(projects):
            selected = project.id == self.selected_project_id
            frame_style, title_style, body_style, muted_style = self._get_card_styles(selected)
            preview_style = self._get_preview_style(selected)
            inner_style = "SelectedCardInner.TFrame" if selected else "CardInner.TFrame"
            chip_style = "SelectedCardChip.TLabel" if selected else "CardChip.TLabel"

            card = ttk.Frame(scrollable, style=frame_style, padding=14)
            card.grid(row=index, column=0, sticky="ew", padx=2, pady=(0, 10))
            card.columnconfigure(1, weight=1)

            preview = ttk.Frame(card, style=preview_style, width=168, height=104)
            preview.grid(row=0, column=0, rowspan=4, sticky="nsw", padx=(0, 18))
            preview.grid_propagate(False)
            self._render_preview(preview, project.preview_image_path, (168, 104), "Brak podglądu")

            ttk.Label(card, text=project.name, style=title_style).grid(row=0, column=1, sticky="w")
            chips = ttk.Frame(card, style=inner_style)
            chips.grid(row=1, column=1, sticky="w", pady=(6, 6))
            for chip_index, chip_text in enumerate(
                (
                    project.project_type,
                    f"Taski: {project.task_count}",
                    f"Obrazy: {project.image_count}",
                    f"Adnotacje: {project.annotation_count}",
                )
            ):
                ttk.Label(chips, text=chip_text, style=chip_style).grid(row=0, column=chip_index, padx=(0, 6))
            ttk.Label(card, text=f"Ostatnia zmiana: {project.updated_at.replace('T', ' ')}", style=muted_style).grid(
                row=2, column=1, sticky="w"
            )
            if project.storage_path:
                ttk.Label(card, text=project.storage_path, style=muted_style).grid(row=3, column=1, sticky="w", pady=(2, 0))
            card_actions = ttk.Frame(card, style=inner_style)
            card_actions.grid(row=0, column=2, rowspan=4, sticky="e")
            self._button(
                card_actions,
                "Otworz projekt",
                lambda value=project.id: self._open_project(value),
                icon="folder_open",
                style="Accent.TButton" if selected else "TButton",
            ).pack(side="top", fill="x")
            self._button(
                card_actions,
                "Edytuj",
                lambda value=project.id: self._edit_project_callback(value),
                icon="edit",
            ).pack(side="top", fill="x", pady=(8, 0))

            self._bind_card_interactions(
                [card],
                lambda _event, value=project.id: self._select_project_card(value),
                lambda _event, value=project.id: self._open_project(value),
            )
            if not selected:
                self._bind_card_hover(card)

        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_project_page(self, project: ProjectDetails, tasks: list[TaskSummary]) -> None:
        self._set_active_nav("projects")
        self.selected_project_id = project.id
        self._project_page_project = project
        self._project_page_tasks = list(tasks)
        available_ids = {task.id for task in tasks}
        if self.selected_task_id not in available_ids:
            self.selected_task_id = None

        frame = self._reset_content()
        frame.rowconfigure(2, weight=1)

        subtitle = f"Typ projektu: {project.project_type}  \u00b7  taski: {len(tasks)}"
        if project.storage_path:
            subtitle += f"  \u00b7  {project.storage_path}"
        _header, header_actions = self._build_page_header(
            frame,
            project.name,
            subtitle,
            icon="folder_open",
            columnspan=2,
            back_command=self._back_to_projects_callback,
            back_text="Projekty",
        )
        self._resume_training_button(header_actions).pack(side="left")
        self._button(header_actions, "Edytuj projekt", lambda: self._edit_project_callback(project.id), icon="edit").pack(side="left", padx=(8, 0))
        self._button(header_actions, "Importuj dataset", self._import_dataset_callback, icon="import").pack(side="left", padx=(8, 0))
        self._button(
            header_actions,
            "Nowy task",
            self._create_task_callback,
            icon="add",
            style="Accent.TButton",
        ).pack(side="left", padx=(8, 0))

        toolbar = ttk.Frame(frame)
        toolbar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 14))
        self._button(toolbar, "Eksportuj dataset", self._export_project_callback, icon="export").pack(side="left")
        self._button(toolbar, "Scal taski", self._merge_tasks_callback, icon="merge").pack(side="left", padx=(8, 0))
        self._button(toolbar, "Przenieś task", self._move_task_callback, icon="move_to_folder").pack(side="left", padx=(8, 0))
        self._button(toolbar, "Podziel task", self._split_task_callback, icon="split").pack(side="left", padx=(8, 0))
        self._button(
            toolbar,
            "Etykiety w zbiorze",
            lambda: self._request_manage_labels(project.id),
            icon="tag",
            tooltip="Zmień nazwę lub usuń etykietę w całym projekcie albo w jednym tasku",
        ).pack(side="left", padx=(8, 0))
        self._button(toolbar, "Trenuj YOLO", self._train_yolo_callback, icon="train").pack(side="left", padx=(8, 0))
        self._button(toolbar, "Dotrenuj YOLO", self._finetune_yolo_callback, icon="tune").pack(side="left", padx=(8, 0))
        self._button(
            toolbar,
            "Usun task",
            self._delete_task_callback,
            icon="delete",
            style="Danger.TButton",
            tooltip="Usuń zaznaczony task",
        ).pack(side="right")

        canvas, scrollable = self._create_scroll_area(frame, row=2)

        for index, task in enumerate(tasks):
            selected = task.id == self.selected_task_id
            frame_style, title_style, body_style, muted_style = self._get_card_styles(selected)
            preview_style = self._get_preview_style(selected)
            inner_style = "SelectedCardInner.TFrame" if selected else "CardInner.TFrame"
            chip_style = "SelectedCardChip.TLabel" if selected else "CardChip.TLabel"

            card = ttk.Frame(scrollable, style=frame_style, padding=14)
            card.grid(row=index, column=0, sticky="ew", padx=2, pady=(0, 10))
            card.columnconfigure(1, weight=1)

            preview = ttk.Frame(card, style=preview_style, width=168, height=104)
            preview.grid(row=0, column=0, rowspan=4, sticky="nsw", padx=(0, 18))
            preview.grid_propagate(False)
            self._render_preview(preview, task.preview_image_path, (168, 104), "Brak podglądu")

            ttk.Label(card, text=task.name, style=title_style).grid(row=0, column=1, sticky="w")
            chips = ttk.Frame(card, style=inner_style)
            chips.grid(row=1, column=1, sticky="w", pady=(6, 6))
            for chip_index, chip_text in enumerate((f"Obrazy: {task.image_count}", f"Adnotacje: {task.annotation_count}")):
                ttk.Label(chips, text=chip_text, style=chip_style).grid(row=0, column=chip_index, padx=(0, 6))
            dataset_text = task.dataset_path or "Brak folderu datasetu"
            if len(dataset_text) > 110:
                dataset_text = dataset_text[:108] + "…"
            ttk.Label(card, text=f"Dataset: {dataset_text}", style=body_style).grid(row=2, column=1, sticky="w")
            ttk.Label(card, text=f"Ostatnia zmiana: {task.updated_at.replace('T', ' ')}", style=muted_style).grid(
                row=3, column=1, sticky="w", pady=(2, 0)
            )
            self._button(
                card,
                "Otworz task",
                lambda value=task.id: self._open_task(value),
                icon="open",
                style="Accent.TButton" if selected else "TButton",
            ).grid(row=0, column=2, rowspan=4, sticky="e")

            self._bind_card_interactions(
                [card],
                lambda _event, value=task.id: self._select_task_card(value),
                lambda _event, value=task.id: self._open_task(value),
            )
            if not selected:
                self._bind_card_hover(card)

        if not tasks:
            empty = ttk.Frame(scrollable, style="Card.TFrame", padding=(24, 28))
            empty.grid(row=0, column=0, sticky="ew", padx=2, pady=4)
            ttk.Label(empty, text="Brak tasków", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(
                empty,
                text="Użyj przycisku 'Nowy task', aby dodać pierwszy task.",
                style="CardMuted.TLabel",
            ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_task_page(self, workspace: dict, image_index: int) -> None:
        project = workspace["project"]
        task = workspace["task"]
        label_templates = workspace["labels"]
        images = workspace["images"]
        annotations_by_image = workspace["annotations"]
        focus_annotation_id = self._task_pending_focus_annotation_id
        self._task_pending_focus_annotation_id = None

        reuse_existing_layout = (
            self._task_page_frame is not None
            and self._task_page_frame.winfo_exists()
            and self._task_page_task_id == task.id
            and self._task_page_project_id == project.id
        )

        if reuse_existing_layout:
            if focus_annotation_id is not None:
                self._task_selected_annotation_id = focus_annotation_id
            self.refresh_task_page(workspace, image_index)
            return

        self._set_active_nav("labels-checks" if workspace.get("image_order_label") else "projects")
        # Task mode: compact page padding and the navigation sidebar collapsed to icons, so the
        # image gets almost the whole window.
        frame = self._reset_content(task_mode=True)
        self._task_page_frame = frame
        self._task_page_task_id = task.id
        self._task_page_project_id = project.id
        frame.rowconfigure(0, weight=0)
        frame.rowconfigure(1, weight=1)
        frame.rowconfigure(2, weight=0)
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=0, minsize=280)

        order_label = str(workspace.get("image_order_label") or "").strip()
        is_ranked_order = bool(order_label)
        if is_ranked_order and self._return_model_loop_results_callback is not None:
            back_command = lambda: self._return_model_loop_results_callback(task.id)
            back_text = "Powrot do rankingu" if order_label == "Ranking Model in the loop" else "Powrót do wyników"
        else:
            back_command = lambda: self._open_project(project.id)
            back_text = "Powrot"

        counter_text = "0/0"
        current_image = None
        current_annotations = []
        if images:
            current_image = images[image_index]
            current_annotations = annotations_by_image.get(current_image.id, [])
            counter_text = f"{image_index + 1}/{len(images)}"

        self._task_label_templates_by_id = {item.id: item for item in label_templates if item.id is not None}
        self._task_current_annotations = current_annotations
        self._task_annotations_by_id = {item.id: item for item in current_annotations}
        self._task_current_image_path = current_image.file_path if current_image else None
        self._task_force_center_on_next_render = True
        self._task_current_draft_points = []
        supports_keypoint_annotations = any(item.label_type in {"Point", "Skeleton"} for item in label_templates)
        available_annotation_ids = set(self._task_annotations_by_id)
        if focus_annotation_id is not None:
            self._task_selected_annotation_id = focus_annotation_id
        if self._task_selected_annotation_id not in available_annotation_ids:
            self._task_selected_annotation_id = None
        self._task_editing_annotation_id = None
        label_values = [f"{item.id}|{item.name} [{item.label_type}]" for item in label_templates]
        self._task_label_values = label_values
        selected_label_value = self._task_selected_label_value if self._task_selected_label_value in label_values else ""
        if not selected_label_value and self._task_selected_label_value:
            # The active label was renamed: its value ("id|name [type]") changed, its id did not.
            selected_label_id = str(self._task_selected_label_value).split("|", 1)[0]
            selected_label_value = next((value for value in label_values if value.split("|", 1)[0] == selected_label_id), "")
        if not selected_label_value:
            selected_label_value = label_values[0] if label_values else ""
        self.task_label_var = tk.StringVar(value=selected_label_value)
        self._task_status_var = TrStringVar(value="Wybierz etykiete, aby annotowac obraz.")
        self._bind_task_navigation_keys()

        # ------------------------------------------------------------------ header: context + active label
        header = ttk.Frame(frame)
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        header.columnconfigure(1, weight=1)
        back_button = self._button(header, back_text, back_command, icon="back")
        back_button.grid(row=0, column=0, rowspan=2, sticky="w", padx=(0, 14))
        header_text = f"{project.name} / {task.name}"
        if order_label:
            header_text += f" / {order_label}"
        self._task_header_label = ttk.Label(header, text=header_text, style="TaskHeader.TLabel")
        self._task_header_label.grid(row=0, column=1, sticky="sw")
        image_name = Path(current_image.file_path).name if current_image else "Brak obrazu"
        self._task_image_name_label = ttk.Label(header, text=image_name, style="Muted.TLabel")
        self._task_image_name_label.grid(row=1, column=1, sticky="nw")

        label_box = ttk.Frame(header)
        label_box.grid(row=0, column=2, rowspan=2, sticky="e", padx=(16, 12))
        ttk.Label(
            label_box,
            text="Aktywna etykieta",
            style="SubHeader.TLabel",
            image=self._icon("tag", 16, Palette.ACCENT) or "",
            compound="left",
        ).pack(side="left")
        label_combo = ttk.Combobox(label_box, textvariable=self.task_label_var, values=label_values, state="readonly", width=36)
        label_combo.pack(side="left", padx=(10, 0))
        label_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_task_label_selected(self.task_label_var.get()))
        self._task_counter_label = ttk.Label(
            header,
            text=counter_text,
            style="Badge.TLabel",
            image=self._icon("image", 16, Palette.ACCENT_TEXT) or "",
            compound="left",
        )
        self._task_counter_label.grid(row=0, column=3, rowspan=2, sticky="e")

        # ------------------------------------------------------------------ image stage with the tool rail
        self._task_image_zoom = 1.0
        self._task_zoom_var = tk.StringVar(value=f"Zoom: {round(self._task_image_zoom * 100):d}%")

        stage = tk.Frame(frame, bg=Palette.APP_BG, bd=0, highlightthickness=0)
        stage.grid(row=1, column=0, sticky="nsew")
        # Column 0 is the room of the collapsed rail: collapsed it sits next to the image, expanded
        # it is drawn over the image (place), so the picture never shrinks.
        stage.columnconfigure(0, minsize=ToolRail.COLLAPSED_WIDTH + 8)
        stage.columnconfigure(1, weight=1)
        stage.rowconfigure(0, weight=1)
        self._task_annotation_canvas = tk.Canvas(
            stage,
            width=480,
            height=320,
            background=Palette.APP_BG,
            highlightthickness=0,
            bd=0,
            cursor="crosshair",
        )
        self._task_annotation_canvas.grid(row=0, column=1, sticky="nsew")
        self._task_annotation_canvas.bind("<ButtonPress-1>", self._on_task_image_press)
        self._task_annotation_canvas.bind("<B1-Motion>", self._on_task_image_drag)
        self._task_annotation_canvas.bind("<ButtonRelease-1>", self._on_task_image_release)
        self._task_annotation_canvas.bind("<Return>", self._shortcut_submit_annotation)
        self._task_annotation_canvas.bind("<KP_Enter>", self._shortcut_submit_annotation)
        self._task_annotation_canvas.bind("<MouseWheel>", self._on_task_annotation_mousewheel)
        self._task_annotation_canvas.bind("<Button-4>", self._on_task_annotation_mousewheel)
        self._task_annotation_canvas.bind("<Button-5>", self._on_task_annotation_mousewheel)
        self._task_annotation_canvas.bind("<ButtonPress-3>", self._on_task_right_click)
        self._task_annotation_canvas.bind("<B3-Motion>", self._on_task_pan_drag)
        self._task_annotation_canvas.bind("<ButtonRelease-3>", self._on_task_pan_end)
        # Middle button (pressed scroll wheel) pans the image as well.
        self._task_annotation_canvas.bind("<ButtonPress-2>", self._on_task_pan_start)
        self._task_annotation_canvas.bind("<B2-Motion>", self._on_task_pan_drag)
        self._task_annotation_canvas.bind("<ButtonRelease-2>", self._on_task_pan_end)
        self._task_annotation_canvas.bind("<Motion>", self._on_task_canvas_motion)
        self._task_annotation_canvas.bind("<Configure>", self._on_task_canvas_configure)

        rail = ToolRail(
            stage,
            self.icons,
            lambda widget, provider: HoverToolTip(widget, provider, side="right"),
            "NARZĘDZIA",
            on_toggle=lambda expanded: setattr(self, "_task_tools_expanded", bool(expanded)),
        )
        self._task_tool_rail = rail
        rail.add_section("ADNOTACJA")
        self._task_submit_button = rail.add_button(
            "Dodaj etykietę (Enter/N)",
            "add",
            self._request_task_submit,
            tooltip=lambda: "" if rail.expanded else "Dodaj/zapisz etykietę (Enter/N)",
            variant="accent",
        )
        rail.add_button(
            "Wyczyść etykiety (C)",
            "eraser",
            self._clear_current_image_annotations,
            tooltip="Usun wszystkie etykiety z aktualnego zdjecia (C)",
        )
        rail.add_button("Kopiuj z poprzedniego (V)", "copy", self._copy_task_annotation_from_previous_image)
        self._task_move_all_button = rail.add_button("Przesuń wszystkie etykiety", "move", self._toggle_move_all_labels)
        rail.add_button("Cofnij", "undo", self._undo_task_annotation_point)
        if supports_keypoint_annotations:
            rail.add_button("Ukryj/Odkryj keypoint (H)", "eye", self._toggle_selected_task_keypoint_visibility)
        rail.add_button(
            "Etykiety w zbiorze",
            "tag",
            lambda: self._request_manage_labels(project.id, task.id),
            tooltip="Zmień nazwę lub usuń etykietę w tym tasku albo w całym projekcie",
        )
        rail.add_section("ZDJĘCIE")
        rail.add_button(
            "Usun zdjecie",
            "delete",
            lambda: self._delete_image_callback and self._delete_image_callback(),
            tooltip="Usun aktualnie wyswietlane zdjecie z taska",
            variant="danger",
        )
        self._task_move_image_button = rail.add_button(
            self._move_image_button_text(),
            "move_to_folder",
            lambda: self._move_image_callback and self._move_image_callback(),
            tooltip=self._describe_move_image_target,
        )
        rail.add_button(
            "Zmień cel przenoszenia",
            "edit",
            lambda: self._change_move_image_target_callback and self._change_move_image_target_callback(),
            tooltip=lambda: "Zmień projekt/task, do którego przenoszone są zdjęcia"
            + (f"\nAktualnie: {self._move_image_target_text}" if self._move_image_target_text else ""),
        )
        rail.add_section("MODEL")
        rail.add_button(
            "Autoadnotacja obrazu",
            "bolt",
            lambda: self._auto_label_callback and self._auto_label_callback(),
            tooltip="Uruchom model dla biezacego zdjecia",
        )
        rail.add_button(
            "Autoadnotacja taska",
            "layers",
            lambda: self._auto_label_task_callback and self._auto_label_task_callback(),
            tooltip="Uruchom model dla zdjęć taska: od bieżącego do końca albo dla całego taska",
        )
        rail.add_button(
            "Ostatni model (S)",
            "repeat",
            lambda: self._run_last_model_callback and self._run_last_model_callback(),
            tooltip="Powtorz ostatnia konfiguracje modelu dla biezacego zdjecia (S)",
        )
        rail.add_button(
            "Dotrenuj YOLO",
            "tune",
            lambda: self._finetune_yolo_callback and self._finetune_yolo_callback(),
            tooltip="Dotrenuj model YOLO na danych tego taska",
        )
        rail.add_footer("Kółko: zoom\nŚrodkowy / prawy przycisk: przesuwanie\nA / D: poprzednie / następne\nW: przenieś zdjęcie, S: ostatni model")
        rail.place(x=0, y=0, relheight=1.0, width=ToolRail.COLLAPSED_WIDTH)
        rail.set_expanded(self._task_tools_expanded)
        rail.lift()

        self._render_task_annotation_canvas()
        if label_values:
            self._on_task_label_selected(self.task_label_var.get())

        # ------------------------------------------------------------------ labels of the image
        right_panel = ttk.Frame(frame, style="Panel.TFrame", padding=10)
        right_panel.grid(row=1, column=1, sticky="nsew", padx=(10, 0))
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(1, weight=1)
        ttk.Label(right_panel, text="ETYKIETY NA OBRAZIE", style="PanelSection.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        tree = ttk.Treeview(right_panel, columns=("type_short", "label", "source", "visible"), show="headings", height=10)
        tree.grid(row=1, column=0, sticky="nsew")
        self._task_annotations_tree = tree
        tree.heading("type_short", text="T")
        tree.heading("label", text="Etykieta")
        tree.heading("source", text="Zrodlo")
        tree.heading("visible", text="Widoczny")
        tree.column("type_short", width=28, minwidth=24, anchor="center")
        tree.column("label", width=104, minwidth=60, anchor="w")
        tree.column("source", width=54, minwidth=40, anchor="center")
        tree.column("visible", width=78, minwidth=60, anchor="center")

        self.annotation_ids_by_row = {}
        selected_row_id: str | None = None
        for annotation in current_annotations:
            row_id = tree.insert(
                "",
                "end",
                values=(
                    self._label_type_short_name(annotation.label_type),
                    annotation.label_name,
                    annotation.source,
                    "tak" if annotation.is_visible else "nie",
                ),
            )
            self.annotation_ids_by_row[row_id] = annotation.id
            if annotation.id == self._task_selected_annotation_id:
                selected_row_id = row_id

        tree.bind("<<TreeviewSelect>>", lambda _event: self._on_task_annotation_tree_selected(tree))
        if selected_row_id is not None:
            tree.selection_set(selected_row_id)
            tree.focus(selected_row_id)

        button_row = ttk.Frame(right_panel, style="PanelInner.TFrame")
        button_row.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        button_row.columnconfigure(0, weight=1, uniform="tree_buttons")
        button_row.columnconfigure(1, weight=1, uniform="tree_buttons")
        toggle_button = self._button(button_row, "Ukryj/Pokaz", lambda: self._toggle_selected_annotation(tree), icon="eye")
        toggle_button.grid(row=0, column=0, sticky="ew")
        delete_button = self._button(button_row, "Usun label", self._delete_selected_annotation, icon="delete", style="Danger.TButton")
        delete_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        self._build_task_model_box(right_panel, row=3)

        # ------------------------------------------------------------------ bottom bar: navigation, zoom, status
        bottom_bar = ttk.Frame(frame, style="Panel.TFrame", padding=(8, 6))
        bottom_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        bottom_bar.columnconfigure(2, weight=1)
        previous_buttons = ttk.Frame(bottom_bar, style="PanelInner.TFrame")
        previous_buttons.grid(row=0, column=0, sticky="w")
        self._button(previous_buttons, "Poprzednie (A)", lambda: self._change_image(-1), icon="chevron_left").pack(side="left")
        previous_unlabeled_button = self._button(
            previous_buttons,
            "Poprzednie bez etykiety (Y)",
            self._go_to_previous_unlabeled_image,
            icon="tag",
        )
        previous_unlabeled_button.pack(side="left", padx=(8, 0))

        zoom_controls = ttk.Frame(bottom_bar, style="PanelInner.TFrame")
        zoom_controls.grid(row=0, column=1, sticky="w", padx=(12, 12))
        zoom_out_button = self._button(
            zoom_controls,
            "",
            lambda: self._change_task_zoom(-0.25),
            icon="zoom_out",
            style="Icon.TButton",
            fallback_text="-",
        )
        zoom_out_button.grid(row=0, column=0)
        ttk.Label(zoom_controls, textvariable=self._task_zoom_var, width=11, anchor="center", style="PanelBody.TLabel").grid(
            row=0, column=1, padx=4
        )
        zoom_in_button = self._button(
            zoom_controls,
            "",
            lambda: self._change_task_zoom(0.25),
            icon="zoom_in",
            style="Icon.TButton",
            fallback_text="+",
        )
        zoom_in_button.grid(row=0, column=2)
        zoom_reset_button = self._button(zoom_controls, "", self._reset_task_zoom, icon="fit", style="Icon.TButton", fallback_text="Reset")
        zoom_reset_button.grid(row=0, column=3, padx=(4, 0))

        # Fixed height: a longer status text must not change the height of the image area
        # (a resized canvas re-fits and re-centres the image).
        status_holder = ttk.Frame(bottom_bar, style="PanelInner.TFrame", height=36)
        status_holder.grid(row=0, column=2, sticky="ew", padx=(4, 12))
        status_holder.grid_propagate(False)
        status_holder.columnconfigure(1, weight=1)
        status_holder.rowconfigure(0, weight=1)
        status_icon = self._icon("info", 16, Palette.ACCENT)
        if status_icon is not None:
            ttk.Label(status_holder, image=status_icon, style="PanelBody.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 8))
        status_label = ttk.Label(
            status_holder,
            textvariable=self._task_status_var,
            style="PanelMuted.TLabel",
            justify="left",
            wraplength=600,
        )
        status_label.grid(row=0, column=1, sticky="w")
        status_holder.bind(
            "<Configure>",
            lambda event: status_label.configure(wraplength=max(200, event.width - 40)),
            add="+",
        )

        next_buttons = ttk.Frame(bottom_bar, style="PanelInner.TFrame")
        next_buttons.grid(row=0, column=3, sticky="e")
        next_unlabeled_button = self._button(
            next_buttons,
            "Następne bez etykiety (U)",
            self._go_to_next_unlabeled_image,
            icon="tag",
        )
        next_unlabeled_button.pack(side="left")
        self._button(
            next_buttons,
            "Nastepne (D)",
            lambda: self._change_image(1),
            icon="chevron_right",
            icon_side="right",
            style="Accent.TButton",
        ).pack(side="left", padx=(8, 0))

        self._task_tooltips = [
            HoverToolTip(back_button, "Powrot do wynikow weryfikacji" if is_ranked_order else "Powrot do strony projektu"),
            HoverToolTip(status_label, lambda: self._task_status_var.get() if self._task_status_var is not None else ""),
            HoverToolTip(zoom_out_button, "Pomniejsz widok"),
            HoverToolTip(zoom_in_button, "Powieksz widok"),
            HoverToolTip(zoom_reset_button, "Dopasuj obraz do okna (100%)"),
            HoverToolTip(previous_unlabeled_button, "Przejdź do poprzedniego zdjęcia bez etykiet (Y)"),
            HoverToolTip(next_unlabeled_button, "Przejdź do następnego zdjęcia bez etykiet (U)"),
            HoverToolTip(toggle_button, "Zmien widocznosc zaznaczonego labela"),
            HoverToolTip(delete_button, "Usun label (Delete)"),
        ]

    # ------------------------------------------------------------------ auto-labeling model box

    def _build_task_model_box(self, parent: tk.Widget, row: int) -> None:
        """Model used by auto-labeling (S, 'Autoadnotacja obrazu/taska'): a list of models used
        before, run on the current image, choose another file, remove from the list."""
        box = ttk.Frame(parent, style="PanelInner.TFrame")
        box.grid(row=row, column=0, sticky="ew", pady=(14, 0))
        box.columnconfigure(0, weight=1)
        tk.Frame(box, bg=Palette.BORDER, height=1).grid(row=0, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(box, text="MODEL AUTOADNOTACJI", style="PanelSection.TLabel").grid(row=1, column=0, sticky="w", pady=(0, 6))

        combo = ttk.Combobox(box, state="readonly", width=26)
        combo.grid(row=2, column=0, sticky="ew")
        combo.bind("<<ComboboxSelected>>", self._on_task_model_selected)
        self._task_model_combo = combo

        details = ttk.Label(box, style="PanelMuted.TLabel", justify="left", wraplength=250)
        details.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        box.bind("<Configure>", lambda event: details.configure(wraplength=max(160, event.width - 4)), add="+")
        self._task_model_details_label = details

        buttons = ttk.Frame(box, style="PanelInner.TFrame")
        buttons.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        buttons.columnconfigure(0, weight=1, uniform="model_buttons")
        buttons.columnconfigure(1, weight=1, uniform="model_buttons")
        run_button = self._button(
            buttons,
            "Uruchom (S)",
            lambda: self._run_last_model_callback and self._run_last_model_callback(),
            icon="bolt",
            style="Soft.TButton",
            tooltip="Uruchom wybrany model dla bieżącego zdjęcia (S)",
        )
        run_button.grid(row=0, column=0, sticky="ew")
        choose_button = self._button(
            buttons,
            "Wybierz…",
            lambda: self._choose_auto_label_model_callback and self._choose_auto_label_model_callback(),
            icon="folder_open",
            tooltip="Wskaż plik modelu i ustaw tryb, implementację oraz progi",
        )
        choose_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        forget_button = self._button(
            buttons,
            "",
            self._forget_selected_task_model,
            icon="delete",
            style="Icon.TButton",
            tooltip="Usuń wybrany model z listy (plik zostaje na dysku)",
            fallback_text="X",
        )
        forget_button.grid(row=0, column=2, padx=(6, 0))
        self._task_model_buttons = {"run": run_button, "choose": choose_button, "forget": forget_button}
        HoverToolTip(combo, self._describe_active_task_model)
        HoverToolTip(details, self._describe_active_task_model)
        self.refresh_auto_label_model_box()

    def refresh_auto_label_model_box(self) -> None:
        combo = self._task_model_combo
        details = self._task_model_details_label
        if combo is None or details is None or not combo.winfo_exists():
            return
        state = self._auto_label_model_state_provider() if self._auto_label_model_state_provider is not None else {}
        entries = [dict(entry) for entry in (state.get("entries") or [])]
        active_index = state.get("active_index")
        if not isinstance(active_index, int) or not 0 <= active_index < len(entries):
            active_index = None
        unavailable_text = state.get("unavailable_text")
        self._task_model_entries = entries

        # Combobox values are data for i18n (never translated): the titles come translated already.
        combo.configure(values=[str(entry.get("title") or "") for entry in entries])
        if active_index is not None:
            combo.current(active_index)
        else:
            combo.set("")
        combo.configure(state="readonly" if entries and not unavailable_text else "disabled")

        active = entries[active_index] if active_index is not None else None
        if unavailable_text:
            text, style = str(unavailable_text), "PanelMuted.TLabel"
        elif active is not None:
            text = self._format_task_model_details(active)
            style = "PanelDanger.TLabel" if active.get("missing") else "PanelMuted.TLabel"
        elif entries:
            text, style = "Wybierz model z listy albo wskaż nowy plik przyciskiem „Wybierz…”.", "PanelMuted.TLabel"
        else:
            text, style = "Nie wybrano modelu. Wskaż plik modelu przyciskiem „Wybierz…”.", "PanelMuted.TLabel"
        details.configure(text=text, style=style)

        enabled = {
            "run": active is not None and not unavailable_text,
            "choose": not unavailable_text,
            "forget": active is not None,
        }
        for name, button in self._task_model_buttons.items():
            if button.winfo_exists():
                button.state(["!disabled"] if enabled.get(name) else ["disabled"])

    @staticmethod
    def _format_task_model_details(entry: dict[str, object]) -> str:
        mode = str(entry.get("mode") or "")
        lines = [f"{tr(mode)} · {tr(str(entry.get('runtime_label') or ''))}"]
        thresholds: list[str] = []
        for name, key in (("conf", "confidence"), ("IoU", "iou")):
            if name == "IoU" and mode == "Klasyfikacja":
                continue
            try:
                thresholds.append(f"{name} {float(entry.get(key)):.2f}")
            except (TypeError, ValueError):
                continue
        if thresholds:
            lines.append(" · ".join(thresholds))
        if entry.get("missing"):
            lines.append(tr("Plik modelu nie istnieje."))
        return "\n".join(lines)

    def _describe_active_task_model(self) -> str:
        combo = self._task_model_combo
        if combo is None or not combo.winfo_exists():
            return ""
        index = combo.current()
        if not 0 <= index < len(self._task_model_entries):
            return "Model używany przez autoadnotację i skrót S"
        return str(self._task_model_entries[index].get("path") or "")

    def _on_task_model_selected(self, _event=None) -> None:
        combo = self._task_model_combo
        index = combo.current() if combo is not None else -1
        # Back to the image: the arrows pan it and do not scroll the list.
        if self._task_annotation_canvas is not None and self._task_annotation_canvas.winfo_exists():
            self._task_annotation_canvas.focus_set()
        if index >= 0 and self._select_auto_label_model_callback is not None:
            self._select_auto_label_model_callback(index)

    def _forget_selected_task_model(self) -> None:
        combo = self._task_model_combo
        index = combo.current() if combo is not None and combo.winfo_exists() else -1
        if index >= 0 and self._forget_auto_label_model_callback is not None:
            self._forget_auto_label_model_callback(index)

    def refresh_task_page(self, workspace: dict, image_index: int) -> None:
        if self._task_page_frame is None or not self._task_page_frame.winfo_exists():
            self.show_task_page(workspace, image_index)
            return
        if self._task_annotation_canvas is None or self._task_annotations_tree is None:
            self.show_task_page(workspace, image_index)
            return

        project = workspace["project"]
        task = workspace["task"]
        label_templates = workspace["labels"]
        images = workspace["images"]
        annotations_by_image = workspace["annotations"]

        if self._task_page_task_id != task.id or self._task_page_project_id != project.id:
            self.show_task_page(workspace, image_index)
            return

        previous_image_path = self._task_current_image_path
        viewport_focus = self._get_task_canvas_focus()
        previous_editing_annotation_id = self._task_editing_annotation_id
        previous_draft_points = [self._clone_task_point(point) for point in self._task_current_draft_points]
        previous_selected_draft_point_index = self._task_selected_draft_point_index

        counter_text = "0/0"
        current_image = None
        current_annotations: list[AnnotationRecord] = []
        if images:
            safe_index = max(0, min(image_index, len(images) - 1))
            current_image = images[safe_index]
            current_annotations = annotations_by_image.get(current_image.id, [])
            counter_text = f"{safe_index + 1}/{len(images)}"

        if self._task_header_label is not None and self._task_header_label.winfo_exists():
            order_label = str(workspace.get("image_order_label") or "").strip()
            header_text = f"{project.name} / {task.name}"
            if order_label:
                header_text += f" / {order_label}"
            self._task_header_label.configure(text=header_text)
        if self._task_counter_label is not None and self._task_counter_label.winfo_exists():
            self._task_counter_label.configure(text=counter_text)
        if self._task_image_name_label is not None and self._task_image_name_label.winfo_exists():
            self._task_image_name_label.configure(text=Path(current_image.file_path).name if current_image else "Brak obrazu")

        self._task_label_templates_by_id = {item.id: item for item in label_templates if item.id is not None}
        self._task_current_annotations = current_annotations
        self._task_annotations_by_id = {item.id: item for item in current_annotations}
        self._task_current_image_path = current_image.file_path if current_image else None
        self._task_current_draft_points = []
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        self._task_drag_origin_points = []

        available_annotation_ids = set(self._task_annotations_by_id)
        if previous_editing_annotation_id in available_annotation_ids:
            self._task_editing_annotation_id = previous_editing_annotation_id
            self._task_selected_annotation_id = previous_editing_annotation_id
            self._task_current_draft_points = previous_draft_points
            if previous_selected_draft_point_index is not None and 0 <= previous_selected_draft_point_index < len(previous_draft_points):
                self._task_selected_draft_point_index = previous_selected_draft_point_index
            else:
                self._task_selected_draft_point_index = None
        else:
            self._task_editing_annotation_id = None
            self._task_current_draft_points = []
            self._task_selected_draft_point_index = None
        if self._task_selected_annotation_id not in available_annotation_ids:
            self._task_selected_annotation_id = None
        self._refresh_task_submit_button()

        tree = self._task_annotations_tree
        tree.delete(*tree.get_children())
        self.annotation_ids_by_row = {}
        selected_row_id: str | None = None
        for annotation in current_annotations:
            row_id = tree.insert(
                "",
                "end",
                values=(
                    self._label_type_short_name(annotation.label_type),
                    annotation.label_name,
                    annotation.source,
                    "tak" if annotation.is_visible else "nie",
                ),
            )
            self.annotation_ids_by_row[row_id] = annotation.id
            if annotation.id == self._task_selected_annotation_id:
                selected_row_id = row_id

        if selected_row_id is not None:
            self._task_syncing_tree_selection = True
            tree.selection_set(selected_row_id)
            self._task_syncing_tree_selection = False
            tree.focus(selected_row_id)
            tree.see(selected_row_id)

        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if self._task_status_var is not None and label_template is not None:
            self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))

        should_redraw_full_canvas = self._task_current_image_path != previous_image_path or self._task_image_render_box is None
        if not should_redraw_full_canvas:
            self._render_task_annotation_overlay()
            return

        if previous_image_path != self._task_current_image_path:
            self._task_pending_zoom_canvas_anchor = None
            self._task_force_center_on_next_render = True
            self._task_pending_canvas_focus = self._default_task_canvas_focus()
        elif viewport_focus is not None:
            self._task_pending_canvas_focus = viewport_focus

        self._render_task_annotation_canvas()

    def show_settings_page(self, description: str, show_model_result_dialog: bool = True) -> None:
        self._set_active_nav("settings")
        frame = self._reset_content()
        frame.rowconfigure(1, weight=1)
        self._build_page_header(frame, "Ustawienia", "Konfiguracja aplikacji i lokalizacje danych", icon="settings")
        canvas, body = self._create_scroll_area(frame, row=1)
        body.columnconfigure(0, weight=1)

        language_card = ttk.Frame(body, style="Card.TFrame", padding=(20, 16))
        language_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        language_card.columnconfigure(1, weight=1)
        ttk.Label(language_card, text="Język interfejsu", style="CardTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        language_codes = list(LANGUAGE_NAMES)
        # The names stay as they are in both languages: "Polski" / "English".
        language_var = tk.StringVar(value=LANGUAGE_NAMES[get_language()])
        language_combo = ttk.Combobox(
            language_card,
            textvariable=language_var,
            values=[LANGUAGE_NAMES[code] for code in language_codes],
            state="readonly",
            width=18,
        )
        language_combo.grid(row=1, column=0, sticky="w")

        def on_language_selected(_event=None) -> None:
            selected_name = language_var.get()
            code = next((code for code in language_codes if LANGUAGE_NAMES[code] == selected_name), None)
            if code is not None and code != get_language() and self._change_language_callback is not None:
                self._change_language_callback(code)

        language_combo.bind("<<ComboboxSelected>>", on_language_selected)
        ttk.Label(
            language_card,
            text="Zmiana obowiązuje od razu i jest zapamiętywana.",
            style="CardMuted.TLabel",
        ).grid(row=1, column=1, sticky="w", padx=(12, 0))

        model_card = ttk.Frame(body, style="Card.TFrame", padding=(20, 16))
        model_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        model_card.columnconfigure(0, weight=1)
        ttk.Label(model_card, text="Autoadnotacja", style="CardTitle.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 6))
        show_result_var = tk.BooleanVar(value=show_model_result_dialog)

        def on_show_result_toggled() -> None:
            if self._show_model_result_dialog_callback is not None:
                self._show_model_result_dialog_callback(bool(show_result_var.get()))

        ttk.Checkbutton(
            model_card,
            text="Pokazuj okno z podsumowaniem po uruchomieniu modelu na jednym zdjęciu",
            variable=show_result_var,
            command=on_show_result_toggled,
            style="Card.TCheckbutton",
        ).grid(row=1, column=0, sticky="w")
        ttk.Label(
            model_card,
            text="Po wyłączeniu wynik (np. po skrócie S) pojawia się jako krótkie powiadomienie, które samo znika. "
            "Błędy modelu są pokazywane zawsze.",
            style="CardMuted.TLabel",
            wraplength=760,
            justify="left",
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))

        sections = ttk.Frame(body)
        sections.grid(row=2, column=0, sticky="ew")
        sections.columnconfigure(0, weight=1)
        self._render_text_sections(sections, description)
        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_labels_checks_page(self, projects: list[ProjectSummary]) -> None:
        self._set_active_nav("labels-checks")
        frame = self._reset_content()
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        self._build_page_header(
            frame,
            "Weryfikacja annotacji",
            "Wybierz projekt, a następnie task do sprawdzenia.",
            icon="checks",
        )
        canvas, body = self._create_scroll_area(frame, row=1)
        for row_index, project in enumerate(projects):
            row = ttk.Frame(body, style="Card.TFrame", padding=(16, 12))
            row.grid(row=row_index, column=0, sticky="ew", padx=2, pady=(0, 10))
            row.columnconfigure(1, weight=1)
            tile = self.icons.tile("projects", 40, outer=Palette.SURFACE)
            if tile is not None:
                tk.Label(row, image=tile, bg=Palette.SURFACE, bd=0).grid(row=0, column=0, rowspan=2, padx=(0, 14))
            ttk.Label(row, text=project.name, style="CardTitle.TLabel").grid(row=0, column=1, sticky="w")
            ttk.Label(
                row,
                text=f"Taski: {project.task_count}  \u00b7  Obrazy: {project.image_count}  \u00b7  Adnotacje: {project.annotation_count}",
                style="CardMuted.TLabel",
            ).grid(row=1, column=1, sticky="w", pady=(2, 0))
            self._button(
                row,
                "Otwórz",
                lambda project_id=project.id: self._open_checks_project_callback(project_id),
                icon="chevron_right",
                icon_side="right",
            ).grid(row=0, column=2, rowspan=2, padx=(12, 0))
            self._bind_card_interactions(
                [row],
                lambda _event: None,
                lambda _event, project_id=project.id: self._open_checks_project_callback(project_id),
            )
            self._bind_card_hover(row)
        if not projects:
            ttk.Label(body, text="Brak projektów do weryfikacji.", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_labels_checks_project_page(self, project: ProjectDetails, tasks: list[TaskSummary]) -> None:
        self._set_active_nav("labels-checks")
        frame = self._reset_content()
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        self._build_page_header(
            frame,
            f"Weryfikacja / {project.name}",
            "Wybierz task, który chcesz sprawdzić.",
            icon="checks",
            back_command=lambda: self._nav_callback("labels-checks"),
        )
        canvas, body = self._create_scroll_area(frame, row=1)
        for row_index, task in enumerate(tasks):
            row = ttk.Frame(body, style="Card.TFrame", padding=(16, 12))
            row.grid(row=row_index, column=0, sticky="ew", padx=2, pady=(0, 10))
            row.columnconfigure(0, weight=1)
            ttk.Label(row, text=task.name, style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(
                row,
                text=f"Obrazy: {task.image_count}  \u00b7  Adnotacje: {task.annotation_count}",
                style="CardMuted.TLabel",
            ).grid(row=1, column=0, sticky="w", pady=(2, 0))
            self._button(
                row,
                "Sprawdź",
                lambda task_id=task.id: self._open_checks_task_callback(task_id),
                icon="checks",
                style="Accent.TButton",
            ).grid(row=0, column=1, rowspan=2, padx=(12, 0))
            self._bind_card_interactions(
                [row],
                lambda _event: None,
                lambda _event, task_id=task.id: self._open_checks_task_callback(task_id),
            )
            self._bind_card_hover(row)
        if not tasks:
            ttk.Label(body, text="Projekt nie zawiera tasków.", style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        self._bind_mousewheel_scrolling(canvas, canvas)

    def show_labels_checks_task_page(self, workspace: dict) -> None:
        self._set_active_nav("labels-checks")
        frame = self._reset_content()
        frame.columnconfigure(0, weight=1)
        task = workspace["task"]
        project = workspace["project"]
        self._build_page_header(
            frame,
            f"Weryfikacja / {project.name} / {task.name}",
            f"Obrazy: {len(workspace['images'])}  \u00b7  Adnotacje: {sum(len(items) for items in workspace['annotations'].values())}",
            icon="checks",
            back_command=lambda: self._open_checks_project_callback(project.id),
        )
        actions = ttk.Frame(frame, style="Panel.TFrame", padding=(14, 10))
        actions.grid(row=1, column=0, sticky="ew")
        actions.columnconfigure(1, weight=1)

        ttk.Label(actions, text="OBRAZY", style="PanelSection.TLabel", width=10).grid(row=0, column=0, sticky="w", pady=(0, 8))
        image_actions = ttk.Frame(actions, style="PanelInner.TFrame")
        image_actions.grid(row=0, column=1, sticky="w", pady=(0, 8))
        duplicate_threshold_var = tk.DoubleVar(value=getattr(self, "_last_clip_threshold", 0.98))
        ttk.Label(image_actions, text="Próg CLIP", style="PanelBody.TLabel").pack(side="left")
        ttk.Spinbox(image_actions, from_=0.5, to=1.0, increment=0.01, textvariable=duplicate_threshold_var, width=7).pack(
            side="left", padx=(6, 8)
        )
        self._button(
            image_actions,
            "Podziel na grupy podobieństwa",
            lambda: self._request_duplicate_search(task.id, duplicate_threshold_var),
            icon="layers",
        ).pack(side="left")

        ttk.Label(actions, text="ETYKIETY", style="PanelSection.TLabel", width=10).grid(row=1, column=0, sticky="w")
        label_actions = ttk.Frame(actions, style="PanelInner.TFrame")
        label_actions.grid(row=1, column=1, sticky="w")
        self._button(
            label_actions,
            "Znajdź nakładające się etykiety",
            lambda: self._find_annotation_overlaps_callback(task.id),
            icon="search",
        ).pack(side="left")
        position_button = self._button(
            label_actions,
            "Analiza położenia etykiet",
            lambda: self._run_label_position_callback(task.id) if self._run_label_position_callback else None,
            icon="fit",
            state="normal" if self._run_label_position_callback else "disabled",
        )
        position_button.pack(side="left", padx=(10, 0))
        HoverToolTip(
            position_button,
            "Etykiety poza obrazem, zdegenerowane i zdublowane oraz nietypowe położenie, rozmiar i proporcje "
            "w obrębie każdej klasy (z mapą rozkładu położeń).",
        )
        self._button(label_actions, "Model in the loop", lambda: self._run_model_loop_callback(task.id), icon="chart").pack(side="left", padx=(10, 0))
        has_skeleton_labels = any(label.label_type == "Skeleton" for label in workspace["labels"])
        keypoint_button = self._button(
            label_actions,
            "Walidacja keypointów",
            lambda: self._run_keypoint_validation_callback(task.id) if self._run_keypoint_validation_callback else None,
            icon="pulse",
            state="normal" if has_skeleton_labels and self._run_keypoint_validation_callback else "disabled",
        )
        keypoint_button.pack(side="left", padx=(10, 0))
        HoverToolTip(
            keypoint_button,
            "Reguły strukturalne + ranking anomalii keypointów (pose_data_validation)"
            if has_skeleton_labels
            else "Projekt nie ma etykiet typu Skeleton.",
        )
        ttk.Frame(frame, height=6).grid(row=2, column=0, sticky="ew")

    def _request_duplicate_search(self, task_id: int, threshold_var: tk.DoubleVar) -> None:
        try:
            threshold = float(threshold_var.get())
        except (tk.TclError, ValueError):
            threshold = -1.0
        if not 0.0 < threshold <= 1.0:
            self.show_toast("Próg CLIP musi być liczbą z zakresu 0-1.", kind="error")
            return
        self._last_clip_threshold = threshold
        self._find_duplicates_callback(task_id, threshold)

    def show_annotation_overlap_results(self, workspace: dict, results: list[dict[str, object]]) -> None:
        self.show_labels_checks_task_page(workspace)
        frame = self.content.winfo_children()[0]
        result_frame = ttk.Frame(frame)
        result_frame.grid(row=3, column=0, sticky="nsew", pady=(20, 0))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(1, weight=1)
        conflict_count = sum(len(item["conflicts"]) for item in results)
        ttk.Label(
            result_frame,
            text=f"Obrazy z nakładającymi się etykietami: {len(results)} | Pary konfliktów: {conflict_count}",
            style="SubHeader.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 8))
        if not results:
            ttk.Label(result_frame, text="Nie znaleziono nakładających się etykiet.").grid(row=1, column=0, sticky="w")
            return

        tree = ttk.Treeview(
            result_frame,
            columns=("file", "count", "redundant", "pairs"),
            show="headings",
            height=min(16, len(results)),
        )
        tree.heading("file", text="Obraz")
        tree.heading("count", text="Konflikty")
        tree.heading("redundant", text="Do usunięcia")
        tree.heading("pairs", text="Nakładające się etykiety")
        tree.column("file", width=280, stretch=True)
        tree.column("count", width=80, stretch=False, anchor="center")
        tree.column("redundant", width=100, stretch=False, anchor="center")
        tree.column("pairs", width=520, stretch=True)
        tree.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(result_frame, orient="vertical", command=tree.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        tree.configure(yscrollcommand=scrollbar.set)

        result_by_row: dict[str, dict[str, object]] = {}
        overlap_image_order = [int(item["image_id"]) for item in results]
        for item in results:
            pairs = ", ".join(
                f"{conflict['first_label']} + {conflict['second_label']}"
                for conflict in item["conflicts"]
            )
            row_id = tree.insert(
                "",
                "end",
                values=(
                    Path(str(item["path"])).name,
                    len(item["conflicts"]),
                    len(item.get("redundant_annotation_ids") or []),
                    pairs,
                ),
            )
            result_by_row[row_id] = item

        def open_selected(_event=None) -> None:
            selection = tree.selection()
            if not selection:
                return
            item = result_by_row[selection[0]]
            self._open_checked_image_callback(
                workspace["task"].id,
                int(item["image_id"]),
                overlap_image_order,
                0,
                "Nakładające się etykiety",
            )

        def delete_overlaps(selected_only: bool) -> None:
            if self._delete_overlapping_annotations_callback is None:
                return
            if not selected_only:
                self._delete_overlapping_annotations_callback(workspace["task"].id, None)
                return
            selection = tree.selection()
            if not selection:
                self.show_toast("Zaznacz obrazy na liście.", kind="error")
                return
            image_ids = [int(result_by_row[row_id]["image_id"]) for row_id in selection]
            self._delete_overlapping_annotations_callback(workspace["task"].id, image_ids)

        tree.bind("<Double-1>", open_selected)
        button_row = ttk.Frame(result_frame)
        button_row.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        button_row.columnconfigure(2, weight=1)
        delete_state = "normal" if self._delete_overlapping_annotations_callback else "disabled"
        delete_selected_button = self._button(
            button_row,
            "Usuń nakładające się z zaznaczonych (zostaw po 1)",
            lambda: delete_overlaps(True),
            icon="delete",
            style="Danger.TButton",
            state=delete_state,
        )
        delete_selected_button.grid(row=0, column=0, sticky="w")
        delete_all_button = self._button(
            button_row,
            "Usuń wszystkie nakładające się (zostaw po 1)",
            lambda: delete_overlaps(False),
            icon="delete",
            style="Danger.TButton",
            state=delete_state,
        )
        delete_all_button.grid(row=0, column=1, sticky="w", padx=(8, 0))
        overlap_tooltip = (
            "Z każdej grupy nakładających się etykiet zostaje jedna - dodana najwcześniej. "
            "Etykiety, które na nic nie nachodzą, nie są zmieniane."
        )
        HoverToolTip(delete_selected_button, overlap_tooltip)
        HoverToolTip(delete_all_button, overlap_tooltip)
        ttk.Button(button_row, text="Otwórz zaznaczony obraz", command=open_selected).grid(row=0, column=3, sticky="e")
        frame.rowconfigure(3, weight=1)

    DUPLICATE_PAGE_IMAGES = 24
    DUPLICATE_GROUP_PREVIEW = 12
    DUPLICATE_CARD_SIZE = (214, 236)
    DUPLICATE_SORT_OPTIONS = (
        ("size_desc", "Największe grupy najpierw"),
        ("size_asc", "Najmniejsze grupy najpierw"),
        ("similarity_desc", "Najbardziej podobne najpierw"),
        ("order", "Kolejność wykrycia"),
    )

    def show_duplicate_results(
        self,
        workspace: dict,
        groups: list[list[dict[str, object]]],
        similarity_threshold: float,
        initial_page: int = 0,
    ) -> None:
        self.show_labels_checks_task_page(workspace)
        frame = self.content.winfo_children()[0]
        task_id = workspace["task"].id
        state = self._duplicate_view_state
        if int(state.get("task_id", -1)) != task_id:
            state.clear()
            state["task_id"] = task_id
        selected: set[int] = state.setdefault("selected", set())
        visible_counts: dict[int, int] = state.setdefault("visible_counts", {})
        present_ids = {int(item["image_id"]) for group in groups for item in group}
        selected.intersection_update(present_ids)
        sort_labels = {key: tr(label) for key, label in self.DUPLICATE_SORT_OPTIONS}
        sort_keys_by_label = {label: key for key, label in sort_labels.items()}

        # ------------------------------------------------------------------ toolbar: summary, paging, selection
        result_bar = ttk.Frame(frame)
        result_bar.grid(row=3, column=0, sticky="ew", pady=(14, 6))
        result_bar.columnconfigure(0, weight=1)
        summary_var = TrStringVar()
        ttk.Label(result_bar, textvariable=summary_var, style="SubHeader.TLabel").grid(row=0, column=0, sticky="w")
        previous_button = self._button(result_bar, "Poprzednia", None, icon="chevron_left")
        previous_button.grid(row=0, column=1, padx=(12, 6))
        page_var = TrStringVar()
        ttk.Label(result_bar, textvariable=page_var, width=14, anchor="center").grid(row=0, column=2)
        next_button = self._button(result_bar, "Następna", None, icon="chevron_right", icon_side="right")
        next_button.grid(row=0, column=3, padx=(6, 0))

        filter_bar = ttk.Frame(frame, style="Panel.TFrame", padding=(12, 8))
        filter_bar.grid(row=4, column=0, sticky="ew", pady=(0, 6))
        ttk.Label(filter_bar, text="Zdjęć w grupie: od", style="PanelBody.TLabel").pack(side="left")
        min_size_var = tk.StringVar(value=str(state.get("min_size", 2)))
        max_size_var = tk.StringVar(value=str(state.get("max_size", "")) if state.get("max_size") else "")
        min_spin = ttk.Spinbox(filter_bar, from_=2, to=100000, increment=1, textvariable=min_size_var, width=6)
        min_spin.pack(side="left", padx=(6, 6))
        ttk.Label(filter_bar, text="do", style="PanelBody.TLabel").pack(side="left")
        max_spin = ttk.Spinbox(filter_bar, from_=2, to=100000, increment=1, textvariable=max_size_var, width=6)
        max_spin.pack(side="left", padx=(6, 4))
        ttk.Label(filter_bar, text="(puste = bez limitu)", style="PanelMuted.TLabel").pack(side="left", padx=(0, 14))
        ttk.Label(filter_bar, text="Sortuj:", style="PanelBody.TLabel").pack(side="left")
        sort_var = tk.StringVar(value=sort_labels.get(str(state.get("sort", "size_desc")), sort_labels["size_desc"]))
        sort_combo = ttk.Combobox(filter_bar, textvariable=sort_var, values=list(sort_labels.values()), state="readonly", width=28)
        sort_combo.pack(side="left", padx=(6, 12))
        apply_filter_button = self._button(filter_bar, "Filtruj", None, icon="search")
        apply_filter_button.pack(side="left")
        clear_filter_button = self._button(filter_bar, "Wyczyść filtr", None)
        clear_filter_button.pack(side="left", padx=(6, 0))

        selection_bar = ttk.Frame(frame, style="Panel.TFrame", padding=(12, 8))
        selection_bar.grid(row=5, column=0, sticky="ew", pady=(0, 8))
        selection_bar.columnconfigure(0, weight=1)
        selection_var = TrStringVar()
        ttk.Label(selection_bar, textvariable=selection_var, style="PanelBody.TLabel").grid(row=0, column=0, sticky="w")
        select_duplicates_button = self._button(selection_bar, "Zaznacz duplikaty w widocznych grupach", None, icon="check")
        select_duplicates_button.grid(row=0, column=1, padx=(8, 0))
        clear_selection_button = self._button(selection_bar, "Wyczyść zaznaczenie", None, icon="eraser")
        clear_selection_button.grid(row=0, column=2, padx=(8, 0))
        delete_selected_button = self._button(selection_bar, "Usuń zaznaczone", None, icon="delete", style="Danger.TButton")
        delete_selected_button.grid(row=0, column=3, padx=(8, 0))
        delete_all_button = self._button(selection_bar, "Usuń duplikaty z widocznych grup (zostaw po 1)", None, icon="delete", style="Danger.TButton")
        delete_all_button.grid(row=0, column=4, padx=(8, 0))
        HoverToolTip(select_duplicates_button, "Zaznacza wszystkie obrazy poza pierwszym w każdej grupie spełniającej filtr.")
        HoverToolTip(delete_selected_button, "Usuwa zaznaczone obrazy z taska (pliki zostają na dysku). Kliknij miniaturę, aby ją zaznaczyć.")

        # ------------------------------------------------------------------ gallery
        gallery_wrap = ttk.Frame(frame)
        gallery_wrap.grid(row=6, column=0, sticky="nsew")
        gallery_wrap.columnconfigure(0, weight=1)
        gallery_wrap.rowconfigure(0, weight=1)
        canvas = tk.Canvas(gallery_wrap, highlightthickness=0, background=Palette.APP_BG, yscrollincrement=48)
        scrollbar = ttk.Scrollbar(gallery_wrap, orient="vertical", command=canvas.yview)
        gallery = ttk.Frame(canvas)
        gallery.columnconfigure(0, weight=1)
        gallery_window = canvas.create_window((0, 0), window=gallery, anchor="nw")
        gallery.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(gallery_window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        render_progress_var = TrStringVar(value="")
        render_progress_label = ttk.Label(gallery_wrap, textvariable=render_progress_var, style="Muted.TLabel")
        render_progress_label.grid(row=1, column=0, sticky="w", pady=(4, 0))
        frame.rowconfigure(6, weight=1)
        self._bind_mousewheel_scrolling(canvas, canvas)
        self._bind_mousewheel_scrolling(canvas, gallery)

        view: dict[str, object] = {"page": max(0, int(initial_page)), "generation": 0, "pages": [], "visible": []}
        card_widgets: dict[int, list[tuple[tk.Frame, tk.BooleanVar]]] = {}

        def parse_size(value: str, default: int | None) -> int | None:
            try:
                number = int(str(value).strip())
            except ValueError:
                return default
            return max(2, number)

        def group_similarity(group: list[dict[str, object]]) -> float:
            return min((float(item.get("similarity") or 0.0) for item in group), default=0.0)

        def filtered_groups() -> list[tuple[int, list[dict[str, object]]]]:
            min_size = int(state.get("min_size", 2) or 2)
            max_size = state.get("max_size")
            items = [
                (index, group)
                for index, group in enumerate(groups)
                if len(group) >= min_size and (not max_size or len(group) <= int(max_size))
            ]
            sort_key = str(state.get("sort", "size_desc"))
            if sort_key == "size_desc":
                items.sort(key=lambda item: (-len(item[1]), item[0]))
            elif sort_key == "size_asc":
                items.sort(key=lambda item: (len(item[1]), item[0]))
            elif sort_key == "similarity_desc":
                items.sort(key=lambda item: (-group_similarity(item[1]), item[0]))
            return items

        def build_pages(items: list[tuple[int, list[dict[str, object]]]]) -> list[list[tuple[int, list[dict[str, object]]]]]:
            pages: list[list[tuple[int, list[dict[str, object]]]]] = []
            current: list[tuple[int, list[dict[str, object]]]] = []
            current_images = 0
            for index, group in items:
                shown = min(len(group), self.DUPLICATE_GROUP_PREVIEW) if len(group) > self.DUPLICATE_PAGE_IMAGES else len(group)
                if current and current_images + shown > self.DUPLICATE_PAGE_IMAGES:
                    pages.append(current)
                    current = []
                    current_images = 0
                current.append((index, group))
                current_images += shown
            if current or not pages:
                pages.append(current)
            return pages

        def group_key(group: list[dict[str, object]]) -> int:
            return int(group[0]["image_id"]) if group else -1

        def refresh_selection_texts() -> None:
            count = len(selected)
            selection_var.set(
                f"Zaznaczone do usunięcia: {count}" if count else "Kliknij miniatury, aby zaznaczyć zdjęcia do usunięcia."
            )
            delete_selected_button.configure(text=tr("Usuń zaznaczone") + (f" ({count})" if count else ""))
            delete_selected_button.state(["!disabled"] if count else ["disabled"])
            clear_selection_button.state(["!disabled"] if count else ["disabled"])

        def paint_card(card: tk.Frame, is_selected: bool) -> None:
            if card.winfo_exists():
                card.configure(highlightbackground=Palette.DANGER if is_selected else Palette.BORDER)

        def set_selected(image_id: int, value: bool) -> None:
            if value:
                selected.add(image_id)
            else:
                selected.discard(image_id)
            for card, variable in card_widgets.get(image_id, []):
                if bool(variable.get()) != value:
                    variable.set(value)
                paint_card(card, value)
            refresh_selection_texts()

        def toggle_selected(image_id: int) -> None:
            set_selected(image_id, image_id not in selected)

        def select_images(image_ids: list[int], value: bool = True) -> None:
            for image_id in image_ids:
                set_selected(int(image_id), value)

        def visible_image_order() -> list[int]:
            return [int(item["image_id"]) for _index, group in view["visible"] for item in group]

        def open_image(image_id: int) -> None:
            state["page"] = int(view["page"])
            try:
                state["scroll"] = float(canvas.yview()[0])
            except tk.TclError:
                state["scroll"] = 0.0
            self._open_checked_image_callback(
                task_id,
                image_id,
                visible_image_order(),
                int(view["page"]),
                "Grupy podobieństwa",
            )

        def render_page(page_index: int, restore_scroll: float | None = None) -> None:
            view["generation"] = int(view["generation"]) + 1
            active_generation = view["generation"]
            pages = view["pages"]
            page_count = len(pages)
            view["page"] = max(0, min(page_index, page_count - 1))
            state["page"] = view["page"]
            self._release_widget_images(gallery)
            for child in gallery.winfo_children():
                child.destroy()
            card_widgets.clear()

            page_var.set(f"Strona {int(view['page']) + 1} / {page_count}")
            previous_button.state(["disabled"] if view["page"] == 0 else ["!disabled"])
            next_button.state(["disabled"] if view["page"] >= page_count - 1 else ["!disabled"])
            canvas.yview_moveto(0.0)

            canvas.update_idletasks()
            card_width, card_height = self.DUPLICATE_CARD_SIZE
            available_width = max(canvas.winfo_width(), self.content.winfo_width() - 80, 600)
            columns = max(1, (available_width - 40) // (card_width + 10))
            cards_to_render: list[tuple[tk.Widget, int, int, dict[str, object], bool]] = []
            for row_index, (group_index, group) in enumerate(pages[view["page"]]):
                key = group_key(group)
                group_frame = ttk.Frame(gallery, style="Card.TFrame", padding=(12, 10))
                group_frame.grid(row=row_index, column=0, sticky="ew", pady=(0, 10), padx=(0, 4))
                group_frame.columnconfigure(0, weight=1)
                header = ttk.Frame(group_frame, style="CardInner.TFrame")
                header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
                header.columnconfigure(0, weight=1)
                ttk.Label(
                    header,
                    text=f"Grupa {group_index + 1}  ·  {len(group)} obrazów  ·  min. CLIP {group_similarity(group):.3f}",
                    style="CardTitle.TLabel",
                ).grid(row=0, column=0, sticky="w")
                group_ids = [int(item["image_id"]) for item in group]
                header_buttons = ttk.Frame(header, style="CardInner.TFrame")
                header_buttons.grid(row=0, column=1, sticky="e")
                self._button(
                    header_buttons,
                    "Zaznacz duplikaty",
                    lambda ids=group_ids: select_images(ids[1:]),
                    icon="check",
                    style="Link.TButton",
                    tooltip="Zaznacz wszystkie obrazy grupy poza pierwszym",
                ).pack(side="left")
                self._button(
                    header_buttons,
                    "Zaznacz grupę",
                    lambda ids=group_ids: select_images(ids, not all(image_id in selected for image_id in ids)),
                    style="Link.TButton",
                    tooltip="Zaznacz / odznacz wszystkie obrazy grupy",
                ).pack(side="left", padx=(4, 8))
                self._button(
                    header_buttons,
                    "Usuń duplikaty z grupy",
                    lambda selected_group_index=group_index: self._delete_duplicate_group_callback(
                        task_id, groups, selected_group_index, similarity_threshold, int(view["page"])
                    ),
                ).pack(side="left")
                self._button(
                    header_buttons,
                    "Usuń całą grupę",
                    lambda selected_group_index=group_index: self._delete_similarity_group_callback(
                        task_id, groups, selected_group_index, similarity_threshold, int(view["page"])
                    ),
                    style="Danger.TButton",
                ).pack(side="left", padx=(6, 0))

                cards_frame = ttk.Frame(group_frame, style="CardInner.TFrame")
                cards_frame.grid(row=1, column=0, sticky="w")
                default_visible = self.DUPLICATE_GROUP_PREVIEW if len(group) > self.DUPLICATE_PAGE_IMAGES else len(group)
                visible_count = min(len(group), max(default_visible, int(visible_counts.get(key, 0))))
                for item_index, item in enumerate(group[:visible_count]):
                    card_row, card_column = divmod(item_index, columns)
                    cards_to_render.append((cards_frame, card_row, card_column, item, item_index == 0))
                if visible_count < len(group):
                    more_row = ttk.Frame(group_frame, style="CardInner.TFrame")
                    more_row.grid(row=2, column=0, sticky="w", pady=(4, 0))
                    step = self.DUPLICATE_PAGE_IMAGES

                    def show_more(group_key_value: int = key, count: int = visible_count, total: int = len(group), show_all: bool = False) -> None:
                        visible_counts[group_key_value] = total if show_all else min(total, count + step)
                        render_page(int(view["page"]), restore_scroll=float(canvas.yview()[0]))

                    self._button(
                        more_row,
                        f"Pokaż więcej (+{min(step, len(group) - visible_count)})",
                        show_more,
                        icon="add",
                    ).pack(side="left")
                    self._button(
                        more_row,
                        f"Pokaż wszystkie ({len(group)})",
                        lambda handler=show_more: handler(show_all=True),
                    ).pack(side="left", padx=(6, 0))
                    ttk.Label(more_row, text=f"Ukryte: {len(group) - visible_count}", style="CardMuted.TLabel").pack(side="left", padx=(10, 0))
                self._bind_mousewheel_scrolling(canvas, group_frame)

            refresh_selection_texts()
            if not cards_to_render:
                render_progress_var.set("")
                ttk.Label(
                    gallery,
                    text="Brak grup spełniających filtr." if groups else "Nie znaleziono podobnych obrazów dla wybranego progu CLIP.",
                ).grid(row=0, column=0, sticky="w", pady=8)
                return

            def render_next_card(card_index: int) -> None:
                if active_generation != view["generation"] or not gallery.winfo_exists():
                    return
                # A few cards per tick: fast enough and the window keeps responding to input.
                batch_end = min(len(cards_to_render), card_index + 3)
                for parent, card_row, card_column, item, is_first in cards_to_render[card_index:batch_end]:
                    build_card(parent, card_row, card_column, item, is_first)
                if batch_end >= len(cards_to_render):
                    render_progress_var.set("")
                    canvas.configure(scrollregion=canvas.bbox("all"))
                    if restore_scroll:
                        canvas.update_idletasks()
                        canvas.yview_moveto(restore_scroll)
                    return
                render_progress_var.set(f"Przygotowywanie podglądów: {batch_end} / {len(cards_to_render)}")
                self.after(1, lambda: render_next_card(batch_end))

            render_progress_var.set(f"Przygotowywanie podglądów: 0 / {len(cards_to_render)}")
            self.after_idle(lambda: render_next_card(0))

        def build_card(parent: tk.Widget, card_row: int, card_column: int, item: dict[str, object], is_first: bool) -> None:
            image_id = int(item["image_id"])
            image_path = str(item["path"])
            card_width, card_height = self.DUPLICATE_CARD_SIZE
            is_selected = image_id in selected
            card = tk.Frame(
                parent,
                bg=Palette.SURFACE,
                width=card_width,
                height=card_height,
                highlightthickness=2,
                highlightbackground=Palette.DANGER if is_selected else Palette.BORDER,
                cursor="hand2",
            )
            card.grid(row=card_row, column=card_column, sticky="nw", padx=(0, 10), pady=(0, 10))
            card.grid_propagate(False)
            card.columnconfigure(0, weight=1)
            preview = tk.Frame(card, bg=Palette.PREVIEW_BG, width=card_width - 16, height=128)
            preview.grid(row=0, column=0, sticky="w", padx=6, pady=(6, 0))
            preview.grid_propagate(False)
            preview.columnconfigure(0, weight=1)
            preview.rowconfigure(0, weight=1)
            photo = self._thumbnail_photo(image_path, (card_width - 20, 124))
            if photo is not None:
                preview_label = tk.Label(preview, image=photo, bg=Palette.PREVIEW_BG, bd=0, cursor="hand2")
                preview_label._preview_photo = photo
            else:
                preview_label = tk.Label(preview, text="Brak podglądu", bg=Palette.PREVIEW_BG, fg=Palette.TEXT_MUTED, bd=0)
            preview_label.grid(row=0, column=0)
            name_label = tk.Label(
                card,
                text=Path(image_path).name,
                bg=Palette.SURFACE,
                fg=Palette.TEXT_SECONDARY,
                anchor="w",
                font=Fonts.body(9),
                wraplength=card_width - 20,
                justify="left",
            )
            name_label.grid(row=1, column=0, sticky="ew", padx=8, pady=(5, 0))
            info_text = f"CLIP {float(item.get('similarity') or 0.0):.4f}" + ("  ·  pierwszy w grupie" if is_first else "")
            info_label = tk.Label(card, text=info_text, bg=Palette.SURFACE, fg=Palette.TEXT_MUTED, anchor="w", font=Fonts.body(8))
            info_label.grid(row=2, column=0, sticky="ew", padx=8)
            footer = tk.Frame(card, bg=Palette.SURFACE)
            footer.grid(row=3, column=0, sticky="sew", padx=6, pady=(2, 6))
            card.rowconfigure(3, weight=1)
            variable = tk.BooleanVar(value=is_selected)
            ttk.Checkbutton(
                footer,
                text="Do usunięcia",
                variable=variable,
                style="Card.TCheckbutton",
                command=lambda value=image_id, var=variable: set_selected(value, bool(var.get())),
            ).pack(side="left")
            self._button(footer, "", lambda value=image_id: open_image(value), icon="open", style="Icon.TButton", tooltip="Otwórz zdjęcie (dwuklik na miniaturze)").pack(side="right")
            self._button(
                footer,
                "",
                lambda value=image_id, path=image_path: self._delete_checked_image_callback(
                    task_id, value, path, similarity_threshold, int(view["page"])
                ),
                icon="delete",
                style="Icon.TButton",
                tooltip="Usuń to zdjęcie z taska",
            ).pack(side="right", padx=(0, 4))
            for widget in (card, preview, preview_label, name_label, info_label):
                widget.bind("<Button-1>", lambda _event, value=image_id: toggle_selected(value))
                widget.bind("<Double-1>", lambda _event, value=image_id: (toggle_selected(value), open_image(value)))
            card_widgets.setdefault(image_id, []).append((card, variable))
            self._bind_mousewheel_scrolling(canvas, card)

        def apply_filters(_event=None) -> None:
            state["min_size"] = parse_size(min_size_var.get(), 2) or 2
            max_size = parse_size(max_size_var.get(), None) if max_size_var.get().strip() else None
            if max_size is not None and max_size < int(state["min_size"]):
                max_size = int(state["min_size"])
                max_size_var.set(str(max_size))
            state["max_size"] = max_size
            state["sort"] = sort_keys_by_label.get(sort_var.get(), "size_desc")
            rebuild(0)

        def clear_filters() -> None:
            min_size_var.set("2")
            max_size_var.set("")
            sort_var.set(sort_labels["size_desc"])
            apply_filters()

        def rebuild(page_index: int, restore_scroll: float | None = None) -> None:
            view["visible"] = filtered_groups()
            view["pages"] = build_pages(view["visible"])
            visible_image_count = sum(len(group) for _index, group in view["visible"])
            summary_var.set(
                f"Grupy podobnych obrazów: {len(view['visible'])} z {len(groups)}  ·  obrazy: {visible_image_count}  ·  próg CLIP {similarity_threshold:.2f}"
            )
            has_duplicates = any(len(group) > 1 for _index, group in view["visible"])
            select_duplicates_button.state(["!disabled"] if has_duplicates else ["disabled"])
            delete_all_button.state(["!disabled"] if has_duplicates else ["disabled"])
            render_page(page_index, restore_scroll)

        previous_button.configure(command=lambda: render_page(int(view["page"]) - 1))
        next_button.configure(command=lambda: render_page(int(view["page"]) + 1))
        apply_filter_button.configure(command=apply_filters)
        clear_filter_button.configure(command=clear_filters)
        min_spin.bind("<Return>", apply_filters)
        max_spin.bind("<Return>", apply_filters)
        sort_combo.bind("<<ComboboxSelected>>", apply_filters)
        select_duplicates_button.configure(
            command=lambda: select_images([int(item["image_id"]) for _index, group in view["visible"] for item in group[1:]])
        )
        clear_selection_button.configure(command=lambda: select_images(list(selected), False))
        delete_selected_button.configure(
            command=lambda: self._delete_selected_images_callback(task_id, sorted(selected), int(view["page"]))
            if self._delete_selected_images_callback and selected
            else None
        )
        delete_all_button.configure(
            command=lambda: self._delete_all_duplicates_callback(task_id, [group for _index, group in view["visible"]], similarity_threshold)
        )
        restore_scroll = state.pop("scroll", None)
        rebuild(int(state.get("page", initial_page)) if "page" in state else int(initial_page), restore_scroll)

    def _thumbnail_photo(self, image_path: str, size: tuple[int, int]):
        """PhotoImage of a thumbnail; decoded thumbnails are cached, so re-rendering a page is fast."""
        if Image is None or ImageTk is None or not image_path:
            return None
        cache = getattr(self, "_thumbnail_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._thumbnail_cache = cache
        key = (image_path, int(size[0]), int(size[1]))
        image = cache.get(key)
        if image is None:
            try:
                with Image.open(image_path) as source:
                    # JPEG: decode at a reduced scale right away (much faster for large photos).
                    source.draft("RGB", (size[0] * 2, size[1] * 2))
                    image = source.convert("RGB")
                    image.thumbnail(size, Image.Resampling.LANCZOS)
            except (OSError, ValueError):
                return None
            cache[key] = image
            while len(cache) > 600:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        return ImageTk.PhotoImage(image)

    def show_model_loop_results(
        self,
        workspace: dict,
        results: list[dict[str, object]],
        initial_page: int = 0,
    ) -> None:
        self.show_labels_checks_task_page(workspace)
        frame = self.content.winfo_children()[0]
        mean_error = float(results[0]["mean_error"]) if results else 0.0
        ranked_image_ids = [int(item["image_id"]) for item in results]

        ranking_bar = ttk.Frame(frame)
        ranking_bar.grid(row=3, column=0, sticky="ew", pady=(20, 8))
        ranking_bar.columnconfigure(0, weight=1)
        ttk.Label(
            ranking_bar,
            text=f"Ranking błędu predykcji | średni błąd: {mean_error:.4f}",
            style="SubHeader.TLabel",
        ).grid(row=0, column=0, sticky="w")

        gallery_wrap = ttk.Frame(frame)
        gallery_wrap.grid(row=4, column=0, sticky="nsew")
        gallery_wrap.columnconfigure(0, weight=1)
        gallery_wrap.rowconfigure(0, weight=1)
        canvas = tk.Canvas(gallery_wrap, highlightthickness=0, background=self.cget("background"))
        scrollbar = ttk.Scrollbar(gallery_wrap, orient="vertical", command=canvas.yview)
        gallery = ttk.Frame(canvas)
        gallery.columnconfigure(0, weight=1)
        gallery_window = canvas.create_window((0, 0), window=gallery, anchor="nw")
        gallery.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(gallery_window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        frame.rowconfigure(4, weight=1)
        self._bind_mousewheel_scrolling(canvas, gallery)
        if not results:
            ttk.Label(gallery, text="Brak wyników rankingu do wyświetlenia.").grid(row=0, column=0, sticky="w", pady=8)
            return

        page_size = 10
        page_count = max(1, math.ceil(len(results) / page_size))
        current_page_index = max(0, min(int(initial_page), page_count - 1))
        page_var = TrStringVar()
        previous_button = ttk.Button(ranking_bar, text="Poprzednia")
        previous_button.grid(row=0, column=1, padx=(12, 6))
        ttk.Label(ranking_bar, textvariable=page_var).grid(row=0, column=2)
        next_button = ttk.Button(ranking_bar, text="Następna")
        next_button.grid(row=0, column=3, padx=(6, 0))

        def render_page(page_index: int) -> None:
            nonlocal current_page_index
            current_page_index = max(0, min(page_index, page_count - 1))
            self._release_widget_images(gallery)
            for child in gallery.winfo_children():
                child.destroy()

            page_start = current_page_index * page_size
            page_results = results[page_start : page_start + page_size]
            for row_index, item in enumerate(page_results):
                rank = page_start + row_index + 1
                stage_two_text = "odrzucony" if item.get("excluded_from_stage_two") else "użyty"
                result_row = ttk.Frame(gallery, style="Card.TFrame", padding=10)
                result_row.grid(row=row_index, column=0, sticky="ew", pady=(0, 8))
                result_row.columnconfigure(1, weight=1)

                preview = ttk.Frame(result_row, style="Preview.TFrame", width=170, height=106)
                preview.grid(row=0, column=0, rowspan=3, sticky="w", padx=(0, 14))
                preview.grid_propagate(False)
                annotations = workspace["annotations"].get(int(item["image_id"]), [])
                self._render_annotated_preview(preview, str(item["path"]), (162, 98), "Brak podglądu", annotations)
                ttk.Label(result_row, text=f"#{rank}  {Path(str(item['path'])).name}", style="CardTitle.TLabel").grid(row=0, column=1, sticky="w")
                ttk.Label(
                    result_row,
                    text=f"Błąd: {float(item['error']):.4f} | względem średniej: {float(item['relative_error']):.2f}x",
                    style="CardBody.TLabel",
                ).grid(row=1, column=1, sticky="w", pady=(5, 0))
                ttk.Label(
                    result_row,
                    text=(
                        f"Etap 2: {stage_two_text} | etykiety: {len(annotations)} | "
                        f"referencje: {int(item.get('ground_truth_count', 0))} | predykcje: {int(item.get('prediction_count', 0))}"
                    ),
                    style="CardMuted.TLabel",
                ).grid(row=2, column=1, sticky="w", pady=(4, 0))
                ttk.Button(
                    result_row,
                    text="Edytuj etykiety",
                    command=lambda image_id=int(item["image_id"]), order=ranked_image_ids, page=current_page_index: self._open_checked_image_callback(
                        workspace["task"].id,
                        image_id,
                        order,
                        page,
                    ),
                ).grid(row=0, column=2, rowspan=3, sticky="e", padx=(14, 0))

            page_var.set(f"Strona {current_page_index + 1} / {page_count}")
            previous_button.state(["disabled"] if current_page_index == 0 else ["!disabled"])
            next_button.state(["disabled"] if current_page_index >= page_count - 1 else ["!disabled"])
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.yview_moveto(0.0)

        previous_button.configure(command=lambda: render_page(current_page_index - 1))
        next_button.configure(command=lambda: render_page(current_page_index + 1))
        render_page(current_page_index)

    def show_keypoint_validation_results(
        self,
        workspace: dict,
        result: dict[str, object],
        initial_page: int = 0,
    ) -> None:
        self.show_labels_checks_task_page(workspace)
        frame = self.content.winfo_children()[0]
        summary = dict(result.get("summary") or {})
        all_items = list(result.get("items") or [])
        active_image_ids = {image.id for image in workspace["images"]}
        all_items = [item for item in all_items if int(item["image_id"]) in active_image_ids]

        header = ttk.Frame(frame)
        header.grid(row=3, column=0, sticky="ew", pady=(20, 6))
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text=(
                f"Walidacja keypointów: {result.get('label_name')} | adnotacje: {summary.get('annotations_total', 0)} | "
                f"oznaczone: {summary.get('flagged_annotations', 0)} "
                f"(błędy: {summary.get('error_annotations', 0)}, ostrzeżenia: {summary.get('warning_annotations', 0)})"
            ),
            style="SubHeader.TLabel",
        ).grid(row=0, column=0, columnspan=5, sticky="w")
        details = [
            f"Oczekiwana liczba keypointów: {summary.get('expected_keypoints', '-')} | "
            f"obrazy bez tej etykiety: {summary.get('images_without_label', 0)} / {summary.get('images_total', 0)}",
            str(summary.get("ml_message") or ""),
            f"Raport CSV: {Path(str(result.get('run_path') or '')).parent.name}/{Path(str(result.get('run_path') or '')).name}",
        ]
        ttk.Label(header, text="\n".join(line for line in details if line), justify="left", wraplength=1050).grid(
            row=1, column=0, columnspan=5, sticky="w", pady=(4, 6)
        )

        only_flagged_var = tk.BooleanVar(value=self._keypoint_results_only_flagged)
        ttk.Checkbutton(header, text="Pokaż tylko oznaczone", variable=only_flagged_var).grid(row=2, column=0, sticky="w")
        ttk.Button(
            header,
            text="Otwórz folder raportu",
            command=lambda: self._open_folder(str(result.get("run_path") or "")),
        ).grid(row=2, column=1, padx=(12, 0))
        previous_button = ttk.Button(header, text="Poprzednia")
        previous_button.grid(row=2, column=2, padx=(12, 6))
        page_var = TrStringVar()
        ttk.Label(header, textvariable=page_var).grid(row=2, column=3)
        next_button = ttk.Button(header, text="Następna")
        next_button.grid(row=2, column=4, padx=(6, 0))

        gallery_wrap = ttk.Frame(frame)
        gallery_wrap.grid(row=4, column=0, sticky="nsew")
        gallery_wrap.columnconfigure(0, weight=1)
        gallery_wrap.rowconfigure(0, weight=1)
        canvas = tk.Canvas(gallery_wrap, highlightthickness=0, background=self.cget("background"))
        scrollbar = ttk.Scrollbar(gallery_wrap, orient="vertical", command=canvas.yview)
        gallery = ttk.Frame(canvas)
        gallery.columnconfigure(0, weight=1)
        gallery_window = canvas.create_window((0, 0), window=gallery, anchor="nw")
        gallery.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(gallery_window, width=event.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        frame.rowconfigure(4, weight=1)
        self._bind_mousewheel_scrolling(canvas, gallery)

        page_size = 10
        state = {"page": max(0, int(initial_page))}
        severity_texts = {"error": ("BŁĄD", "#b91c1c"), "warning": ("UWAGA", "#b45309"), "ok": ("OK", "#15803d")}

        def visible_items() -> list[dict[str, object]]:
            if only_flagged_var.get():
                return [item for item in all_items if item.get("is_flagged")]
            return all_items

        def render_page() -> None:
            items = visible_items()
            page_count = max(1, math.ceil(len(items) / page_size))
            state["page"] = max(0, min(state["page"], page_count - 1))
            ordered_image_ids = list(dict.fromkeys(int(item["image_id"]) for item in items))
            self._release_widget_images(gallery)
            for child in gallery.winfo_children():
                child.destroy()
            page_var.set(f"Strona {state['page'] + 1} / {page_count}")
            previous_button.state(["disabled"] if state["page"] == 0 else ["!disabled"])
            next_button.state(["disabled"] if state["page"] >= page_count - 1 else ["!disabled"])
            if not items:
                ttk.Label(
                    gallery,
                    text="Brak oznaczonych adnotacji - nie znaleziono problemów." if only_flagged_var.get() else "Brak adnotacji do wyświetlenia.",
                ).grid(row=0, column=0, sticky="w", pady=8)
                canvas.configure(scrollregion=canvas.bbox("all"))
                return

            page_start = state["page"] * page_size
            for row_index, item in enumerate(items[page_start : page_start + page_size]):
                ml = item.get("ml") or {}
                severity_text, severity_color = severity_texts.get(str(item.get("severity")), ("", "#475569"))
                row = ttk.Frame(gallery, style="Card.TFrame", padding=10)
                row.grid(row=row_index, column=0, sticky="ew", pady=(0, 8))
                row.columnconfigure(1, weight=1)

                preview = ttk.Frame(row, style="Preview.TFrame", width=200, height=150)
                preview.grid(row=0, column=0, rowspan=4, sticky="w", padx=(0, 14))
                preview.grid_propagate(False)
                annotations = workspace["annotations"].get(int(item["image_id"]), [])
                annotation_id = int(item["annotation_id"])
                self._render_annotated_preview(
                    preview,
                    str(item["path"]),
                    (192, 142),
                    "Brak podglądu",
                    [annotation for annotation in annotations if annotation.id == annotation_id] or annotations,
                    highlight_keypoints={annotation_id: list(item.get("highlight_keypoints") or [])},
                    crop_to_annotation_id=annotation_id,
                )

                title = f"#{item.get('position')}  {Path(str(item['path'])).name}"
                ttk.Label(row, text=title, style="CardTitle.TLabel").grid(row=0, column=1, sticky="w")
                tk.Label(
                    row,
                    text=severity_text,
                    foreground="#ffffff",
                    background=severity_color,
                    font=("Segoe UI", 8, "bold"),
                    padx=6,
                ).grid(row=0, column=2, sticky="e")

                issue_lines = [str(issue.get("message")) for issue in item.get("issues") or []]
                flags = list(item.get("ml_flags") or [])
                if flags:
                    # Composed lines are translated piece by piece (see gui.i18n).
                    issue_lines.append(tr("Ranking ML: ") + ", ".join(tr(str(flag)) for flag in flags))
                ttk.Label(
                    row,
                    text="\n".join(issue_lines) if issue_lines else "Brak problemów strukturalnych.",
                    style="CardBody.TLabel",
                    justify="left",
                    wraplength=760,
                ).grid(row=1, column=1, columnspan=2, sticky="w", pady=(5, 0))

                ml_parts: list[str] = []
                if ml:
                    ml_parts.append(tr(f"ranking #{ml.get('rank')} | wynik {float(ml.get('normalized_score') or 0.0):.3f}"))
                    if ml.get("distance_rank") is not None:
                        segment = ml.get("distance_segment")
                        segment_text = f", najgorszy odcinek {segment[0] + 1}-{segment[1] + 1}" if segment else ""
                        ml_parts.append(tr(f"odległości #{ml.get('distance_rank')}{segment_text}"))
                    if ml.get("lbp_rank") is not None:
                        keypoint_text = f", keypoint {int(ml['lbp_keypoint']) + 1}" if ml.get("lbp_keypoint") is not None else ""
                        ml_parts.append(f"LBP #{ml.get('lbp_rank')}{keypoint_text}")
                    if ml.get("outside_keypoints"):
                        ml_parts.append(tr("poza maską: ") + ", ".join(str(index + 1) for index in ml["outside_keypoints"]))
                highlighted = list(item.get("highlight_keypoints") or [])
                if highlighted:
                    ml_parts.append(tr("podejrzane keypointy: ") + ", ".join(str(index + 1) for index in highlighted))
                ttk.Label(
                    row,
                    text=" | ".join(ml_parts) if ml_parts else "Bez rankingu ML.",
                    style="CardMuted.TLabel",
                    wraplength=760,
                ).grid(row=2, column=1, columnspan=2, sticky="w", pady=(4, 0))
                ttk.Button(
                    row,
                    text="Edytuj etykiety",
                    command=lambda image_id=int(item["image_id"]), order=ordered_image_ids, page=state["page"]: self._open_checked_image_callback(
                        workspace["task"].id,
                        image_id,
                        order,
                        page,
                        "Walidacja keypointów",
                    ),
                ).grid(row=3, column=2, sticky="e", pady=(6, 0))

            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.yview_moveto(0.0)

        def change_page(step: int) -> None:
            state["page"] += step
            render_page()

        def toggle_filter() -> None:
            self._keypoint_results_only_flagged = bool(only_flagged_var.get())
            state["page"] = 0
            render_page()

        only_flagged_var.trace_add("write", lambda *_args: toggle_filter())
        previous_button.configure(command=lambda: change_page(-1))
        next_button.configure(command=lambda: change_page(1))
        render_page()

    POSITION_ISSUE_FILTERS = (
        ("all", "Wszystkie problemy"),
        ("errors", "Tylko błędy"),
        ("outside", "Poza obrazem"),
        ("degenerate", "Zdegenerowane / bez punktów"),
        ("duplicate", "Duplikaty"),
        ("position", "Nietypowe położenie"),
        ("size", "Nietypowy rozmiar"),
        ("aspect", "Nietypowe proporcje"),
    )

    POSITION_MAP_MODES = (
        ("density", "Gęstość środków"),
        ("coverage", "Pokrycie obszaru"),
    )
    POSITION_MAP_POINTS_LIMIT = 6000

    @staticmethod
    def _position_issue_matches(item: dict[str, object], issue_filter: str) -> bool:
        codes = set(item.get("issue_codes") or [])
        if issue_filter == "all":
            return True
        if issue_filter == "errors":
            return item.get("severity") == "error"
        if issue_filter == "degenerate":
            return bool({"degenerate", "no_points", "invalid_points"} & codes)
        return issue_filter in codes

    def show_label_position_results(
        self,
        workspace: dict,
        result: dict[str, object],
        initial_page: int = 0,
    ) -> None:
        self.show_labels_checks_task_page(workspace)
        frame = self.content.winfo_children()[0]
        task_id = workspace["task"].id
        summary = dict(result.get("summary") or {})
        classes = list(result.get("classes") or [])
        overall = dict(result.get("overall") or {})
        classes_by_name = {str(item.get("label_name")): item for item in classes}
        state = self._position_view_state
        state.setdefault("class", "")
        state.setdefault("issue", "all")
        state.setdefault("page", max(0, int(initial_page)))
        state.setdefault("map_mode", "density")
        state.setdefault("show_points", False)
        if state["class"] not in classes_by_name:
            state["class"] = ""

        # Items whose image was deleted or whose annotation was removed meanwhile are not shown.
        images_by_id = {image.id: image for image in workspace["images"]}
        annotations_by_id = {
            annotation.id: annotation
            for annotations in workspace["annotations"].values()
            for annotation in annotations
        }
        all_items = [
            item
            for item in list(result.get("items") or [])
            if int(item["image_id"]) in images_by_id and int(item["annotation_id"]) in annotations_by_id
        ]

        # ------------------------------------------------------------------ summary
        header = ttk.Frame(frame)
        header.grid(row=3, column=0, sticky="ew", pady=(12, 6))
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text=(
                f"Analiza położenia etykiet | adnotacje: {summary.get('annotations_analyzed', 0)} | "
                f"oznaczone: {summary.get('flagged_annotations', 0)} "
                f"(błędy: {summary.get('error_annotations', 0)}, ostrzeżenia: {summary.get('warning_annotations', 0)})"
            ),
            style="SubHeader.TLabel",
        ).grid(row=0, column=0, sticky="w")
        details = (
            f"Klasy: {summary.get('classes', 0)}  ·  obrazy z etykietami: {summary.get('images_annotated', 0)} / {summary.get('images_total', 0)}"
            f"  ·  bez geometrii (klasyfikacja): {summary.get('skipped_without_geometry', 0)}"
            f"  ·  statystyki położenia od {summary.get('min_class_samples', 8)} etykiet w klasie"
        )
        ttk.Label(header, text=details, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 0))
        self._button(
            header,
            "Analizuj ponownie",
            lambda: self._run_label_position_callback(task_id) if self._run_label_position_callback else None,
            icon="repeat",
        ).grid(row=0, column=1, rowspan=2, sticky="e")

        # ------------------------------------------------------------------ filters + paging
        filter_bar = ttk.Frame(frame, style="Panel.TFrame", padding=(12, 8))
        filter_bar.grid(row=4, column=0, sticky="ew", pady=(0, 8))
        filter_bar.columnconfigure(4, weight=1)
        all_classes_label = tr("Wszystkie klasy")
        class_values = [all_classes_label] + [str(item.get("label_name")) for item in classes]
        issue_keys: dict[str, str] = {}
        ttk.Label(filter_bar, text="Klasa:", style="PanelBody.TLabel").grid(row=0, column=0, sticky="w")
        class_var = tk.StringVar(value=state["class"] or all_classes_label)
        class_combo = ttk.Combobox(filter_bar, textvariable=class_var, values=class_values, state="readonly", width=24)
        class_combo.grid(row=0, column=1, padx=(6, 14))
        ttk.Label(filter_bar, text="Problem:", style="PanelBody.TLabel").grid(row=0, column=2, sticky="w")
        issue_var = tk.StringVar()
        issue_combo = ttk.Combobox(filter_bar, textvariable=issue_var, state="readonly", width=32)
        issue_combo.grid(row=0, column=3, padx=(6, 14))
        count_var = TrStringVar()
        ttk.Label(filter_bar, textvariable=count_var, style="PanelMuted.TLabel").grid(row=0, column=4, sticky="w")
        previous_button = self._button(filter_bar, "Poprzednia", None, icon="chevron_left")
        previous_button.grid(row=0, column=5, padx=(12, 6))
        page_var = TrStringVar()
        ttk.Label(filter_bar, textvariable=page_var, width=14, anchor="center", style="PanelBody.TLabel").grid(row=0, column=6)
        next_button = self._button(filter_bar, "Następna", None, icon="chevron_right", icon_side="right")
        next_button.grid(row=0, column=7, padx=(6, 0))

        # ------------------------------------------------------------------ body: map | list
        body = ttk.PanedWindow(frame, orient="horizontal")
        body.grid(row=5, column=0, sticky="nsew")
        frame.rowconfigure(5, weight=1)
        map_panel = ttk.Frame(body, style="Panel.TFrame", padding=(12, 10))
        list_panel = ttk.Frame(body, padding=(10, 0, 0, 0))
        body.add(map_panel, weight=2)
        body.add(list_panel, weight=3)

        sash_placed = {"done": False}

        def place_sash(event: tk.Event) -> None:
            # Once, when the pane gets its size: the split the user dragged last, else ~2:3.
            if sash_placed["done"] or event.width < 200:
                return
            sash_placed["done"] = True
            position = int(state.get("sash") or event.width * 0.42)
            body.after_idle(lambda: body.sashpos(0, max(320, min(event.width - 420, position))))

        def remember_sash(_event=None) -> None:
            try:
                state["sash"] = int(body.sashpos(0))
            except tk.TclError:
                pass

        body.bind("<Configure>", place_sash, add="+")
        body.bind("<ButtonRelease-1>", remember_sash, add="+")

        # ------------------------------------------------------------------ map panel
        map_panel.columnconfigure(0, weight=1)
        map_panel.rowconfigure(1, weight=1, minsize=200)
        map_bar = ttk.Frame(map_panel, style="PanelInner.TFrame")
        map_bar.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        map_bar.columnconfigure(1, weight=1)
        map_title_var = tk.StringVar()
        ttk.Label(map_bar, textvariable=map_title_var, style="PanelTitle.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        mode_var = tk.StringVar(value=str(state["map_mode"]))
        mode_bar = ttk.Frame(map_bar, style="PanelInner.TFrame")
        mode_bar.grid(row=1, column=0, sticky="w", pady=(4, 0))
        points_var = tk.BooleanVar(value=bool(state["show_points"]))
        points_check = ttk.Checkbutton(map_bar, text="Pokaż wszystkie etykiety", variable=points_var, style="Card.TCheckbutton")
        points_check.grid(row=1, column=1, sticky="e", pady=(4, 0))
        HoverToolTip(points_check, "Każda etykieta klasy jako punkt; kliknięcie punktu otwiera ją w edytorze.")

        def open_annotation(image_id: int, annotation_id: int) -> None:
            try:
                state["scroll"] = float(canvas.yview()[0])
            except tk.TclError:
                state["scroll"] = 0.0
            # Navigation in the editor follows the list; a label from outside it goes first.
            order = list(dict.fromkeys(int(item["image_id"]) for item in visible_items()))
            if image_id not in order:
                order.insert(0, image_id)
            self._task_pending_focus_annotation_id = annotation_id
            self._open_checked_image_callback(task_id, image_id, order, int(state["page"]), "Analiza położenia etykiet")

        position_map = PositionMap(
            map_panel,
            on_open=lambda target: open_annotation(int(target["image_id"]), int(target["annotation_id"])),
            aspect=float(summary.get("image_aspect") or 4 / 3),
            height=260,
        )
        position_map.grid(row=1, column=0, sticky="nsew")
        build_position_legend(map_panel).grid(row=2, column=0, sticky="w", pady=(6, 0))
        map_stats_var = tk.StringVar()
        map_stats_label = ttk.Label(map_panel, textvariable=map_stats_var, style="PanelMuted.TLabel", justify="left")
        map_stats_label.grid(row=3, column=0, sticky="ew", pady=(6, 8))
        map_panel.bind("<Configure>", lambda event: map_stats_label.configure(wraplength=max(200, event.width - 30)), add="+")

        tree_wrap = ttk.Frame(map_panel, style="PanelInner.TFrame")
        tree_wrap.grid(row=4, column=0, sticky="ew")
        tree_wrap.columnconfigure(0, weight=1)
        class_tree = ttk.Treeview(
            tree_wrap,
            columns=("name", "type", "count", "flagged", "edge"),
            show="headings",
            height=min(5, len(classes) + 1),
            selectmode="browse",
        )
        for column, heading, width, stretch, anchor in (
            ("name", "Klasa", 140, True, "w"),
            ("type", "Typ", 110, True, "w"),
            ("count", "Etykiety", 70, False, "center"),
            ("flagged", "Oznaczone", 84, False, "center"),
            ("edge", "Przy krawędzi", 96, False, "center"),
        ):
            class_tree.heading(column, text=heading, anchor=anchor)
            class_tree.column(column, width=width, minwidth=50, stretch=stretch, anchor=anchor)
        class_tree.grid(row=0, column=0, sticky="ew")
        if len(classes) + 1 > 5:
            tree_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=class_tree.yview)
            tree_scroll.grid(row=0, column=1, sticky="ns")
            class_tree.configure(yscrollcommand=tree_scroll.set)
        class_rows: dict[str, str] = {}
        row_by_class: dict[str, str] = {}
        all_row = class_tree.insert(
            "",
            "end",
            values=(all_classes_label, "", overall.get("count", 0), overall.get("flagged", 0), overall.get("edge_count", 0)),
        )
        class_rows[all_row], row_by_class[""] = "", all_row
        for class_summary in classes:
            name = str(class_summary.get("label_name"))
            row_id = class_tree.insert(
                "",
                "end",
                values=(
                    name,
                    tr(str(class_summary.get("label_type"))),
                    class_summary.get("count", 0),
                    class_summary.get("flagged", 0),
                    class_summary.get("edge_count", 0),
                ),
            )
            class_rows[row_id], row_by_class[name] = name, row_id

        # ------------------------------------------------------------------ list of flagged annotations
        list_panel.columnconfigure(0, weight=1)
        list_panel.rowconfigure(0, weight=1)
        canvas = tk.Canvas(list_panel, highlightthickness=0, background=Palette.APP_BG, yscrollincrement=48)
        scrollbar = ttk.Scrollbar(list_panel, orient="vertical", command=canvas.yview)
        gallery = ttk.Frame(canvas)
        gallery.columnconfigure(0, weight=1)
        gallery_window = canvas.create_window((0, 0), window=gallery, anchor="nw")
        gallery.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._bind_mousewheel_scrolling(canvas, canvas)

        page_size = 10
        preview_size = (196, 130)
        severity_texts = {"error": ("BŁĄD", "#b91c1c"), "warning": ("UWAGA", "#b45309")}
        issue_text_labels: list[ttk.Label] = []
        hovered_row: dict[str, object] = {"row": None}

        def issue_wraplength() -> int:
            return max(240, canvas.winfo_width() - preview_size[0] - 70)

        def on_list_resize(event: tk.Event) -> None:
            canvas.itemconfigure(gallery_window, width=event.width)
            wraplength = issue_wraplength()
            for label in issue_text_labels:
                if label.winfo_exists():
                    label.configure(wraplength=wraplength)

        canvas.bind("<Configure>", on_list_resize)

        def class_items() -> list[dict[str, object]]:
            if not state["class"]:
                return all_items
            return [item for item in all_items if str(item.get("label_name")) == state["class"]]

        def visible_items() -> list[dict[str, object]]:
            issue_filter = str(state["issue"])
            return [item for item in class_items() if self._position_issue_matches(item, issue_filter)]

        def refresh_issue_choices() -> None:
            # Counts within the selected class, so the filter shows where the problems are.
            items = class_items()
            labels = {
                key: f"{tr(label)} ({sum(1 for item in items if self._position_issue_matches(item, key))})"
                for key, label in self.POSITION_ISSUE_FILTERS
            }
            issue_keys.clear()
            issue_keys.update({text: key for key, text in labels.items()})
            issue_combo.configure(values=list(labels.values()))
            issue_var.set(labels.get(str(state["issue"]), labels["all"]))

        def map_points(class_name: str) -> tuple[list[dict[str, object]], int]:
            sources = [classes_by_name[class_name]] if class_name else classes
            points: list[dict[str, object]] = []
            for class_summary in sources:
                label_name = str(class_summary.get("label_name"))
                for x0, y0, x1, y1, annotation_id, image_id in class_summary.get("points") or []:
                    image = images_by_id.get(int(image_id))
                    if image is None or int(annotation_id) not in annotations_by_id:
                        continue
                    points.append(
                        {
                            "kind": "label",
                            "bbox": (x0, y0, x1, y1),
                            "annotation_id": int(annotation_id),
                            "image_id": int(image_id),
                            "title": label_name,
                            "lines": [Path(image.file_path).name],
                        }
                    )
            total = len(points)
            if total > self.POSITION_MAP_POINTS_LIMIT:
                step = total / self.POSITION_MAP_POINTS_LIMIT
                points = [points[int(index * step)] for index in range(self.POSITION_MAP_POINTS_LIMIT)]
            return points, total

        def item_marker(item: dict[str, object]) -> dict[str, object]:
            severity_text = severity_texts.get(str(item.get("severity")), ("", ""))[0]
            return {
                "kind": "error" if item.get("severity") == "error" else "warning",
                "bbox": tuple(item["bbox"]),
                "annotation_id": int(item["annotation_id"]),
                "image_id": int(item["image_id"]),
                "title": f"{tr(severity_text)}  #{item.get('position')}  {Path(str(item['path'])).name}",
                "lines": [f"{item.get('label_name')} [{tr(str(item.get('label_type')))}]"]
                + [str(issue.get("message")) for issue in list(item.get("issues") or [])[:3]],
            }

        def map_stats(class_name: str, source: dict[str, object], marker_count: int, point_count: int, point_total: int) -> str:
            lines = [
                tr(f"Etykiety: {source.get('count', 0)}  ·  oznaczone: {source.get('flagged', 0)}")
                + "  ·  "
                + tr(f"Przy krawędzi obrazu: {source.get('edge_count', 0)}")
            ]
            if class_name:
                parts = []
                center = source.get("center_median")
                if center:
                    parts.append(tr(f"Typowy środek: ({float(center[0]):.2f}, {float(center[1]):.2f})"))
                size_px = source.get("size_median_px")
                if size_px:
                    parts.append(tr(f"Mediana rozmiaru: {float(size_px[0]):.0f} x {float(size_px[1]):.0f} px"))
                if parts:
                    lines.append("  ·  ".join(parts))
                if not source.get("statistics_enabled"):
                    lines.append(tr("Za mało etykiet na statystyki klasy"))
            else:
                lines.append(tr("Wybierz klasę, aby zobaczyć jej typowy obszar."))
            on_map = tr(f"Na mapie: oznaczone {marker_count}")
            if state["show_points"]:
                on_map += ", " + tr(f"wszystkie etykiety {point_count}")
                if point_count < point_total:
                    on_map += " " + tr(f"(co {point_total / max(1, point_count):.0f}. z {point_total})")
            lines.append(on_map)
            return "\n".join(lines)

        def update_map() -> None:
            class_name = str(state["class"])
            source = classes_by_name.get(class_name, overall) if class_name else overall
            grid = source.get("density") if state["map_mode"] == "density" else source.get("heatmap")
            markers = [item_marker(item) for item in visible_items() if item.get("bbox")]
            points, point_total = map_points(class_name) if state["show_points"] else ([], 0)
            position_map.set_content(
                grid,
                points,
                markers,
                region=source.get("center_iqr") if class_name else None,
                median=source.get("center_median") if class_name else None,
                empty_text="" if source.get("valid_count") else "Brak etykiet z geometrią do analizy.",
            )
            map_title_var.set(tr(f"Mapa położeń: {class_name or all_classes_label}"))
            map_stats_var.set(map_stats(class_name, source, len(markers), len(points), point_total))

        def sync_class_tree() -> None:
            row_id = row_by_class.get(str(state["class"]))
            if row_id is not None and tuple(class_tree.selection()) != (row_id,):
                class_tree.selection_set(row_id)
                class_tree.see(row_id)

        def set_hovered_row(row: ttk.Frame | None, annotation_id: int | None) -> None:
            previous = hovered_row.get("row")
            if previous is row:
                return
            if isinstance(previous, ttk.Frame) and previous.winfo_exists():
                previous.configure(style="Card.TFrame")
            hovered_row["row"] = row
            if row is not None:
                row.configure(style="HoverCard.TFrame")
            position_map.highlight(annotation_id)

        def on_list_leave(event: tk.Event) -> None:
            widget = self.winfo_containing(event.x_root, event.y_root)
            if widget is None or not str(widget).startswith(str(list_panel)):
                set_hovered_row(None, None)

        canvas.bind("<Leave>", on_list_leave, add="+")

        def bind_row_hover(widget: tk.Misc, row: ttk.Frame, annotation_id: int) -> None:
            widget.bind("<Enter>", lambda _event: set_hovered_row(row, annotation_id), add="+")
            for child in widget.winfo_children():
                bind_row_hover(child, row, annotation_id)

        def render_page(restore_scroll: float | None = None) -> None:
            items = visible_items()
            page_count = max(1, math.ceil(len(items) / page_size))
            state["page"] = max(0, min(int(state["page"]), page_count - 1))
            hovered_row["row"] = None
            position_map.highlight(None)
            issue_text_labels.clear()
            self._release_widget_images(gallery)
            for child in gallery.winfo_children():
                child.destroy()
            page_var.set(f"Strona {int(state['page']) + 1} / {page_count}")
            count_var.set(f"Pozycje: {len(items)} z {len(all_items)}")
            previous_button.state(["disabled"] if state["page"] == 0 else ["!disabled"])
            next_button.state(["disabled"] if state["page"] >= page_count - 1 else ["!disabled"])
            if not items:
                ttk.Label(
                    gallery,
                    text="Brak etykiet spełniających filtr." if all_items else "Nie znaleziono problemów z położeniem etykiet.",
                ).grid(row=0, column=0, sticky="w", pady=8)
                canvas.configure(scrollregion=canvas.bbox("all"))
                return

            wraplength = issue_wraplength()
            page_start = int(state["page"]) * page_size
            for row_index, item in enumerate(items[page_start : page_start + page_size]):
                severity_text, severity_color = severity_texts.get(str(item.get("severity")), ("", "#475569"))
                row = ttk.Frame(gallery, style="Card.TFrame", padding=8)
                row.grid(row=row_index, column=0, sticky="ew", pady=(0, 6))
                row.columnconfigure(1, weight=1)

                preview = ttk.Frame(row, style="Preview.TFrame", width=preview_size[0] + 8, height=preview_size[1] + 8)
                preview.grid(row=0, column=0, rowspan=3, sticky="nw", padx=(0, 12))
                preview.grid_propagate(False)
                annotation = annotations_by_id.get(int(item["annotation_id"]))
                shown_annotations = [annotation] if annotation is not None else []
                if annotation is not None and "duplicate" in set(item.get("issue_codes") or []):
                    # Duplicates: both copies, so they can be compared on the thumbnail.
                    shown_annotations = [
                        other
                        for other in workspace["annotations"].get(int(item["image_id"]), [])
                        if other.label_name == annotation.label_name
                    ] or shown_annotations
                self._render_annotated_preview(preview, str(item["path"]), preview_size, "Brak podglądu", shown_annotations)
                title = f"#{item.get('position')}  {Path(str(item['path'])).name}"
                ttk.Label(row, text=title, style="CardTitle.TLabel").grid(row=0, column=1, sticky="w")
                tk.Label(
                    row,
                    text=severity_text,
                    foreground="#ffffff",
                    background=severity_color,
                    font=("Segoe UI", 8, "bold"),
                    padx=6,
                ).grid(row=0, column=2, sticky="e")
                ttk.Label(
                    row,
                    text=f"{item.get('label_name')} [{item.get('label_type')}]",
                    style="CardMuted.TLabel",
                ).grid(row=1, column=1, sticky="w", pady=(2, 0))
                ttk.Button(
                    row,
                    text="Edytuj etykiety",
                    command=lambda selected=item: open_annotation(int(selected["image_id"]), int(selected["annotation_id"])),
                ).grid(row=1, column=2, sticky="e", pady=(4, 0))
                issue_label = ttk.Label(
                    row,
                    text="\n".join(f"• {issue.get('message')}" for issue in item.get("issues") or []),
                    style="CardBody.TLabel",
                    justify="left",
                    wraplength=wraplength,
                )
                issue_label.grid(row=2, column=1, columnspan=2, sticky="nw", pady=(4, 0))
                issue_text_labels.append(issue_label)
                bind_row_hover(row, row, int(item["annotation_id"]))

            self._bind_mousewheel_scrolling(canvas, gallery)
            canvas.update_idletasks()
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.yview_moveto(restore_scroll or 0.0)

        def change_page(step: int) -> None:
            state["page"] = int(state["page"]) + step
            render_page()

        def apply_filters(_event=None) -> None:
            selected_class = class_var.get()
            state["class"] = "" if selected_class == all_classes_label else selected_class
            state["issue"] = issue_keys.get(issue_var.get(), "all")
            state["page"] = 0
            refresh_issue_choices()
            sync_class_tree()
            update_map()
            render_page()

        def on_class_tree_select(_event=None) -> None:
            selection = class_tree.selection()
            if not selection:
                return
            class_name = class_rows.get(selection[0], "")
            if class_name == state["class"]:
                return
            class_var.set(class_name or all_classes_label)
            apply_filters()

        def change_map_mode() -> None:
            state["map_mode"] = mode_var.get()
            update_map()

        def toggle_points() -> None:
            state["show_points"] = bool(points_var.get())
            update_map()

        for mode_key, mode_label in self.POSITION_MAP_MODES:
            ttk.Radiobutton(
                mode_bar,
                text=mode_label,
                value=mode_key,
                variable=mode_var,
                style="Card.TRadiobutton",
                command=change_map_mode,
            ).pack(side="left", padx=(0, 12))
        points_check.configure(command=toggle_points)
        class_tree.bind("<<TreeviewSelect>>", on_class_tree_select)
        class_combo.bind("<<ComboboxSelected>>", apply_filters)
        issue_combo.bind("<<ComboboxSelected>>", apply_filters)
        previous_button.configure(command=lambda: change_page(-1))
        next_button.configure(command=lambda: change_page(1))
        refresh_issue_choices()
        sync_class_tree()
        update_map()
        render_page(state.pop("scroll", None))

    def _open_folder(self, folder_path: str) -> None:
        if not folder_path or not Path(folder_path).exists():
            return
        try:
            if hasattr(os, "startfile"):
                os.startfile(folder_path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", folder_path])
        except OSError:
            return

    def show_info_page(self, description: str, title: str = "Info") -> None:
        is_docs = title == "Dokumentacja"
        self._set_active_nav("docs" if is_docs else "info")
        frame = self._reset_content()
        frame.rowconfigure(1, weight=1)
        self._build_page_header(
            frame,
            title,
            "Opis funkcji aplikacji" if is_docs else "Skróty klawiszowe i lokalizacje danych",
            icon="docs" if is_docs else "info",
        )
        canvas, body = self._create_scroll_area(frame, row=1)
        self._render_text_sections(body, description)
        self._bind_mousewheel_scrolling(canvas, canvas)

    def _get_card_styles(self, selected: bool) -> tuple[str, str, str, str]:
        if selected:
            return ("SelectedCard.TFrame", "SelectedCardTitle.TLabel", "SelectedCardBody.TLabel", "SelectedCardMuted.TLabel")
        return ("Card.TFrame", "CardTitle.TLabel", "CardBody.TLabel", "CardMuted.TLabel")

    def _get_preview_style(self, selected: bool) -> str:
        if selected:
            return "SelectedPreview.TFrame"
        return "Preview.TFrame"

    def _bind_card_interactions(self, widgets: list[tk.Widget], single_click, double_click) -> None:
        for widget in widgets:
            widget.bind("<Button-1>", single_click)
            widget.bind("<Double-1>", double_click)
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button):
                    continue
                self._bind_card_interactions([child], single_click, double_click)

    def _bind_mousewheel_scrolling(self, canvas: tk.Canvas, root: tk.Widget) -> None:
        root.bind("<MouseWheel>", lambda event: self._on_mousewheel_scroll(canvas, event), add="+")
        root.bind("<Button-4>", lambda event: self._on_mousewheel_scroll(canvas, event), add="+")
        root.bind("<Button-5>", lambda event: self._on_mousewheel_scroll(canvas, event), add="+")
        for child in root.winfo_children():
            self._bind_mousewheel_scrolling(canvas, child)

    def _on_mousewheel_scroll(self, canvas: tk.Canvas, event: tk.Event) -> str:
        if getattr(event, "delta", 0):
            # Touchpads and high-resolution wheels send deltas smaller than one notch (120).
            step = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        elif getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            step = 0

        if step != 0:
            scroll_region = canvas.bbox("all")
            if not scroll_region:
                return "break"

            content_height = scroll_region[3] - scroll_region[1]
            viewport_height = canvas.winfo_height()
            if content_height <= viewport_height:
                canvas.yview_moveto(0)
                return "break"

            start, end = canvas.yview()
            if (step < 0 and start <= 0.0) or (step > 0 and end >= 1.0):
                return "break"

            canvas.yview_scroll(step, "units")
        return "break"

    def _select_project_card(self, project_id: int) -> None:
        if self.selected_project_id == project_id:
            return
        self.selected_project_id = project_id
        self.show_projects_page(self._projects_page_cache)

    def _select_task_card(self, task_id: int) -> None:
        if self._project_page_project is None:
            return
        if self.selected_task_id == task_id:
            return
        self.selected_task_id = task_id
        self.show_project_page(self._project_page_project, self._project_page_tasks)

    def _submit_annotation(
        self,
        combo_value: str,
        note: str,
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        if not combo_value or not self._add_annotation_callback:
            return
        label_id = int(combo_value.split("|", maxsplit=1)[0])
        self._add_annotation_callback(label_id, note.strip(), annotation_definition)

    def _handle_task_annotation_submit(self) -> None:
        annotation_definition = self._build_task_annotation_definition()
        if self._task_editing_annotation_id is not None:
            if self._update_annotation_callback is not None and annotation_definition is not None:
                annotation_id = self._task_editing_annotation_id
                self._task_editing_annotation_id = None
                self._task_selected_annotation_id = None
                self._task_selected_draft_point_index = None
                self._task_dragging_draft_point = False
                self._task_dragging_annotation_body = False
                self._task_drag_start_canvas_point = None
                self._refresh_task_submit_button()
                self._update_annotation_callback(annotation_id, annotation_definition)
            return
        combo_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
        label_id = self._resolve_task_label_id(combo_value)
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is not None and label_template.label_type != "Klasyfikacja" and annotation_definition is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Brak geometrii do zapisania. Najpierw dodaj punkty na obrazie.")
            return
        self._submit_annotation(combo_value, "", annotation_definition)

    def _copy_task_annotation_from_previous_image(self) -> None:
        if self._copy_previous_annotation_callback is None:
            return
        combo_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
        self._copy_previous_annotation_callback(combo_value)

    def _refresh_task_submit_button(self) -> None:
        if self._task_submit_button is None:
            return
        button_text = "Zapisz etykietę (Enter/N)" if self._task_editing_annotation_id is not None else "Dodaj etykietę (Enter/N)"
        self._task_submit_button.configure(text=button_text)

    def _request_task_submit(self) -> None:
        if self._task_editing_annotation_id is not None:
            self._handle_task_annotation_submit()
            return
        if not self._task_label_values:
            return
        current_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
        current_label_id = self._resolve_task_label_id(current_value)
        if current_label_id in self._task_label_templates_by_id:
            self._task_selected_label_value = current_value
            self._handle_task_annotation_submit()
            return
        if len(self._task_label_values) == 1:
            self.task_label_var.set(self._task_label_values[0])
            self._task_selected_label_value = self._task_label_values[0]
            self._on_task_label_selected(self.task_label_var.get())
            self._handle_task_annotation_submit()
            return
        self._show_task_label_picker()

    def _show_task_label_picker(self) -> None:
        if self._task_label_picker is not None and self._task_label_picker.winfo_exists():
            self._task_label_picker.destroy()

        popup = tk.Toplevel(self)
        popup.title("Wybierz etykiete")
        popup.transient(self)
        popup.attributes("-topmost", True)
        popup.resizable(False, False)
        popup.columnconfigure(0, weight=1)
        popup.rowconfigure(0, weight=1)

        current_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
        if current_value not in self._task_label_values:
            current_value = self._task_label_values[0]
        selected_var = tk.StringVar(value=current_value)

        container = ttk.Frame(popup, padding=10)
        container.grid(sticky="nsew")
        container.columnconfigure(0, weight=1)

        ttk.Label(container, text="Wybierz etykiete do dodania").grid(row=0, column=0, sticky="w")
        selector = ttk.Combobox(container, textvariable=selected_var, values=self._task_label_values, state="readonly", width=48)
        selector.grid(row=1, column=0, sticky="ew", pady=(6, 10))

        actions = ttk.Frame(container)
        actions.grid(row=2, column=0, sticky="e")

        def _accept() -> None:
            selected_value = selected_var.get().strip()
            if not selected_value:
                return
            self.task_label_var.set(selected_value)
            self._task_selected_label_value = selected_value
            self._on_task_label_selected(selected_value)
            if popup.winfo_exists():
                popup.destroy()
            self._task_label_picker = None
            self._handle_task_annotation_submit()

        def _cancel() -> None:
            if popup.winfo_exists():
                popup.destroy()
            self._task_label_picker = None

        ttk.Button(actions, text="Anuluj", command=_cancel).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Wybierz", command=_accept).pack(side="right")

        popup.bind("<Return>", lambda _event: _accept())
        popup.bind("<Escape>", lambda _event: _cancel())

        popup.update_idletasks()
        if self._task_submit_button is not None and self._task_submit_button.winfo_exists():
            x_pos = self._task_submit_button.winfo_rootx()
            y_pos = self._task_submit_button.winfo_rooty() + self._task_submit_button.winfo_height() + 8
        else:
            x_pos = self.winfo_rootx() + max(0, (self.winfo_width() - popup.winfo_reqwidth()) // 2)
            y_pos = self.winfo_rooty() + 120
        popup.geometry(f"+{x_pos}+{y_pos}")
        popup.grab_set()
        selector.focus_set()
        self._task_label_picker = popup

    def _on_task_label_selected(self, combo_value: str) -> None:
        self._task_selected_label_value = combo_value or None
        label_id = self._resolve_task_label_id(combo_value)
        label_template = self._task_label_templates_by_id.get(label_id)
        self._task_current_draft_points = []
        self._task_editing_annotation_id = None
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._refresh_task_submit_button()
        self._render_task_annotation_overlay()
        if label_template is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Wybierz etykietę, aby annotować obraz.")
            return

        if self._task_status_var is not None:
            self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))

    def _resolve_task_label_id(self, combo_value: str) -> int | None:
        if not combo_value:
            return None
        try:
            return int(combo_value.split("|", maxsplit=1)[0])
        except (TypeError, ValueError):
            return None

    def _describe_task_label_template(self, label_template: LabelTemplate) -> str:
        template_definition = label_template.preview_definition
        if template_definition is None:
            return f"Typ: {label_template.label_type}. Ta etykieta nie ma zapisanego szkicu wzorcowego."
        points = template_definition.get("points", [])
        point_count = len(points) if isinstance(points, list) else 0
        if label_template.label_type == "Skeleton":
            declared_count = self._get_task_declared_skeleton_point_count(label_template)
            if declared_count is not None:
                point_count = declared_count
        return f"Typ: {label_template.label_type}. Zapisany wzorzec: {point_count} pkt. Uzyj go na aktualnym obrazie."

    def _get_task_declared_skeleton_point_count(self, label_template: LabelTemplate) -> int | None:
        if label_template.label_type != "Skeleton":
            return None
        template_definition = label_template.preview_definition if isinstance(label_template.preview_definition, dict) else None
        if template_definition is None:
            return None
        template_points = template_definition.get("points", [])
        if isinstance(template_points, list) and template_points:
            return len(template_points)
        raw_count = template_definition.get("point_count")
        if isinstance(raw_count, int) and raw_count > 0:
            return raw_count
        return None

    def _describe_task_draft_state(
        self,
        label_template: LabelTemplate,
        template_definition: dict[str, object] | None,
    ) -> str:
        if label_template.label_type == "Klasyfikacja":
            return "Klasyfikacja nie wymaga szkicu na obrazie."
        target_points = 0
        if isinstance(template_definition, dict):
            points = template_definition.get("points", [])
            target_points = len(points) if isinstance(points, list) else 0
        if label_template.label_type == "Skeleton":
            target_points = self._get_task_declared_skeleton_point_count(label_template) or 0
        current_points = len(self._task_current_draft_points)
        visible_points = sum(1 for point in self._task_current_draft_points if self._get_task_point_visibility(point) > 0)
        if label_template.label_type == "Bounding box":
            return "Nacisnij i przeciagnij myszka, aby narysowac bounding box na aktualnym obrazie."
        if label_template.label_type == "Point":
            return f"Kliknij punkt na aktualnym obrazie. Możesz go potem przeciągnąć lub ukryć. Postep: {current_points}/1. Widoczne: {visible_points}."
        if label_template.label_type == "Skeleton":
            return f"Klikaj kolejne punkty skeletonu. Dodane punkty możesz zaznaczyć, przeciągać i ukrywać. Postep: {current_points}/{target_points or '?'} . Widoczne: {visible_points}."
        if label_template.label_type == "Polyline":
            return f"Klikaj kolejne punkty linii. Postep: {current_points}/{target_points or 'wiele'} ."
        if label_template.label_type in {"Polygon", "Segmentacja (maska)"}:
            return f"Klikaj wierzcholki obrysu. Postep: {current_points}/{target_points or 'wiele'} ."
        return "Rysuj szkic na aktualnym obrazie zgodnie z zapisanym wzorcem."

    def _find_task_draft_point_index(self, canvas_x: float, canvas_y: float, radius: float = 10.0) -> int | None:
        if not self._task_current_draft_points:
            return None

        if self._is_task_bbox_draft_active():
            radius = max(radius, 16.0)
            corners = self._get_bbox_corner_points(self._task_current_draft_points)
            best_corner_index: int | None = None
            best_corner_distance = radius * radius
            for corner_index, corner in enumerate(corners):
                point_x, point_y = self._to_task_canvas_point(corner)
                distance = (point_x - canvas_x) ** 2 + (point_y - canvas_y) ** 2
                if distance <= best_corner_distance:
                    best_corner_distance = distance
                    best_corner_index = corner_index
            return best_corner_index

        best_index: int | None = None
        best_distance = radius * radius
        for index, point in enumerate(self._task_current_draft_points):
            if not isinstance(point, dict) or "x" not in point or "y" not in point:
                continue
            point_x, point_y = self._to_task_canvas_point(point)
            distance = (point_x - canvas_x) ** 2 + (point_y - canvas_y) ** 2
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _find_bbox_corner_annotation(self, canvas_x: float, canvas_y: float, radius: float = 16.0) -> int | None:
        """Saved bounding box with a corner closest to the point (the one being edited is skipped: its draft counts)."""
        best_id: int | None = None
        best_distance = radius * radius
        for annotation in reversed(self._task_current_annotations):
            if annotation.id == self._task_editing_annotation_id:
                continue
            if annotation.label_type != "Bounding box" or annotation.annotation_definition is None:
                continue
            points = annotation.annotation_definition.get("points", [])
            if not isinstance(points, list):
                continue
            corners = self._get_bbox_corner_points([point for point in points if isinstance(point, dict)])
            for corner in corners:
                corner_x, corner_y = self._to_task_canvas_point(corner)
                distance = (corner_x - canvas_x) ** 2 + (corner_y - canvas_y) ** 2
                if distance <= best_distance:
                    best_distance = distance
                    best_id = annotation.id
        return best_id

    def _find_annotation_target_at(self, canvas_x: float, canvas_y: float) -> int | None:
        """Saved annotation a click selects: a bounding box corner wins over the shape under the cursor."""
        corner_annotation_id = self._find_bbox_corner_annotation(canvas_x, canvas_y)
        if corner_annotation_id is not None:
            return corner_annotation_id
        annotation_id = self._find_annotation_at_canvas_point(canvas_x, canvas_y)
        return None if annotation_id == self._task_editing_annotation_id else annotation_id

    def _hit_test_active_edit(self, canvas_x: float, canvas_y: float) -> tuple[str, int | None] | None:
        """What a press on the annotation being edited grabs: ("corner"|"point", index), ("body", None) or None.

        Tested against the draft (the edited geometry), not the saved one, so resizing and moving
        can be mixed freely without leaving the edit mode.
        """
        if self._task_editing_annotation_id is None:
            return None
        draft_definition = self._build_task_annotation_definition()
        if draft_definition is None:
            return None
        if self._is_task_bbox_draft_active():
            # The middle of the box moves it even when it is small and the corner handles overlap.
            if self._is_point_in_bbox_center_area(canvas_x, canvas_y):
                return ("body", None)
            corner_index = self._find_task_draft_point_index(canvas_x, canvas_y)
            if corner_index is not None:
                return ("corner", corner_index)
        else:
            point_index = self._find_task_draft_point_index(canvas_x, canvas_y)
            if point_index is not None:
                return ("point", point_index)
        if self._is_canvas_point_on_annotation(canvas_x, canvas_y, draft_definition, str(draft_definition.get("type", ""))):
            return ("body", None)
        return None

    def _begin_active_edit_drag(self, canvas_x: float, canvas_y: float) -> bool:
        """Start dragging a corner/point or the whole edited annotation. False when the press missed it."""
        hit = self._hit_test_active_edit(canvas_x, canvas_y)
        if hit is None:
            return False
        kind, index = hit
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        if kind == "body":
            self._task_selected_draft_point_index = None
            self._task_dragging_annotation_body = True
            self._task_drag_start_canvas_point = (canvas_x, canvas_y)
            self._task_drag_origin_points = [self._clone_task_point(point) for point in self._task_current_draft_points]
            status_text = "Przesuwanie etykiety. Przeciagnij rog/punkt, aby zmienic ksztalt. Enter zapisuje zmiany."
        else:
            self._task_selected_draft_point_index = index
            self._task_dragging_annotation_body = False
            self._task_drag_start_canvas_point = None
            self._task_drag_origin_points = []
            status_text = (
                "Przeciagaj zaznaczony rog bounding boxa. Srodek etykiety ja przesuwa. Enter zapisuje zmiany."
                if kind == "corner"
                else "Przeciagaj zaznaczony punkt. Linia lub wnetrze etykiety ja przesuwa. Enter zapisuje zmiany."
            )
        self._set_task_canvas_cursor(self._cursor_for_edit_hit(hit))
        if self._task_status_var is not None:
            self._task_status_var.set(status_text)
        self._render_task_annotation_overlay()
        return True

    def _cursor_for_edit_hit(self, hit: tuple[str, int | None]) -> str:
        kind, index = hit
        if kind == "body":
            return "fleur"
        if kind == "corner":
            # Corners 0/1 are top-left/bottom-right, 2/3 top-right/bottom-left.
            return "size_nw_se" if index in (0, 1) else "size_ne_sw"
        return "hand2"

    def _default_task_canvas_cursor(self) -> str:
        return "fleur" if self._task_move_all_enabled else "crosshair"

    def _set_task_canvas_cursor(self, cursor: str) -> None:
        canvas = self._task_annotation_canvas
        if canvas is None or cursor == self._task_canvas_cursor:
            return
        try:
            canvas.configure(cursor=cursor)
        except tk.TclError:
            # size_nw_se / size_ne_sw exist only on Windows.
            cursor = "sizing"
            canvas.configure(cursor=cursor)
        self._task_canvas_cursor = cursor

    def _on_task_canvas_motion(self, event: tk.Event) -> None:
        """Hover feedback: which part of an annotation a press would grab."""
        if self._task_annotation_canvas is None or self._task_is_panning or self._task_image_render_box is None:
            return
        if self._task_move_all_enabled:
            self._set_task_canvas_cursor("fleur")
            return
        canvas_x, canvas_y = self._get_task_canvas_event_coords(event)
        hit = self._hit_test_active_edit(canvas_x, canvas_y)
        if hit is not None:
            cursor = self._cursor_for_edit_hit(hit)
        elif self._find_annotation_target_at(canvas_x, canvas_y) is not None:
            cursor = "hand2"
        else:
            cursor = "crosshair"
        self._set_task_canvas_cursor(cursor)

    def _get_task_point_visibility(self, point: dict[str, float]) -> int:
        raw_visibility = point.get("visibility", 2)
        try:
            return 0 if int(raw_visibility) <= 0 else 2
        except (TypeError, ValueError):
            return 2

    def _clone_task_point(self, point: dict[str, float], *, visibility: int | None = None) -> dict[str, float]:
        cloned_point = {
            "x": float(point["x"]),
            "y": float(point["y"]),
        }
        point_visibility = self._get_task_point_visibility(point) if visibility is None else visibility
        if point_visibility <= 0:
            cloned_point["visibility"] = 0
        return cloned_point

    def _get_task_canvas_event_coords(self, event: tk.Event) -> tuple[float, float]:
        if self._task_annotation_canvas is None:
            return float(event.x), float(event.y)
        return (
            float(self._task_annotation_canvas.canvasx(event.x)),
            float(self._task_annotation_canvas.canvasy(event.y)),
        )

    def _get_task_canvas_focus(
        self,
        viewport_x: float | None = None,
        viewport_y: float | None = None,
    ) -> tuple[float, float, float, float] | None:
        if self._task_annotation_canvas is None or self._task_image_render_box is None:
            return None

        canvas = self._task_annotation_canvas
        viewport_width = max(1.0, float(canvas.winfo_width()))
        viewport_height = max(1.0, float(canvas.winfo_height()))
        max_viewport_x = max(0.0, viewport_width - 1.0)
        max_viewport_y = max(0.0, viewport_height - 1.0)
        anchor_viewport_x = float(viewport_x) if viewport_x is not None else viewport_width / 2
        anchor_viewport_y = float(viewport_y) if viewport_y is not None else viewport_height / 2
        anchor_viewport_x = min(max_viewport_x, max(0.0, anchor_viewport_x))
        anchor_viewport_y = min(max_viewport_y, max(0.0, anchor_viewport_y))
        anchor_canvas_x = float(canvas.canvasx(anchor_viewport_x))
        anchor_canvas_y = float(canvas.canvasy(anchor_viewport_y))
        x0, y0, x1, y1 = self._task_image_render_box
        image_width = max(1.0, x1 - x0)
        image_height = max(1.0, y1 - y0)
        relative_x = (anchor_canvas_x - x0) / image_width
        relative_y = (anchor_canvas_y - y0) / image_height
        return (relative_x, relative_y, anchor_viewport_x, anchor_viewport_y)

    def _restore_task_canvas_focus(self, focus: tuple[float, float, float, float] | None) -> None:
        if self._task_annotation_canvas is None or self._task_image_render_box is None or focus is None:
            return

        canvas = self._task_annotation_canvas
        canvas.update_idletasks()
        scroll_region = canvas.cget("scrollregion")
        if not isinstance(scroll_region, str):
            return
        parts = scroll_region.split()
        if len(parts) != 4:
            return

        region_left, region_top, region_right, region_bottom = [float(value) for value in parts]
        region_width = max(1.0, region_right - region_left)
        region_height = max(1.0, region_bottom - region_top)
        viewport_width = max(1.0, float(canvas.winfo_width()))
        viewport_height = max(1.0, float(canvas.winfo_height()))
        x0, y0, x1, y1 = self._task_image_render_box
        image_width = max(1.0, x1 - x0)
        image_height = max(1.0, y1 - y0)
        target_anchor_x = x0 + focus[0] * image_width
        target_anchor_y = y0 + focus[1] * image_height
        anchor_viewport_x = min(max(0.0, viewport_width - 1.0), max(0.0, focus[2]))
        anchor_viewport_y = min(max(0.0, viewport_height - 1.0), max(0.0, focus[3]))

        current_anchor_x = float(canvas.canvasx(anchor_viewport_x))
        current_anchor_y = float(canvas.canvasy(anchor_viewport_y))
        delta_x = target_anchor_x - current_anchor_x
        delta_y = target_anchor_y - current_anchor_y

        if region_width <= viewport_width:
            canvas.xview_moveto(0)
        else:
            current_left = float(canvas.canvasx(0.0))
            target_left = current_left + delta_x
            x_fraction = (target_left - region_left) / region_width
            canvas.xview_moveto(min(1.0, max(0.0, x_fraction)))

        if region_height <= viewport_height:
            canvas.yview_moveto(0)
        else:
            current_top = float(canvas.canvasy(0.0))
            target_top = current_top + delta_y
            y_fraction = (target_top - region_top) / region_height
            canvas.yview_moveto(min(1.0, max(0.0, y_fraction)))

        # Second pass: correct residual drift caused by image-size rounding during zoom.
        for _ in range(2):
            current_anchor_x = float(canvas.canvasx(anchor_viewport_x))
            current_anchor_y = float(canvas.canvasy(anchor_viewport_y))
            error_x = target_anchor_x - current_anchor_x
            error_y = target_anchor_y - current_anchor_y
            if abs(error_x) < 0.25 and abs(error_y) < 0.25:
                break

            if region_width > viewport_width:
                current_left = float(canvas.canvasx(0.0))
                target_left = current_left + error_x
                x_fraction = (target_left - region_left) / region_width
                canvas.xview_moveto(min(1.0, max(0.0, x_fraction)))

            if region_height > viewport_height:
                current_top = float(canvas.canvasy(0.0))
                target_top = current_top + error_y
                y_fraction = (target_top - region_top) / region_height
                canvas.yview_moveto(min(1.0, max(0.0, y_fraction)))

    def _change_task_zoom(self, delta: float, focus: tuple[float, float, float, float] | None = None) -> None:
        new_zoom = min(6.0, max(1.0, round(self._task_image_zoom + delta, 2)))
        if abs(new_zoom - self._task_image_zoom) < 1e-9:
            return
        if self._task_pending_zoom_canvas_anchor is None:
            self._task_pending_canvas_focus = focus or self._get_task_canvas_focus() or self._default_task_canvas_focus()
        self._task_image_zoom = new_zoom
        if self._task_zoom_var is not None:
            self._task_zoom_var.set(f"Zoom: {round(self._task_image_zoom * 100):d}%")
        self._render_task_annotation_canvas()

    def _reset_task_zoom(self) -> None:
        self._task_pending_canvas_focus = self._default_task_canvas_focus()
        self._task_image_zoom = 1.0
        if self._task_zoom_var is not None:
            self._task_zoom_var.set("Zoom: 100%")
        self._render_task_annotation_canvas()

    def _default_task_canvas_focus(self) -> tuple[float, float, float, float]:
        canvas = self._task_annotation_canvas
        if canvas is None:
            return (0.5, 0.5, float(self.TASK_CANVAS_WIDTH) / 2, float(self.TASK_CANVAS_HEIGHT) / 2)
        canvas.update_idletasks()
        viewport_width = float(canvas.winfo_width())
        viewport_height = float(canvas.winfo_height())
        if viewport_width <= 1.0:
            viewport_width = float(self.TASK_CANVAS_WIDTH)
        if viewport_height <= 1.0:
            viewport_height = float(self.TASK_CANVAS_HEIGHT)
        return (0.5, 0.5, viewport_width / 2, viewport_height / 2)

    def _on_task_annotation_mousewheel(self, event: tk.Event) -> str:
        if self._task_annotation_canvas is None:
            return "break"
        delta = 0
        if hasattr(event, "delta") and event.delta:
            delta = 1 if event.delta > 0 else -1
        elif getattr(event, "num", None) == 4:
            delta = 1
        elif getattr(event, "num", None) == 5:
            delta = -1
        if delta == 0:
            return "break"

        pointer_x = float(event.x)
        pointer_y = float(event.y)

        viewport_width = max(1.0, float(self._task_annotation_canvas.winfo_width()))
        viewport_height = max(1.0, float(self._task_annotation_canvas.winfo_height()))
        pointer_x = min(max(0.0, viewport_width - 1.0), max(0.0, pointer_x))
        pointer_y = min(max(0.0, viewport_height - 1.0), max(0.0, pointer_y))

        if self._task_image_render_box is not None:
            x0, y0, x1, y1 = self._task_image_render_box
            anchor_canvas_x = float(self._task_annotation_canvas.canvasx(pointer_x))
            anchor_canvas_y = float(self._task_annotation_canvas.canvasy(pointer_y))
            image_width = max(1.0, float(x1 - x0))
            image_height = max(1.0, float(y1 - y0))
            local_x = min(1.0, max(0.0, (anchor_canvas_x - float(x0)) / image_width))
            local_y = min(1.0, max(0.0, (anchor_canvas_y - float(y0)) / image_height))
            self._task_pending_zoom_canvas_anchor = (local_x, local_y, pointer_x, pointer_y)

        self._change_task_zoom(0.1 if delta > 0 else -0.1)
        return "break"

    def _on_task_image_press(self, event: tk.Event) -> None:
        if self._task_is_panning:
            return
        if self._task_annotation_canvas is not None:
            self._task_annotation_canvas.focus_set()
        # The expanded tool rail lies over the image like a drawer: working on the image closes it.
        if self._task_tool_rail is not None and self._task_tool_rail.winfo_exists():
            self._task_tool_rail.collapse()

        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        canvas_x, canvas_y = self._get_task_canvas_event_coords(event)

        if self._task_move_all_enabled:
            point = self._to_task_normalized_point(canvas_x, canvas_y)
            if point is None:
                return
            self._task_move_all_start = (float(point["x"]), float(point["y"]))
            self._task_move_all_original_definitions = {
                annotation.id: deepcopy(annotation.annotation_definition)
                for annotation in self._task_current_annotations
                if annotation.annotation_definition is not None
            }
            return

        # The annotation being edited comes first: its corners/points reshape it and its body moves it,
        # tested against the edited geometry, so both can be done in any order before saving.
        if self._task_editing_annotation_id is not None:
            if self._begin_active_edit_drag(canvas_x, canvas_y):
                return
            # Press outside the edited annotation: save it, and let the same press pick another annotation.
            self._handle_task_annotation_submit()
            if self._task_editing_annotation_id is not None:
                return
            target_annotation_id = self._find_annotation_target_at(canvas_x, canvas_y)
            if target_annotation_id is not None:
                self._start_annotation_edit(target_annotation_id)
                if self._task_editing_annotation_id == target_annotation_id:
                    self._begin_active_edit_drag(canvas_x, canvas_y)
            return

        target_annotation_id = self._find_annotation_target_at(canvas_x, canvas_y)
        if target_annotation_id is not None:
            self._start_annotation_edit(target_annotation_id)
            if self._task_editing_annotation_id == target_annotation_id and not self._begin_active_edit_drag(canvas_x, canvas_y):
                self._render_task_annotation_overlay()
            return

        point_index = self._find_task_draft_point_index(canvas_x, canvas_y)
        if point_index is not None:
            self._task_selected_draft_point_index = point_index
            self._task_dragging_draft_point = False
            self._task_dragging_new_bbox = False
            self._render_task_annotation_overlay()
            return
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        if label_template is not None and label_template.label_type == "Bounding box" and self._task_editing_annotation_id is None:
            point = self._to_task_normalized_point(canvas_x, canvas_y)
            if point is None:
                return
            cloned_point = self._clone_task_point(point)
            self._task_current_draft_points = [cloned_point, self._clone_task_point(point)]
            self._task_dragging_new_bbox = True
            self._render_task_annotation_overlay()
            if self._task_status_var is not None:
                self._task_status_var.set("Przeciagaj myszka, aby okreslic przeciwlegly rog bounding boxa.")
            return
        self._on_task_image_click(event)

    def _on_task_image_click(self, event: tk.Event) -> None:
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is None:
            return

        if self._task_editing_annotation_id is not None:
            if self._task_status_var is not None:
                self._task_status_var.set("W trybie zmiany polozenia przeciagaj istniejace punkty, zamiast dodawac nowe.")
            return

        canvas_x, canvas_y = self._get_task_canvas_event_coords(event)
        point = self._to_task_normalized_point(canvas_x, canvas_y)
        if point is None:
            return
        if label_template.label_type == "Klasyfikacja":
            if self._task_status_var is not None:
                self._task_status_var.set("Klasyfikacja nie wymaga klikania na obrazie.")
            return

        template_points = []
        if label_template.preview_definition is not None:
            points = label_template.preview_definition.get("points", [])
            if isinstance(points, list):
                template_points = points

        if label_template.label_type == "Point":
            self._task_current_draft_points = [self._clone_task_point(point)]
        elif label_template.label_type == "Bounding box":
            if self._task_status_var is not None:
                self._task_status_var.set("Bounding box rysuje sie przez przeciaganie myszka na obrazie.")
            return
        else:
            expected_count = self._get_task_declared_skeleton_point_count(label_template) if label_template.label_type == "Skeleton" else None
            if expected_count is not None and len(self._task_current_draft_points) >= expected_count:
                if self._task_status_var is not None:
                    self._task_status_var.set("Skeleton ma juz komplet punktow. Uzyj cofania albo wyczysc szkic.")
                return
            self._task_current_draft_points.append(self._clone_task_point(point))

        self._render_task_annotation_overlay()
        if self._task_status_var is not None:
            self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))

        if self._is_task_annotation_complete(label_template) and label_template.label_type not in {"Point", "Skeleton"}:
            self._submit_annotation(
                self.task_label_var.get() if hasattr(self, "task_label_var") else "",
                "",
                self._build_task_annotation_definition(),
            )

    def _on_task_image_drag(self, event: tk.Event) -> None:
        if self._task_move_all_start is not None and self._task_move_all_original_definitions:
            canvas_x, canvas_y = self._get_task_canvas_event_coords(event)
            point = self._to_task_normalized_point(canvas_x, canvas_y)
            if point is None:
                return
            delta_x = float(point["x"]) - self._task_move_all_start[0]
            delta_y = float(point["y"]) - self._task_move_all_start[1]
            all_points = [
                point_item
                for definition in self._task_move_all_original_definitions.values()
                for point_item in definition.get("points", [])
                if isinstance(point_item, dict) and "x" in point_item and "y" in point_item
            ]
            if not all_points:
                return
            delta_x = min(1.0 - max(float(item["x"]) for item in all_points), max(-min(float(item["x"]) for item in all_points), delta_x))
            delta_y = min(1.0 - max(float(item["y"]) for item in all_points), max(-min(float(item["y"]) for item in all_points), delta_y))
            for annotation in self._task_current_annotations:
                original = self._task_move_all_original_definitions.get(annotation.id)
                if original is not None:
                    annotation.annotation_definition = self._shift_annotation_definition(original, delta_x, delta_y)
            self._render_task_annotation_overlay()
            return

        if self._task_dragging_annotation_body and self._task_drag_start_canvas_point is not None:
            if self._task_image_render_box is None or not self._task_drag_origin_points:
                self._task_dragging_annotation_body = False
                self._task_drag_start_canvas_point = None
                self._task_drag_origin_points = []
                return
            start_x, start_y = self._task_drag_start_canvas_point
            current_x, current_y = self._get_task_canvas_event_coords(event)
            x0, y0, x1, y1 = self._task_image_render_box
            delta_x = (current_x - start_x) / max(1.0, x1 - x0)
            delta_y = (current_y - start_y) / max(1.0, y1 - y0)
            # Clamp the offset (not each point) so the shape keeps its size at the image border.
            x_values = [float(point["x"]) for point in self._task_drag_origin_points]
            y_values = [float(point["y"]) for point in self._task_drag_origin_points]
            delta_x = min(1.0 - max(x_values), max(-min(x_values), delta_x))
            delta_y = min(1.0 - max(y_values), max(-min(y_values), delta_y))
            shifted_points: list[dict[str, float]] = []
            for point in self._task_drag_origin_points:
                shifted = self._clone_task_point(point)
                shifted["x"] = round(min(1.0, max(0.0, shifted["x"] + delta_x)), 4)
                shifted["y"] = round(min(1.0, max(0.0, shifted["y"] + delta_y)), 4)
                shifted_points.append(shifted)
            self._task_current_draft_points = shifted_points
            self._render_task_annotation_overlay()
            return

        if self._task_dragging_new_bbox:
            if len(self._task_current_draft_points) < 2:
                self._task_dragging_new_bbox = False
                return
            canvas_x, canvas_y = self._get_task_canvas_event_coords(event)
            point = self._to_task_normalized_point(canvas_x, canvas_y)
            if point is None:
                return
            first_point = self._task_current_draft_points[0]
            self._task_current_draft_points = [
                self._clone_task_point(first_point, visibility=self._get_task_point_visibility(first_point)),
                self._clone_task_point(point),
            ]
            self._render_task_annotation_overlay()
            return

        point_index = self._task_selected_draft_point_index
        if point_index is None:
            return

        canvas_x, canvas_y = self._get_task_canvas_event_coords(event)
        point = self._to_task_normalized_point(canvas_x, canvas_y)
        if point is None:
            return

        if self._is_task_bbox_draft_active() and 0 <= point_index <= 3:
            self._apply_bbox_corner_drag(point_index, point)
            self._task_dragging_draft_point = True
            self._render_task_annotation_overlay()
            return

        if point_index < 0 or point_index >= len(self._task_current_draft_points):
            self._task_selected_draft_point_index = None
            return

        current_point = self._task_current_draft_points[point_index]
        self._task_current_draft_points[point_index] = self._clone_task_point(point, visibility=self._get_task_point_visibility(current_point))
        self._task_dragging_draft_point = True
        self._render_task_annotation_overlay()

    def _on_task_image_release(self, _event: tk.Event) -> None:
        if self._task_move_all_start is not None:
            self._task_move_all_start = None
            updates = [
                (annotation.id, annotation.annotation_definition)
                for annotation in self._task_current_annotations
                if annotation.id in self._task_move_all_original_definitions and annotation.annotation_definition is not None
            ]
            self._task_move_all_original_definitions = {}
            if updates and self._update_annotations_callback is not None:
                self._update_annotations_callback(updates)
            return
        if self._task_dragging_annotation_body:
            self._task_dragging_annotation_body = False
            self._task_drag_start_canvas_point = None
            self._task_drag_origin_points = []
            self._render_task_annotation_overlay()
            return
        if self._task_dragging_new_bbox:
            self._task_dragging_new_bbox = False
            if len(self._task_current_draft_points) >= 2:
                start_point = self._task_current_draft_points[0]
                end_point = self._task_current_draft_points[1]
                if start_point["x"] == end_point["x"] and start_point["y"] == end_point["y"]:
                    self._task_current_draft_points = []
                    label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
                    label_template = self._task_label_templates_by_id.get(label_id)
                    if label_template is not None and self._task_status_var is not None:
                        self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))
                    self._render_task_annotation_overlay()
                    return
                self._render_task_annotation_overlay()
                self._submit_annotation(
                    self.task_label_var.get() if hasattr(self, "task_label_var") else "",
                    "",
                    self._build_task_annotation_definition(),
                )
            return
        if self._task_selected_draft_point_index is None:
            return
        was_dragging_draft_point = self._task_dragging_draft_point
        self._task_dragging_draft_point = False
        self._render_task_annotation_overlay()
        if was_dragging_draft_point:
            self._persist_live_keypoint_edit()

    def _undo_task_annotation_point(self) -> None:
        if not self._task_current_draft_points:
            return
        if len(self._task_current_draft_points) == 2:
            label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
            label_template = self._task_label_templates_by_id.get(label_id)
            if label_template is not None and label_template.label_type == "Bounding box":
                self._task_current_draft_points = []
                self._task_selected_draft_point_index = None
                self._task_dragging_draft_point = False
                self._task_dragging_new_bbox = False
                self._task_dragging_annotation_body = False
                self._task_drag_start_canvas_point = None
                self._render_task_annotation_overlay()
                if self._task_status_var is not None:
                    self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))
                return
        self._task_current_draft_points.pop()
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        self._render_task_annotation_overlay()
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is not None and self._task_status_var is not None:
            self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))

    def _clear_task_annotation_draft(self) -> None:
        self._task_current_draft_points = []
        self._task_editing_annotation_id = None
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        self._refresh_task_submit_button()
        self._render_task_annotation_overlay()
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is not None and self._task_status_var is not None:
            self._task_status_var.set(self._describe_task_draft_state(label_template, label_template.preview_definition))

    def _clear_current_image_annotations(self) -> None:
        self._clear_task_annotation_draft()
        if self._clear_image_annotations_callback is not None:
            self._clear_image_annotations_callback()

    def _toggle_move_all_labels(self) -> None:
        if self._task_editing_annotation_id is not None:
            self._handle_task_annotation_submit()
        self._task_move_all_enabled = not self._task_move_all_enabled
        self._task_move_all_start = None
        self._task_move_all_original_definitions = {}
        if self._task_move_all_button is not None:
            self._task_move_all_button.configure(
                text="Zakończ przesuwanie (Enter)" if self._task_move_all_enabled else "Przesuń wszystkie etykiety"
            )
            if hasattr(self._task_move_all_button, "set_active"):
                self._task_move_all_button.set_active(self._task_move_all_enabled)
        self._set_task_canvas_cursor(self._default_task_canvas_cursor())
        if self._task_status_var is not None:
            self._task_status_var.set(
                "Przeciagnij obraz, aby przesunac wszystkie etykiety jednoczesnie."
                if self._task_move_all_enabled
                else "Tryb przesuwania wszystkich etykiet zakonczony."
            )

    def _shift_annotation_definition(
        self,
        definition: dict[str, object],
        delta_x: float,
        delta_y: float,
    ) -> dict[str, object]:
        shifted = deepcopy(definition)
        points = shifted.get("points", [])
        if isinstance(points, list):
            for point in points:
                if isinstance(point, dict) and "x" in point and "y" in point:
                    point["x"] = round(float(point["x"]) + delta_x, 4)
                    point["y"] = round(float(point["y"]) + delta_y, 4)
        return shifted

    def _build_task_annotation_definition(self) -> dict[str, object] | None:
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is None or label_template.label_type == "Klasyfikacja":
            return None
        if not self._task_current_draft_points:
            return None

        payload: dict[str, object] = {
            "type": label_template.label_type,
            "points": [self._clone_task_point(point) for point in self._task_current_draft_points],
        }
        if label_template.label_type == "Skeleton":
            expected_count = self._get_task_declared_skeleton_point_count(label_template)
            if expected_count is not None:
                payload["point_count"] = expected_count
        return payload

    def _is_task_annotation_complete(self, label_template: LabelTemplate) -> bool:
        current_points = len(self._task_current_draft_points)
        if label_template.label_type == "Point":
            return current_points == 1
        if label_template.label_type == "Bounding box":
            return current_points == 2

        template_definition = label_template.preview_definition or {}
        template_points = template_definition.get("points", []) if isinstance(template_definition, dict) else []
        expected_count = len(template_points) if isinstance(template_points, list) else 0

        if label_template.label_type == "Skeleton":
            expected_count = self._get_task_declared_skeleton_point_count(label_template) or 0
            return expected_count > 0 and current_points == expected_count
        if label_template.label_type == "Polyline":
            return expected_count >= 2 and current_points >= expected_count
        if label_template.label_type in {"Polygon", "Segmentacja (maska)"}:
            return expected_count >= 3 and current_points >= expected_count
        return False

    def _to_task_normalized_point(self, canvas_x: float, canvas_y: float) -> dict[str, float] | None:
        if self._task_image_render_box is None:
            return None
        x0, y0, x1, y1 = self._task_image_render_box
        if canvas_x < x0 or canvas_x > x1 or canvas_y < y0 or canvas_y > y1:
            return None
        width = max(1.0, x1 - x0)
        height = max(1.0, y1 - y0)
        return {
            "x": round((canvas_x - x0) / width, 4),
            "y": round((canvas_y - y0) / height, 4),
        }

    def _to_task_canvas_point(self, point: dict[str, float]) -> tuple[float, float]:
        x0, y0, x1, y1 = self._task_image_render_box or (0.0, 0.0, 1.0, 1.0)
        return (x0 + point["x"] * (x1 - x0), y0 + point["y"] * (y1 - y0))

    def _is_task_bbox_draft_active(self) -> bool:
        if len(self._task_current_draft_points) < 2:
            return False
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        return label_template is not None and label_template.label_type == "Bounding box"

    def _is_point_in_bbox_center_area(self, canvas_x: float, canvas_y: float) -> bool:
        if not self._is_task_bbox_draft_active():
            return False
        corners = self._get_bbox_corner_points(self._task_current_draft_points)
        if len(corners) < 2:
            return False

        left, top = self._to_task_canvas_point(corners[0])
        right, bottom = self._to_task_canvas_point(corners[1])
        width = max(0.0, right - left)
        height = max(0.0, bottom - top)
        horizontal_inset = width * 0.2
        vertical_inset = height * 0.2
        return (
            left + horizontal_inset <= canvas_x <= right - horizontal_inset
            and top + vertical_inset <= canvas_y <= bottom - vertical_inset
        )

    def _get_bbox_corner_points(self, points: list[dict[str, float]]) -> list[dict[str, float]]:
        if len(points) < 2:
            return []
        x_values = [float(points[0].get("x", 0.0)), float(points[1].get("x", 0.0))]
        y_values = [float(points[0].get("y", 0.0)), float(points[1].get("y", 0.0))]
        left = min(x_values)
        right = max(x_values)
        top = min(y_values)
        bottom = max(y_values)
        return [
            {"x": left, "y": top},
            {"x": right, "y": bottom},
            {"x": right, "y": top},
            {"x": left, "y": bottom},
        ]

    def _apply_bbox_corner_drag(self, corner_index: int, point: dict[str, float]) -> None:
        if len(self._task_current_draft_points) < 2:
            return
        if corner_index < 0 or corner_index > 3:
            return

        first_point, second_point = self._task_current_draft_points[:2]
        left = min(float(first_point.get("x", 0.0)), float(second_point.get("x", 0.0)))
        right = max(float(first_point.get("x", 0.0)), float(second_point.get("x", 0.0)))
        top = min(float(first_point.get("y", 0.0)), float(second_point.get("y", 0.0)))
        bottom = max(float(first_point.get("y", 0.0)), float(second_point.get("y", 0.0)))

        new_x = float(point.get("x", left))
        new_y = float(point.get("y", top))
        if corner_index == 0:  # top-left
            left = new_x
            top = new_y
        elif corner_index == 1:  # bottom-right
            right = new_x
            bottom = new_y
        elif corner_index == 2:  # top-right
            right = new_x
            top = new_y
        else:  # bottom-left
            left = new_x
            bottom = new_y

        left, right = sorted((left, right))
        top, bottom = sorted((top, bottom))
        self._task_current_draft_points = [
            {"x": round(left, 4), "y": round(top, 4)},
            {"x": round(right, 4), "y": round(bottom, 4)},
        ]

    def _render_task_annotation_overlay(self) -> None:
        if self._task_annotation_canvas is None:
            return
        canvas = self._task_annotation_canvas
        canvas.delete("annotation_overlay")

        if self._task_image_render_box is None:
            return

        for annotation in reversed(self._task_current_annotations):
            if annotation.annotation_definition is None:
                continue
            if annotation.id == self._task_selected_annotation_id:
                continue
            self._draw_task_annotation_shape(
                annotation.annotation_definition,
                "#38bdf8",
                show_indexes=annotation.label_type in {"Point", "Skeleton"},
            )

        selected_annotation = self._task_annotations_by_id.get(self._task_selected_annotation_id) if self._task_selected_annotation_id is not None else None
        if selected_annotation is not None and selected_annotation.annotation_definition is not None:
            if selected_annotation.id != self._task_editing_annotation_id:
                self._draw_task_annotation_shape(
                    selected_annotation.annotation_definition,
                    "#f59e0b",
                    show_indexes=selected_annotation.label_type in {"Point", "Skeleton"},
                    show_bbox_handles=selected_annotation.label_type == "Bounding box",
                )

        draft_definition = self._build_task_annotation_definition()
        if draft_definition is not None:
            self._draw_task_annotation_shape(
                draft_definition,
                "#ef4444",
                show_indexes=True,
                selected_point_index=self._task_selected_draft_point_index,
                show_bbox_handles=draft_definition.get("type") == "Bounding box",
            )

    def _render_task_annotation_canvas(self) -> None:
        if self._task_annotation_canvas is None:
            return
        canvas = self._task_annotation_canvas
        canvas_focus = self._task_pending_canvas_focus or self._default_task_canvas_focus()
        self._task_pending_canvas_focus = None
        canvas.delete("task_message")
        self._task_image_render_box = None
        canvas.update_idletasks()
        viewport_width = float(canvas.winfo_width())
        viewport_height = float(canvas.winfo_height())
        if viewport_width <= 1.0:
            viewport_width = float(self.TASK_CANVAS_WIDTH)
        if viewport_height <= 1.0:
            viewport_height = float(self.TASK_CANVAS_HEIGHT)
        canvas.configure(scrollregion=(0, 0, viewport_width, viewport_height))

        image_path = self._task_current_image_path
        if image_path and Path(image_path).exists() and Image is not None and ImageTk is not None and ImageOps is not None:
            if self._task_source_image_path != image_path or self._task_source_image is None:
                self._close_task_source_image()
                try:
                    with Image.open(image_path) as source_image:
                        self._task_source_image = source_image.convert("RGB")
                    self._task_source_image_path = image_path
                except OSError:
                    self._task_source_image = None
                    self._task_source_image_path = None
            if self._task_source_image is None:
                canvas.create_text(
                    viewport_width / 2,
                    viewport_height / 2,
                    text="Nie udalo sie zaladowac obrazu do annotacji",
                    fill=Palette.TEXT_MUTED,
                    tags=("task_message",),
                )
                return
            target_width, target_height = self._limit_bitmap_size(
                max(1, round(viewport_width * self._task_image_zoom)),
                max(1, round(viewport_height * self._task_image_zoom)),
            )
            image = ImageOps.contain(
                self._task_source_image,
                (
                    target_width,
                    target_height,
                ),
            )
            photo = ImageTk.PhotoImage(image)
            previous_photo = self._task_image_photo
            self._task_image_photo = photo
            pending_zoom_anchor = self._task_pending_zoom_canvas_anchor
            left = viewport_width / 2
            top = viewport_height / 2
            right = left + image.width
            bottom = top + image.height
            self._task_image_render_box = (left, top, right, bottom)
            canvas.configure(
                scrollregion=(
                    0.0,
                    0.0,
                    image.width + viewport_width,
                    image.height + viewport_height,
                )
            )
            if self._task_annotation_image_item is None:
                self._task_annotation_image_item = canvas.create_image(left, top, image=photo, anchor="nw", tags=("task_image",))
            else:
                canvas.coords(self._task_annotation_image_item, left, top)
                canvas.itemconfigure(self._task_annotation_image_item, image=photo)
            canvas.tag_lower("task_image")
            self._release_tk_photo(previous_photo)
        else:
            canvas.delete("annotation_overlay")
            self._close_task_source_image()
            self._release_tk_photo(self._task_image_photo)
            self._task_image_photo = None
            if self._task_annotation_image_item is not None:
                canvas.delete(self._task_annotation_image_item)
                self._task_annotation_image_item = None
            canvas.create_text(
                viewport_width / 2,
                viewport_height / 2,
                text="Brak obrazu do annotacji",
                fill=Palette.TEXT_MUTED,
                tags=("task_message",),
            )
            return

        self._render_task_annotation_overlay()
        if self._task_pending_zoom_canvas_anchor is not None:
            local_x, local_y, pointer_x, pointer_y = self._task_pending_zoom_canvas_anchor
            self._task_pending_zoom_canvas_anchor = None
            left, top, right, bottom = self._task_image_render_box
            self._move_task_canvas_to_anchor(
                left + local_x * (right - left),
                top + local_y * (bottom - top),
                pointer_x,
                pointer_y,
            )
        elif self._task_force_center_on_next_render and self._task_image_render_box is not None:
            left, top, right, bottom = self._task_image_render_box
            self._move_task_canvas_to_anchor(
                (left + right) / 2,
                (top + bottom) / 2,
                viewport_width / 2,
                viewport_height / 2,
            )
            self._task_force_center_on_next_render = False
        else:
            self._restore_task_canvas_focus(canvas_focus)

    def _center_task_image_horizontally(self, viewport_width: float) -> None:
        if self._task_annotation_canvas is None or self._task_image_render_box is None:
            return
        canvas = self._task_annotation_canvas
        scroll_region = canvas.cget("scrollregion")
        if not isinstance(scroll_region, str):
            return
        parts = scroll_region.split()
        if len(parts) != 4:
            return

        region_left, _region_top, region_right, _region_bottom = [float(value) for value in parts]
        region_width = max(1.0, region_right - region_left)
        safe_viewport_width = max(1.0, float(viewport_width))
        if region_width <= safe_viewport_width:
            canvas.xview_moveto(0.0)
            return

        left, _top, right, _bottom = self._task_image_render_box
        image_center_x = (left + right) / 2
        target_left = image_center_x - (safe_viewport_width / 2)
        x_fraction = (target_left - region_left) / region_width
        canvas.xview_moveto(min(1.0, max(0.0, x_fraction)))

    def _on_task_canvas_configure(self, event: tk.Event) -> None:
        if self._task_annotation_canvas is None or self._task_current_image_path is None:
            return
        if int(event.width) <= 1 or int(event.height) <= 1:
            return
        if self._task_canvas_resize_after_id is not None:
            self.after_cancel(self._task_canvas_resize_after_id)
        self._task_canvas_resize_after_id = self.after(30, self._render_resized_task_canvas)

    def _render_resized_task_canvas(self) -> None:
        self._task_canvas_resize_after_id = None
        if self._task_annotation_canvas is None or not self._task_annotation_canvas.winfo_exists():
            return
        self._task_pending_canvas_focus = None
        self._task_pending_zoom_canvas_anchor = None
        self._task_force_center_on_next_render = True
        self._render_task_annotation_canvas()

    def _move_task_canvas_to_anchor(
        self,
        target_canvas_x: float,
        target_canvas_y: float,
        viewport_x: float,
        viewport_y: float,
    ) -> None:
        if self._task_annotation_canvas is None:
            return
        canvas = self._task_annotation_canvas
        canvas.update_idletasks()
        scroll_region = canvas.cget("scrollregion")
        if not isinstance(scroll_region, str):
            return
        parts = scroll_region.split()
        if len(parts) != 4:
            return

        region_left, region_top, region_right, region_bottom = [float(value) for value in parts]
        region_width = max(1.0, region_right - region_left)
        region_height = max(1.0, region_bottom - region_top)
        viewport_width = max(1.0, float(canvas.winfo_width()))
        viewport_height = max(1.0, float(canvas.winfo_height()))

        target_left = target_canvas_x - viewport_x
        target_top = target_canvas_y - viewport_y

        if region_width <= viewport_width:
            canvas.xview_moveto(0.0)
        else:
            x_fraction = (target_left - region_left) / region_width
            canvas.xview_moveto(min(1.0, max(0.0, x_fraction)))

        if region_height <= viewport_height:
            canvas.yview_moveto(0.0)
        else:
            y_fraction = (target_top - region_top) / region_height
            canvas.yview_moveto(min(1.0, max(0.0, y_fraction)))

    def _draw_task_annotation_shape(
        self,
        annotation_definition: dict[str, object],
        color: str,
        show_indexes: bool = False,
        selected_point_index: int | None = None,
        show_bbox_handles: bool = False,
    ) -> None:
        if self._task_annotation_canvas is None:
            return
        points = annotation_definition.get("points", [])
        if not isinstance(points, list) or not points:
            return
        canvas_points = [self._to_task_canvas_point(point) for point in points if isinstance(point, dict) and "x" in point and "y" in point]
        if not canvas_points:
            return
        label_type = annotation_definition.get("type")

        if label_type == "Bounding box":
            if len(canvas_points) >= 2:
                (x0, y0), (x1, y1) = canvas_points[:2]
                left, right = sorted((x0, x1))
                top, bottom = sorted((y0, y1))
                self._task_annotation_canvas.create_rectangle(
                    left,
                    top,
                    right,
                    bottom,
                    outline=color,
                    width=2,
                    tags=("annotation_overlay",),
                )
                if show_bbox_handles:
                    corners = [(left, top), (right, bottom), (right, top), (left, bottom)]
                    for corner_index, (corner_x, corner_y) in enumerate(corners):
                        radius = 11 if selected_point_index == corner_index else 8
                        outline = "#fde68a" if selected_point_index == corner_index else "#ffffff"
                        self._task_annotation_canvas.create_oval(
                            corner_x - radius,
                            corner_y - radius,
                            corner_x + radius,
                            corner_y + radius,
                            fill=color,
                            outline=outline,
                            width=3 if selected_point_index == corner_index else 2,
                            tags=("annotation_overlay",),
                        )
            else:
                x0, y0 = canvas_points[0]
                self._task_annotation_canvas.create_oval(
                    x0 - 4,
                    y0 - 4,
                    x0 + 4,
                    y0 + 4,
                    fill=color,
                    outline="",
                    tags=("annotation_overlay",),
                )
            return

        if label_type in {"Polyline", "Skeleton", "Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 2:
            flat_points = [value for point in canvas_points for value in point]
            self._task_annotation_canvas.create_line(*flat_points, fill=color, width=2, tags=("annotation_overlay",))
            if label_type in {"Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 3:
                first_x, first_y = canvas_points[0]
                last_x, last_y = canvas_points[-1]
                self._task_annotation_canvas.create_line(
                    last_x,
                    last_y,
                    first_x,
                    first_y,
                    fill=color,
                    width=2,
                    tags=("annotation_overlay",),
                )

        for index, (x_pos, y_pos) in enumerate(canvas_points, start=1):
            point = points[index - 1] if index - 1 < len(points) and isinstance(points[index - 1], dict) else {}
            is_hidden_point = self._get_task_point_visibility(point) <= 0
            radius = 6 if selected_point_index == index - 1 else 4
            outline = "#fde68a" if selected_point_index == index - 1 else ("#cbd5e1" if is_hidden_point else "#ffffff")
            self._task_annotation_canvas.create_oval(
                x_pos - radius,
                y_pos - radius,
                x_pos + radius,
                y_pos + radius,
                fill="" if is_hidden_point else color,
                outline=outline,
                width=2 if selected_point_index == index - 1 else 1,
                tags=("annotation_overlay",),
            )
            if is_hidden_point:
                self._task_annotation_canvas.create_line(
                    x_pos - radius,
                    y_pos - radius,
                    x_pos + radius,
                    y_pos + radius,
                    fill=outline,
                    width=1,
                    tags=("annotation_overlay",),
                )
                self._task_annotation_canvas.create_line(
                    x_pos - radius,
                    y_pos + radius,
                    x_pos + radius,
                    y_pos - radius,
                    fill=outline,
                    width=1,
                    tags=("annotation_overlay",),
                )
            if show_indexes or label_type == "Skeleton":
                self._task_annotation_canvas.create_text(
                    x_pos + 8,
                    y_pos - 8,
                    text=str(index),
                    fill="#ffffff",
                    anchor="w",
                    tags=("annotation_overlay",),
                )

    def _toggle_selected_task_keypoint_visibility(self) -> None:
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is None or label_template.label_type not in {"Point", "Skeleton"}:
            if self._task_status_var is not None:
                self._task_status_var.set("Ukrywanie pojedynczego keypointa jest dostepne tylko dla Point i Skeleton.")
            return

        point_index = self._task_selected_draft_point_index
        if point_index is None or point_index < 0 or point_index >= len(self._task_current_draft_points):
            if self._task_status_var is not None:
                self._task_status_var.set("Najpierw zaznacz keypoint na obrazie, a dopiero potem go ukryj lub odkryj.")
            return

        current_point = self._task_current_draft_points[point_index]
        new_visibility = 0 if self._get_task_point_visibility(current_point) > 0 else 2
        self._task_current_draft_points[point_index] = self._clone_task_point(current_point, visibility=new_visibility)
        self._render_task_annotation_overlay()
        self._persist_live_keypoint_edit()
        if self._task_status_var is not None:
            action_text = "ukryty" if new_visibility == 0 else "odkryty"
            self._task_status_var.set(f"Wybrany keypoint został {action_text}.")

    def _persist_live_keypoint_edit(self) -> None:
        if self._task_editing_annotation_id is None or self._update_annotation_callback is None:
            return
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is None or label_template.label_type not in {"Point", "Skeleton"}:
            return
        annotation_definition = self._build_task_annotation_definition()
        if annotation_definition is None:
            return
        self._update_annotation_callback(self._task_editing_annotation_id, annotation_definition)

    def _toggle_selected_annotation(self, tree: ttk.Treeview) -> None:
        if not self._toggle_annotation_callback:
            return
        selected = tree.selection()
        if not selected:
            return
        annotation_id = self.annotation_ids_by_row.get(selected[0])
        if annotation_id is not None:
            self._toggle_annotation_callback(annotation_id)

    def _on_task_annotation_tree_selected(self, tree: ttk.Treeview) -> None:
        if self._task_syncing_tree_selection:
            return
        selected = tree.selection()
        annotation_id = self.annotation_ids_by_row.get(selected[0]) if selected else None
        self._task_selected_annotation_id = annotation_id
        if annotation_id is None:
            self._render_task_annotation_overlay()
            return
        self._start_annotation_edit(annotation_id)

    def _start_selected_annotation_reposition(self) -> None:
        tree = self._task_annotations_tree
        if tree is None:
            return
        selected = tree.selection()
        if not selected:
            if self._task_status_var is not None:
                self._task_status_var.set("Najpierw wybierz zapisany label z listy po prawej stronie.")
            return

        annotation_id = self.annotation_ids_by_row.get(selected[0])
        if annotation_id is None:
            return

        self._start_annotation_edit(annotation_id)

    def _start_annotation_edit(self, annotation_id: int) -> None:
        annotation = self._task_annotations_by_id.get(annotation_id)
        if annotation is None or annotation.annotation_definition is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Wybrana annotacja nie ma zapisanej geometrii do edycji.")
            return
        if annotation.label_template_id is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Nie mozna edytowac tej annotacji bez powiazanej etykiety.")
            return

        self._task_selected_annotation_id = annotation_id
        self._select_annotation_by_id(annotation_id)

        label_value = next(
            (
                value for value in self._task_label_values if value.startswith(f"{annotation.label_template_id}|")
            ),
            None,
        )
        if label_value is None:
            label_value = next(
                (
                    f"{label.id}|{label.name} [{label.label_type}]"
                    for label in self._task_label_templates_by_id.values()
                    if label.id == annotation.label_template_id
                ),
                None,
            )
        if label_value is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Nie znaleziono etykiety powiazanej z wybrana annotacja.")
            return

        self.task_label_var.set(label_value)
        self._task_selected_label_value = label_value
        points = annotation.annotation_definition.get("points", [])
        self._task_current_draft_points = [
            self._clone_task_point(point, visibility=self._get_task_point_visibility(point))
            for point in points
            if isinstance(point, dict) and "x" in point and "y" in point
        ]
        self._task_editing_annotation_id = annotation_id
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        self._task_drag_origin_points = []
        self._refresh_task_submit_button()
        self._render_task_annotation_overlay()
        if self._task_status_var is not None:
            self._task_status_var.set(
                "Tryb edycji aktywny. Przeciagaj rogi/punkty, aby zmienic ksztalt, albo srodek, aby przesunac etykiete. "
                "Enter lub klik poza etykieta zapisuje zmiany."
            )

    def _delete_selected_annotation(self, _event: tk.Event | None = None) -> str | None:
        if not self._delete_annotation_callback:
            return None
        tree = self._task_annotations_tree
        if tree is None:
            return None
        selected = tree.selection()
        if not selected:
            return None
        annotation_id = self.annotation_ids_by_row.get(selected[0])
        if annotation_id is not None:
            self._delete_annotation_callback(annotation_id)
            return "break"
        return None

    def _open_project(self, project_id: int) -> None:
        self.selected_project_id = project_id
        if self._open_project_callback:
            self._open_project_callback(project_id)

    def _open_task(self, task_id: int) -> None:
        self.selected_task_id = task_id
        if self._open_task_callback:
            self._open_task_callback(task_id)

    def _change_image(self, step: int) -> None:
        if self._task_editing_annotation_id is not None:
            if self._task_status_var is not None:
                self._task_status_var.set("Najpierw zapisz zmienione polozenie annotacji (Enter/N) albo wyczysc szkic, a dopiero potem zmien obraz.")
            return
        if self._change_image_callback:
            combo_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
            self._change_image_callback(step, combo_value, self._build_task_annotation_definition())

    def _task_key_bindings(self) -> list[tuple[str, object]]:
        """Window-level shortcuts of the task page; bound when it opens, unbound by _reset_content."""
        bindings: list[tuple[str, object]] = [
            ("<Left>", self._pan_canvas_left),
            ("<Right>", self._pan_canvas_right),
            ("<Up>", self._pan_canvas_up),
            ("<Down>", self._pan_canvas_down),
            ("<Return>", self._shortcut_submit_annotation),
            ("<KP_Enter>", self._shortcut_submit_annotation),
            ("<Delete>", self._delete_selected_annotation),
            ("<Control-c>", self._copy_selected_annotation),
            ("<Control-C>", self._copy_selected_annotation),
            ("<Control-v>", self._paste_copied_annotation),
            ("<Control-V>", self._paste_copied_annotation),
        ]
        letter_shortcuts = {
            "a": self._go_to_previous_image,
            "d": self._go_to_next_image,
            "u": self._go_to_next_unlabeled_image,
            "y": self._go_to_previous_unlabeled_image,
            "c": self._shortcut_clear_draft,
            "v": self._shortcut_copy_previous,
            "n": self._shortcut_submit_annotation,
            "h": self._shortcut_toggle_keypoint_visibility,
            "w": self._shortcut_move_image,
            "s": self._shortcut_run_last_model,
        }
        for letter, handler in letter_shortcuts.items():
            bindings.append((f"<{letter}>", handler))
            bindings.append((f"<{letter.upper()}>", handler))
        for letter in ("w", "s"):
            bindings.append((f"<KeyRelease-{letter}>", self._on_single_shot_shortcut_release))
            bindings.append((f"<KeyRelease-{letter.upper()}>", self._on_single_shot_shortcut_release))
        return bindings

    def _bind_task_navigation_keys(self) -> None:
        for sequence, handler in self._task_key_bindings():
            self.bind(sequence, handler)

    def _accept_single_shot_shortcut(self, event: tk.Event | None) -> bool:
        """False for keyboard auto-repeat, so holding W/S does not move images / run the model again and again.

        Handles both auto-repeat styles: KeyPress only (no release until the key goes up) and
        KeyRelease+KeyPress pairs sharing one timestamp.
        """
        if event is None:
            return True
        key = str(getattr(event, "keysym", "")).lower()
        event_time = int(getattr(event, "time", 0) or 0)
        last_press_time = self._task_shortcut_press_times.get(key)
        self._task_shortcut_press_times[key] = event_time
        if key in self._task_held_shortcut_keys and last_press_time is not None and 0 <= event_time - last_press_time < 1500:
            return False
        self._task_held_shortcut_keys.add(key)
        last_release_time = self._task_shortcut_release_times.get(key)
        return last_release_time is None or abs(event_time - last_release_time) > 5

    def _on_single_shot_shortcut_release(self, event: tk.Event) -> None:
        key = str(getattr(event, "keysym", "")).lower()
        self._task_held_shortcut_keys.discard(key)
        self._task_shortcut_release_times[key] = int(getattr(event, "time", 0) or 0)

    def _shortcut_move_image(self, event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        if not self._accept_single_shot_shortcut(event):
            return "break"
        if self._task_editing_annotation_id is not None:
            if self._task_status_var is not None:
                self._task_status_var.set("Najpierw zapisz zmienione polozenie annotacji albo wyczysc szkic.")
            return "break"
        if self._move_image_callback is not None:
            self._move_image_callback()
        return "break"

    def _shortcut_run_last_model(self, event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        if not self._accept_single_shot_shortcut(event):
            return "break"
        if self._run_last_model_callback is not None:
            self._run_last_model_callback()
        return "break"

    def _pan_task_canvas(self, delta_x: float = 0.0, delta_y: float = 0.0) -> str | None:
        if self._task_annotation_canvas is None:
            return None

        if abs(delta_x) > 1e-12:
            start_x, _end_x = self._task_annotation_canvas.xview()
            self._task_annotation_canvas.xview_moveto(min(1.0, max(0.0, float(start_x) + delta_x)))
        if abs(delta_y) > 1e-12:
            start_y, _end_y = self._task_annotation_canvas.yview()
            self._task_annotation_canvas.yview_moveto(min(1.0, max(0.0, float(start_y) + delta_y)))
        return "break"

    def _pan_canvas_left(self, _event: tk.Event | None = None) -> str | None:
        return self._pan_task_canvas(-0.015, 0.0)

    def _pan_canvas_right(self, _event: tk.Event | None = None) -> str | None:
        return self._pan_task_canvas(0.015, 0.0)

    def _pan_canvas_up(self, _event: tk.Event | None = None) -> str | None:
        return self._pan_task_canvas(0.0, -0.015)

    def _pan_canvas_down(self, _event: tk.Event | None = None) -> str | None:
        return self._pan_task_canvas(0.0, 0.015)

    def _shortcut_clear_draft(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        self._clear_current_image_annotations()
        return "break"

    def _shortcut_copy_previous(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        self._copy_task_annotation_from_previous_image()
        return "break"

    def _copy_selected_annotation(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None or self._task_selected_annotation_id is None:
            return None
        annotation = self._task_annotations_by_id.get(self._task_selected_annotation_id)
        if annotation is None or annotation.label_template_id is None:
            return None
        definition = annotation.annotation_definition
        if self._task_editing_annotation_id == annotation.id:
            definition = self._build_task_annotation_definition()
        self._task_annotation_clipboard = (
            annotation.label_template_id,
            annotation.note or "",
            deepcopy(definition),
        )
        if self._task_status_var is not None:
            self._task_status_var.set(f"Skopiowano etykiete '{annotation.label_name}'.")
        return "break"

    def _paste_copied_annotation(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None or self._task_annotation_clipboard is None:
            return None
        if self._task_editing_annotation_id is not None:
            self._handle_task_annotation_submit()
        label_id, note, definition = self._task_annotation_clipboard
        if label_id not in self._task_label_templates_by_id or self._add_annotation_callback is None:
            if self._task_status_var is not None:
                self._task_status_var.set("Skopiowana etykieta nie jest dostepna w tym projekcie.")
            return "break"
        self._add_annotation_callback(label_id, note, deepcopy(definition))
        return "break"

    def _shortcut_submit_annotation(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        if self._task_move_all_enabled:
            self._toggle_move_all_labels()
            return "break"
        self._request_task_submit()
        return "break"

    def _shortcut_toggle_keypoint_visibility(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        self._toggle_selected_task_keypoint_visibility()
        return "break"

    def _go_to_previous_image(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        self._change_image(-1)
        return "break"

    def _go_to_next_image(self, _event: tk.Event | None = None) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        self._change_image(1)
        return "break"

    def _go_to_next_unlabeled_image(self, _event: tk.Event | None = None) -> str | None:
        return self._go_to_unlabeled_image(self._next_unlabeled_image_callback)

    def _go_to_previous_unlabeled_image(self, _event: tk.Event | None = None) -> str | None:
        return self._go_to_unlabeled_image(self._previous_unlabeled_image_callback)

    def _go_to_unlabeled_image(self, callback) -> str | None:
        if self._task_annotation_canvas is None:
            return None
        if self._task_editing_annotation_id is not None:
            if self._task_status_var is not None:
                self._task_status_var.set("Najpierw zapisz zmienione polozenie annotacji albo wyczysc szkic.")
            return "break"
        if callback:
            combo_value = self.task_label_var.get() if hasattr(self, "task_label_var") else ""
            callback(combo_value, self._build_task_annotation_definition())
        return "break"

    def _reset_content(self, task_mode: bool = False) -> ttk.Frame:
        if self._task_canvas_resize_after_id is not None:
            self.after_cancel(self._task_canvas_resize_after_id)
            self._task_canvas_resize_after_id = None
        self._set_task_page_mode(task_mode)
        self._task_tool_rail = None
        self._release_widget_images(self.content)
        for widget in self.content.winfo_children():
            widget.destroy()
        for sequence, _handler in self._task_key_bindings():
            self.unbind(sequence)
        self._task_held_shortcut_keys.clear()
        if self._task_label_picker is not None and self._task_label_picker.winfo_exists():
            self._task_label_picker.destroy()
        self._task_label_picker = None
        self._task_label_templates_by_id = {}
        self._task_label_values = []
        self._task_current_annotations = []
        self._task_annotations_by_id = {}
        self._task_current_image_path = None
        self._task_current_draft_points = []
        self._task_selected_annotation_id = None
        self._task_editing_annotation_id = None
        self._task_selected_draft_point_index = None
        self._task_dragging_draft_point = False
        self._task_dragging_new_bbox = False
        self._task_image_render_box = None
        self._release_tk_photo(self._task_image_photo)
        self._task_image_photo = None
        self._close_task_source_image()
        self._task_annotation_image_item = None
        self._task_pending_canvas_focus = None
        self._task_pending_zoom_canvas_anchor = None
        self._task_force_center_on_next_render = False
        self._task_canvas_resize_after_id = None
        self._task_status_var = None
        self._task_template_info_var = None
        self._task_template_preview_holder = None
        self._task_annotation_canvas = None
        self._task_annotations_tree = None
        self._task_submit_button = None
        self._task_page_frame = None
        self._task_page_task_id = None
        self._task_page_project_id = None
        self._task_header_label = None
        self._task_counter_label = None
        self._task_image_name_label = None
        self._task_pan_start = None
        self._task_is_panning = False
        self._task_dragging_annotation_body = False
        self._task_drag_start_canvas_point = None
        self._task_drag_origin_points = []
        self._task_canvas_cursor = "crosshair"
        self._task_move_all_enabled = False
        self._task_move_all_start = None
        self._task_move_all_original_definitions = {}
        self._task_move_all_button = None
        self._task_tooltips = []
        self._task_move_image_button = None
        self._task_model_combo = None
        self._task_model_details_label = None
        self._task_model_buttons = {}
        self._task_model_entries = []
        frame = ttk.Frame(self.content)
        frame.grid(row=0, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        # Row 0 holds page headers; giving it weight made headers float in the middle
        # of the page. Pages mark their own expanding row (lists, galleries, canvas).
        frame.rowconfigure(0, weight=0)
        return frame

    def _on_task_pan_start(self, event: tk.Event) -> None:
        if self._task_annotation_canvas is None:
            return
        self._task_pan_start = (float(event.x), float(event.y))
        self._task_annotation_canvas.scan_mark(int(event.x), int(event.y))
        self._task_is_panning = True
        self._set_task_canvas_cursor("fleur")

    def _on_task_right_click(self, event: tk.Event) -> str | None:
        if self._cancel_keypoint_draft_on_right_click():
            return "break"
        self._on_task_pan_start(event)
        return None

    def _cancel_keypoint_draft_on_right_click(self) -> bool:
        if self._task_editing_annotation_id is not None:
            return False
        label_id = self._resolve_task_label_id(self.task_label_var.get() if hasattr(self, "task_label_var") else "")
        label_template = self._task_label_templates_by_id.get(label_id)
        if label_template is None or label_template.label_type not in {"Point", "Skeleton"}:
            return False
        if not self._task_current_draft_points:
            return False

        self._clear_task_annotation_draft()
        if self._task_status_var is not None:
            self._task_status_var.set("Anulowano dodawanie etykiety keypoint/pose prawym przyciskiem myszy.")
        return True

    def _on_task_pan_drag(self, event: tk.Event) -> None:
        if self._task_annotation_canvas is None or not self._task_is_panning:
            return
        self._task_annotation_canvas.scan_dragto(int(event.x), int(event.y), gain=1)

    def _on_task_pan_end(self, _event: tk.Event) -> None:
        self._task_is_panning = False
        self._task_pan_start = None
        self._set_task_canvas_cursor(self._default_task_canvas_cursor())

    def _select_annotation_by_id(self, annotation_id: int) -> None:
        self._task_selected_annotation_id = annotation_id
        tree = self._task_annotations_tree
        if tree is None:
            self._render_task_annotation_overlay()
            return
        for row_id, row_annotation_id in self.annotation_ids_by_row.items():
            if row_annotation_id == annotation_id:
                current_selection = tree.selection()
                if not current_selection or current_selection[0] != row_id:
                    self._task_syncing_tree_selection = True
                    tree.selection_set(row_id)
                    self._task_syncing_tree_selection = False
                tree.focus(row_id)
                tree.see(row_id)
                break
        self._render_task_annotation_overlay()

    def _label_type_short_name(self, label_type: str) -> str:
        mapping = {
            "Bounding box": "B",
            "Segmentacja (maska)": "M",
            "Skeleton": "S",
            "Polygon": "P",
            "Point": "Pt",
            "Polyline": "L",
            "Klasyfikacja": "K",
        }
        return mapping.get(label_type, "?")

    def _find_annotation_at_canvas_point(self, canvas_x: float, canvas_y: float) -> int | None:
        if self._task_image_render_box is None:
            return None

        for annotation in reversed(self._task_current_annotations):
            definition = annotation.annotation_definition
            if definition is None:
                continue
            if self._is_canvas_point_on_annotation(canvas_x, canvas_y, definition, annotation.label_type):
                return annotation.id
        return None

    def _is_canvas_point_on_annotation(
        self,
        canvas_x: float,
        canvas_y: float,
        definition: dict[str, object],
        fallback_label_type: str,
    ) -> bool:
        point_radius = 10.0
        line_radius = 8.0
        points = definition.get("points", [])
        if not isinstance(points, list) or not points:
            return False
        canvas_points = [
            self._to_task_canvas_point(point)
            for point in points
            if isinstance(point, dict) and "x" in point and "y" in point
        ]
        if not canvas_points:
            return False

        if any((point_x - canvas_x) ** 2 + (point_y - canvas_y) ** 2 <= point_radius**2 for point_x, point_y in canvas_points):
            return True

        shape_type = str(definition.get("type") or fallback_label_type)
        if shape_type == "Bounding box" and len(canvas_points) >= 2:
            (x0, y0), (x1, y1) = canvas_points[:2]
            left, right = sorted((x0, x1))
            top, bottom = sorted((y0, y1))
            return left <= canvas_x <= right and top <= canvas_y <= bottom

        if shape_type in {"Polyline", "Skeleton", "Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 2:
            if self._is_point_close_to_polyline(canvas_x, canvas_y, canvas_points, line_radius):
                return True
            if shape_type in {"Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 3:
                return self._is_point_inside_polygon(canvas_x, canvas_y, canvas_points)
        return False

    def _is_point_close_to_polyline(
        self,
        x_pos: float,
        y_pos: float,
        polyline_points: list[tuple[float, float]],
        tolerance: float,
    ) -> bool:
        if len(polyline_points) < 2:
            return False
        for index in range(len(polyline_points) - 1):
            if self._distance_point_to_segment(x_pos, y_pos, polyline_points[index], polyline_points[index + 1]) <= tolerance:
                return True
        return False

    def _distance_point_to_segment(
        self,
        x_pos: float,
        y_pos: float,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> float:
        x1, y1 = start
        x2, y2 = end
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return ((x_pos - x1) ** 2 + (y_pos - y1) ** 2) ** 0.5
        projection = ((x_pos - x1) * dx + (y_pos - y1) * dy) / (dx * dx + dy * dy)
        clamped_projection = min(1.0, max(0.0, projection))
        closest_x = x1 + clamped_projection * dx
        closest_y = y1 + clamped_projection * dy
        return ((x_pos - closest_x) ** 2 + (y_pos - closest_y) ** 2) ** 0.5

    def _is_point_inside_polygon(self, x_pos: float, y_pos: float, polygon_points: list[tuple[float, float]]) -> bool:
        inside = False
        point_count = len(polygon_points)
        if point_count < 3:
            return False
        previous_index = point_count - 1
        for current_index in range(point_count):
            x_current, y_current = polygon_points[current_index]
            x_previous, y_previous = polygon_points[previous_index]
            intersects = (y_current > y_pos) != (y_previous > y_pos)
            if intersects:
                cross_x = (x_previous - x_current) * (y_pos - y_current) / max(1e-9, (y_previous - y_current)) + x_current
                if x_pos < cross_x:
                    inside = not inside
            previous_index = current_index
        return inside

    def _render_annotated_preview(
        self,
        parent: ttk.Frame,
        image_path: str | None,
        size: tuple[int, int],
        fallback_text: str,
        annotations: list[AnnotationRecord],
        highlight_keypoints: dict[int, list[int]] | None = None,
        crop_to_annotation_id: int | None = None,
    ) -> None:
        """Draw a thumbnail with annotations.

        ``highlight_keypoints`` maps annotation id -> keypoint indices drawn with a red
        ring. ``crop_to_annotation_id`` zooms the thumbnail onto that annotation.
        """
        for child in parent.winfo_children():
            child.destroy()
        highlight_keypoints = highlight_keypoints or {}

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        background = "#0f172a"
        canvas = tk.Canvas(
            parent,
            width=size[0],
            height=size[1],
            background=background,
            borderwidth=0,
            highlightthickness=0,
        )
        canvas.grid(row=0, column=0)

        if not image_path or not Path(image_path).exists() or Image is None or ImageTk is None or ImageOps is None:
            canvas.create_text(size[0] / 2, size[1] / 2, text=fallback_text, fill="#e5e7eb", justify="center")
            return

        # Normalized crop window (x0, y0, x1, y1); the whole image unless zooming on one annotation.
        crop_box = (0.0, 0.0, 1.0, 1.0)
        if crop_to_annotation_id is not None:
            focused = next((item for item in annotations if item.id == crop_to_annotation_id), None)
            focused_points = []
            if focused is not None and isinstance(focused.annotation_definition, dict):
                for point in focused.annotation_definition.get("points", []) or []:
                    try:
                        if isinstance(point, dict) and int(point.get("visibility", 2)) > 0:
                            x_value, y_value = float(point["x"]), float(point["y"])
                            if math.isfinite(x_value) and math.isfinite(y_value):
                                focused_points.append((x_value, y_value))
                    except (KeyError, TypeError, ValueError):
                        continue
            if focused_points:
                x_values = [min(1.0, max(0.0, value)) for value, _ in focused_points]
                y_values = [min(1.0, max(0.0, value)) for _, value in focused_points]
                half = max(max(x_values) - min(x_values), max(y_values) - min(y_values)) * 0.75 + 0.04
                center_x = (min(x_values) + max(x_values)) / 2
                center_y = (min(y_values) + max(y_values)) / 2
                crop_box = (
                    max(0.0, center_x - half),
                    max(0.0, center_y - half),
                    min(1.0, center_x + half),
                    min(1.0, center_y + half),
                )

        try:
            with Image.open(image_path) as source:
                if crop_box != (0.0, 0.0, 1.0, 1.0):
                    source_width, source_height = source.size
                    source = source.crop(
                        (
                            int(crop_box[0] * source_width),
                            int(crop_box[1] * source_height),
                            max(int(crop_box[0] * source_width) + 1, int(crop_box[2] * source_width)),
                            max(int(crop_box[1] * source_height) + 1, int(crop_box[3] * source_height)),
                        )
                    )
                source.thumbnail(size, Image.Resampling.LANCZOS)
                image = source.convert("RGB")
        except OSError:
            canvas.create_text(size[0] / 2, size[1] / 2, text=fallback_text, fill="#e5e7eb", justify="center")
            return

        photo = ImageTk.PhotoImage(image)
        canvas._preview_photo = photo
        image_left = (size[0] - image.width) / 2
        image_top = (size[1] - image.height) / 2
        canvas.create_image(image_left, image_top, image=photo, anchor="nw")
        crop_width = max(1e-6, crop_box[2] - crop_box[0])
        crop_height = max(1e-6, crop_box[3] - crop_box[1])

        colors = ("#38bdf8", "#f59e0b", "#22c55e", "#f472b6", "#a78bfa")
        classification_names: list[str] = []
        for annotation_index, annotation in enumerate(annotations):
            if not annotation.is_visible:
                continue
            definition = annotation.annotation_definition
            if not isinstance(definition, dict):
                classification_names.append(annotation.label_name)
                continue
            points = definition.get("points", [])
            if not isinstance(points, list):
                continue
            canvas_points: list[tuple[float, float, dict]] = []
            highlighted_positions = set(highlight_keypoints.get(annotation.id, []))
            highlighted_canvas_points: list[tuple[float, float, int]] = []
            for point_index, point in enumerate(points):
                if not isinstance(point, dict) or "x" not in point or "y" not in point:
                    continue
                try:
                    raw_x = (float(point["x"]) - crop_box[0]) / crop_width
                    raw_y = (float(point["y"]) - crop_box[1]) / crop_height
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
                    continue
                if crop_to_annotation_id is not None and not (-0.01 <= raw_x <= 1.01 and -0.01 <= raw_y <= 1.01):
                    # Outside the zoomed window: clamping would draw it on the edge.
                    continue
                x_pos = image_left + min(1.0, max(0.0, raw_x)) * image.width
                y_pos = image_top + min(1.0, max(0.0, raw_y)) * image.height
                canvas_points.append((x_pos, y_pos, point))
                if point_index in highlighted_positions:
                    highlighted_canvas_points.append((x_pos, y_pos, point_index))
            if not canvas_points:
                continue

            color = colors[annotation_index % len(colors)]
            label_type = str(definition.get("type") or annotation.label_type)
            label_x, label_y = canvas_points[0][0], canvas_points[0][1]
            if label_type == "Bounding box" and len(canvas_points) >= 2:
                left, right = sorted((canvas_points[0][0], canvas_points[1][0]))
                top, bottom = sorted((canvas_points[0][1], canvas_points[1][1]))
                canvas.create_rectangle(left, top, right, bottom, outline=color, width=2)
                label_x, label_y = left, top
            else:
                if label_type in {"Polyline", "Skeleton", "Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 2:
                    flat_points = [value for x_pos, y_pos, _point in canvas_points for value in (x_pos, y_pos)]
                    canvas.create_line(*flat_points, fill=color, width=2)
                    if label_type in {"Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 3:
                        canvas.create_line(
                            canvas_points[-1][0],
                            canvas_points[-1][1],
                            canvas_points[0][0],
                            canvas_points[0][1],
                            fill=color,
                            width=2,
                        )
                for x_pos, y_pos, point in canvas_points:
                    hidden = int(point.get("visibility", 2)) <= 0
                    canvas.create_oval(
                        x_pos - 3,
                        y_pos - 3,
                        x_pos + 3,
                        y_pos + 3,
                        fill="" if hidden else color,
                        outline="#cbd5e1" if hidden else "#ffffff",
                    )
            canvas.create_text(
                label_x + 3,
                max(image_top + 2, label_y - 2),
                text=annotation.label_name,
                fill=color,
                anchor="sw",
                font=("Segoe UI", 7, "bold"),
            )
            for x_pos, y_pos, point_index in highlighted_canvas_points:
                canvas.create_oval(x_pos - 7, y_pos - 7, x_pos + 7, y_pos + 7, outline="#ef4444", width=2)
                canvas.create_text(
                    x_pos + 9,
                    y_pos - 9,
                    text=str(point_index + 1),
                    fill="#fecaca",
                    anchor="sw",
                    font=("Segoe UI", 8, "bold"),
                )

        if classification_names:
            canvas.create_text(
                image_left + 4,
                image_top + 4,
                text=", ".join(classification_names),
                fill="#38bdf8",
                anchor="nw",
                width=max(20, image.width - 8),
                font=("Segoe UI", 7, "bold"),
            )

    def _release_widget_images(self, root: tk.Misc) -> None:
        for child in root.winfo_children():
            self._release_widget_images(child)
        photo = getattr(root, "_preview_photo", None)
        if photo is None:
            return
        self._release_tk_photo(photo)
        root._preview_photo = None

    def _release_tk_photo(self, photo) -> None:
        if photo is None:
            return
        try:
            self.tk.call("image", "delete", str(photo))
        except tk.TclError:
            pass

    def _close_task_source_image(self) -> None:
        if self._task_source_image is not None:
            try:
                self._task_source_image.close()
            except OSError:
                pass
        self._task_source_image = None
        self._task_source_image_path = None

    def _limit_bitmap_size(self, width: int, height: int) -> tuple[int, int]:
        safe_width = max(1, int(width))
        safe_height = max(1, int(height))

        max_edge = max(1, int(self.TASK_MAX_BITMAP_EDGE))
        max_pixels = max(1, int(self.TASK_MAX_BITMAP_PIXELS))
        scale = 1.0

        longest_edge = max(safe_width, safe_height)
        if longest_edge > max_edge:
            scale = min(scale, max_edge / float(longest_edge))

        pixel_count = safe_width * safe_height
        if pixel_count > max_pixels:
            scale = min(scale, (max_pixels / float(pixel_count)) ** 0.5)

        if scale < 1.0:
            safe_width = max(1, int(round(safe_width * scale)))
            safe_height = max(1, int(round(safe_height * scale)))
        return safe_width, safe_height

    def _render_preview(self, parent: ttk.Frame, image_path: str | None, size: tuple[int, int], fallback_text: str) -> None:
        self._release_widget_images(parent)
        for child in parent.winfo_children():
            child.destroy()

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        background = ttk.Style(self).lookup(parent.cget("style"), "background") or self.cget("background")

        if image_path and Path(image_path).exists() and Image is not None and ImageTk is not None and ImageOps is not None:
            try:
                with Image.open(image_path) as source_image:
                    # JPEG: decode at a reduced scale (thumbnails of large photos load much faster).
                    source_image.draft("RGB", (size[0] * 2, size[1] * 2))
                    image = ImageOps.contain(source_image.convert("RGB"), size)
            except OSError:
                image = None
            if image is None:
                tk.Label(parent, text=fallback_text, anchor="center", justify="center", background=background, borderwidth=0).grid(
                    row=0,
                    column=0,
                )
                return
            photo = ImageTk.PhotoImage(image)
            self._image_cache = photo
            label = tk.Label(parent, image=photo, background=background, borderwidth=0, highlightthickness=0)
            label._preview_photo = photo
            label.grid(row=0, column=0)
            return

        tk.Label(parent, text=fallback_text, anchor="center", justify="center", background=background, borderwidth=0).grid(
            row=0,
            column=0,
        )