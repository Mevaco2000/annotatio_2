from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from gui.i18n import TrStringVar, tr
from model.services import AppService

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError:
    Image = None
    ImageOps = None
    ImageTk = None


def center_window_on_screen(window: tk.Toplevel) -> None:
    try:
        window.update_idletasks()
        width = max(window.winfo_reqwidth(), window.winfo_width(), 320)
        height = max(window.winfo_reqheight(), window.winfo_height(), 180)
        screen_width = window.winfo_screenwidth()
        screen_height = window.winfo_screenheight()
        pos_x = max(0, (screen_width - width) // 2)
        pos_y = max(0, (screen_height - height) // 2)
        window.geometry(f"{width}x{height}+{pos_x}+{pos_y}")
    except tk.TclError:
        return


def show_window_initially_on_top(window: tk.Toplevel) -> None:
    keep_window_on_top_while_visible(window)


def keep_window_on_top_while_visible(window: tk.Toplevel) -> None:
    try:
        center_window_on_screen(window)
        window.attributes("-topmost", True)
        window.lift()
        window.focus_force()
    except tk.TclError:
        return

    def _sync_topmost_with_state(_event=None) -> None:
        try:
            if not window.winfo_exists():
                return
            is_iconic = window.state() == "iconic"
            window.attributes("-topmost", not is_iconic)
            if not is_iconic:
                window.lift()
        except tk.TclError:
            return

    window.bind("<Map>", _sync_topmost_with_state, add="+")
    window.bind("<Unmap>", _sync_topmost_with_state, add="+")


def bind_dialog_to_parent_window(dialog: tk.Toplevel, parent: tk.Misc) -> None:
    hidden_with_parent = False

    # A binding on a toplevel also receives <Map>/<Unmap> of every widget inside it
    # (e.g. a scrollbar hidden with grid_remove); only the parent window itself counts.
    def is_parent_event(event) -> bool:
        return event is None or getattr(event, "widget", None) is parent

    def hide_with_parent(event=None) -> None:
        nonlocal hidden_with_parent
        if not is_parent_event(event):
            return
        try:
            if dialog.winfo_exists() and dialog.state() != "withdrawn":
                hidden_with_parent = True
                dialog.withdraw()
        except tk.TclError:
            return

    def restore_with_parent(event=None) -> None:
        nonlocal hidden_with_parent
        if not hidden_with_parent or not is_parent_event(event):
            return
        try:
            if dialog.winfo_exists():
                hidden_with_parent = False
                dialog.deiconify()
                dialog.lift()
        except tk.TclError:
            return

    unmap_binding = parent.bind("<Unmap>", hide_with_parent, add="+")
    map_binding = parent.bind("<Map>", restore_with_parent, add="+")

    def remove_parent_bindings(_event=None) -> None:
        try:
            if unmap_binding:
                parent.unbind("<Unmap>", unmap_binding)
            if map_binding:
                parent.unbind("<Map>", map_binding)
        except tk.TclError:
            return

    dialog.bind("<Destroy>", remove_parent_bindings, add="+")


class BaseDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, title: str) -> None:
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.grab_set()
        self.resizable(False, False)
        self.result = None
        self.columnconfigure(0, weight=1)
        bind_dialog_to_parent_window(self, parent)
        self.after_idle(self._show_on_top)

    def _show_on_top(self) -> None:
        show_window_initially_on_top(self)

    def show(self):
        self.wait_window(self)
        return self.result

    def _close(self) -> None:
        self.destroy()


class HoverToolTip:
    def __init__(self, widget: tk.Widget, text_provider) -> None:
        self.widget = widget
        self.text_provider = text_provider
        self.tip_window: tk.Toplevel | None = None
        self.widget.bind("<Enter>", self._show, add="+")
        self.widget.bind("<Leave>", self._hide, add="+")
        self.widget.bind("<ButtonPress>", self._hide, add="+")

    def _show(self, _event=None) -> None:
        text = self.text_provider() if callable(self.text_provider) else str(self.text_provider)
        if not text:
            return
        self._hide()
        x_pos = self.widget.winfo_rootx() + 18
        y_pos = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)
        self.tip_window.wm_geometry(f"+{x_pos}+{y_pos}")
        tk.Label(
            self.tip_window,
            text=text,
            justify="left",
            wraplength=460,
            background="#1e293b",
            foreground="#f8fafc",
            borderwidth=0,
            padx=10,
            pady=6,
        ).pack()

    def _hide(self, _event=None) -> None:
        if self.tip_window is not None:
            self.tip_window.destroy()
            self.tip_window = None


class ExportDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, export_formats: list[str] | None = None) -> None:
        super().__init__(parent, "Eksport datasetu")
        self.export_formats = list(export_formats or AppService.EXPORT_FORMATS)
        self.format_var = tk.StringVar(value=self.export_formats[0])
        self.destination_var = tk.StringVar()
        self.include_images_var = tk.BooleanVar(value=True)
        self.train_var = tk.IntVar(value=70)
        self.valid_var = tk.IntVar(value=20)
        self.test_var = tk.IntVar(value=10)
        self._tooltips: list[HoverToolTip] = []

        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Format eksportu").grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.format_combo = ttk.Combobox(body, textvariable=self.format_var, values=self.export_formats, state="readonly")
        self.format_combo.grid(row=0, column=1, sticky="ew", pady=(0, 8))
        info_label = tk.Label(body, text="(i)", fg="#2563eb", cursor="question_arrow")
        info_label.grid(row=0, column=2, sticky="w", padx=(8, 0), pady=(0, 8))

        self._tooltips.append(HoverToolTip(self.format_combo, self._get_selected_format_help))
        self._tooltips.append(HoverToolTip(info_label, self._get_selected_format_help))

        ttk.Label(body, text="Split train").grid(row=1, column=0, sticky="w")
        ttk.Scale(body, from_=0, to=100, variable=self.train_var, command=self._sync_split).grid(
            row=1, column=1, sticky="ew"
        )
        ttk.Label(body, textvariable=self.train_var).grid(row=1, column=2, padx=(8, 0))

        ttk.Label(body, text="Split valid").grid(row=2, column=0, sticky="w")
        ttk.Scale(body, from_=0, to=100, variable=self.valid_var, command=self._sync_split).grid(
            row=2, column=1, sticky="ew"
        )
        ttk.Label(body, textvariable=self.valid_var).grid(row=2, column=2, padx=(8, 0))

        ttk.Label(body, text="Split test").grid(row=3, column=0, sticky="w")
        ttk.Scale(body, from_=0, to=100, variable=self.test_var, command=self._sync_split).grid(
            row=3, column=1, sticky="ew"
        )
        ttk.Label(body, textvariable=self.test_var).grid(row=3, column=2, padx=(8, 0))

        ttk.Checkbutton(body, text="Kopiuj obrazy razem z etykietami", variable=self.include_images_var).grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(8, 8)
        )

        ttk.Label(body, text="Folder docelowy").grid(row=5, column=0, sticky="w", pady=(0, 8))
        ttk.Entry(body, textvariable=self.destination_var, width=36).grid(row=5, column=1, sticky="ew", pady=(0, 8))
        ttk.Button(body, text="Wybierz folder", command=self._pick_directory).grid(row=5, column=2, padx=(8, 0), pady=(0, 8))

        buttons = ttk.Frame(body)
        buttons.grid(row=6, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Eksportuj", style="Accent.TButton", command=self._save).pack(side="right")

    def _sync_split(self, _value: str) -> None:
        total = self.train_var.get() + self.valid_var.get() + self.test_var.get()
        if total == 100:
            return
        if total == 0:
            self.train_var.set(100)
            self.valid_var.set(0)
            self.test_var.set(0)
            return
        scale = 100 / total
        train = int(round(self.train_var.get() * scale))
        valid = int(round(self.valid_var.get() * scale))
        test = max(0, 100 - train - valid)
        self.train_var.set(train)
        self.valid_var.set(valid)
        self.test_var.set(test)

    def _get_selected_format_help(self) -> str:
        details = AppService.get_export_format_details(self.format_var.get())
        image_note = "Kopiowanie obrazów: wlaczone." if self.include_images_var.get() else "Kopiowanie obrazów: wylaczone."
        return f"{details['summary']}\n\nStruktura po eksporcie:\n{details['structure']}\n\n{image_note}"

    def _pick_directory(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="Wybierz folder eksportu")
        if folder:
            self.destination_var.set(folder)

    def _save(self) -> None:
        if not self.destination_var.get().strip():
            messagebox.showerror("Eksport", "Wybierz folder docelowy.", parent=self)
            return
        self.result = {
            "export_format": self.format_var.get(),
            "split": {
                "train": self.train_var.get(),
                "valid": self.valid_var.get(),
                "test": self.test_var.get(),
            },
            "include_images": self.include_images_var.get(),
            "destination_folder": self.destination_var.get().strip(),
        }
        self.destroy()


class ImportDatasetDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, import_formats: list[str] | None = None) -> None:
        super().__init__(parent, "Import datasetu")
        self.import_formats = list(import_formats or AppService.DATASET_IMPORT_FORMATS)
        default_format = self.import_formats[0] if self.import_formats else ""
        self.task_name_var = tk.StringVar()
        self.dataset_folder_var = tk.StringVar()
        self.format_var = tk.StringVar(value=default_format)
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Nazwa taska (opcjonalnie)").grid(row=0, column=0, sticky="w", pady=(0, 8))
        ttk.Entry(body, textvariable=self.task_name_var, width=36).grid(row=0, column=1, sticky="ew", pady=(0, 8))

        ttk.Label(body, text="Folder datasetu").grid(row=1, column=0, sticky="w", pady=(0, 8))
        ttk.Entry(body, textvariable=self.dataset_folder_var, width=36).grid(row=1, column=1, sticky="ew", pady=(0, 8))
        ttk.Button(body, text="Wybierz folder", command=self._pick_directory).grid(row=1, column=2, padx=(8, 0), pady=(0, 8))

        ttk.Label(body, text="Format annotacji").grid(row=2, column=0, sticky="w", pady=(0, 8))
        ttk.Combobox(body, textvariable=self.format_var, values=self.import_formats, state="readonly").grid(
            row=2,
            column=1,
            sticky="ew",
            pady=(0, 8),
        )

        buttons = ttk.Frame(body)
        buttons.grid(row=3, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Importuj", style="Accent.TButton", command=self._save).pack(side="right")

    def _pick_directory(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="Wybierz folder datasetu")
        if folder:
            self.dataset_folder_var.set(folder)
            if not self.task_name_var.get().strip():
                self.task_name_var.set(Path(folder).name)

    def _save(self) -> None:
        task_name = self.task_name_var.get().strip()
        dataset_folder = self.dataset_folder_var.get().strip()
        dataset_format = self.format_var.get().strip()

        if not dataset_folder:
            messagebox.showerror("Import datasetu", "Wybierz folder datasetu.", parent=self)
            return
        if not dataset_format:
            messagebox.showerror("Import datasetu", "Wybierz format annotacji.", parent=self)
            return

        self.result = {
            "task_name": task_name,
            "dataset_folder": dataset_folder,
            "dataset_format": dataset_format,
        }
        self.destroy()


class ImportTypeFilterDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, detected_types: list[str]) -> None:
        super().__init__(parent, "Filtr typow etykiet")
        unique_types: list[str] = []
        for label_type in detected_types:
            if label_type not in unique_types:
                unique_types.append(label_type)
        self.detected_types = unique_types
        self.type_vars: dict[str, tk.BooleanVar] = {
            label_type: tk.BooleanVar(value=True) for label_type in self.detected_types
        }
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Wykryto wiele typow etykiet. Wybierz, co importowac:").grid(
            row=0,
            column=0,
            sticky="w",
            pady=(0, 10),
        )

        checks = ttk.Frame(body)
        checks.grid(row=1, column=0, sticky="ew")
        checks.columnconfigure(0, weight=1)
        for index, label_type in enumerate(self.detected_types):
            ttk.Checkbutton(checks, text=label_type, variable=self.type_vars[label_type]).grid(
                row=index,
                column=0,
                sticky="w",
                pady=(0, 4),
            )

        buttons = ttk.Frame(body)
        buttons.grid(row=2, column=0, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Importuj", style="Accent.TButton", command=self._save).pack(side="right")

    def _save(self) -> None:
        selected_types = [label_type for label_type, flag in self.type_vars.items() if flag.get()]
        if not selected_types:
            messagebox.showwarning("Import datasetu", "Wybierz przynajmniej jeden typ etykiety.", parent=self)
            return
        self.result = {"allowed_label_types": selected_types}
        self.destroy()


class MergeProjectsDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, options: list[tuple[int, str]]) -> None:
        super().__init__(parent, "Scal projekty")
        self.options = options
        self.target_var = tk.StringVar(value=options[0][1] if options else "")
        self.delete_sources_var = tk.BooleanVar(value=False)
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Projekt docelowy").grid(row=0, column=0, sticky="w")
        self.target_combo = ttk.Combobox(
            body,
            textvariable=self.target_var,
            values=[label for _, label in self.options],
            state="readonly",
            width=42,
        )
        self.target_combo.grid(row=1, column=0, sticky="ew", pady=(4, 12))

        ttk.Label(body, text="Projekty zrodlowe do scalenia (mozesz wybrac wiele)").grid(row=2, column=0, sticky="w")
        list_wrap = ttk.Frame(body)
        list_wrap.grid(row=3, column=0, sticky="nsew", pady=(4, 0))
        list_wrap.columnconfigure(0, weight=1)
        list_wrap.rowconfigure(0, weight=1)

        self.sources_list = tk.Listbox(list_wrap, selectmode=tk.EXTENDED, height=10, exportselection=False)
        self.sources_list.grid(row=0, column=0, sticky="nsew")
        for _, label in self.options:
            self.sources_list.insert(tk.END, label)

        scrollbar = ttk.Scrollbar(list_wrap, orient="vertical", command=self.sources_list.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.sources_list.configure(yscrollcommand=scrollbar.set)

        quick_actions = ttk.Frame(body)
        quick_actions.grid(row=4, column=0, sticky="w", pady=(8, 0))
        ttk.Button(quick_actions, text="Wybierz wszystkie", command=self._select_all_sources).pack(side="left")
        ttk.Button(quick_actions, text="Wyczysc wybor", command=self._clear_sources).pack(side="left", padx=(8, 0))

        ttk.Checkbutton(
            body,
            text="Usun projekty zrodlowe po udanym scaleniu",
            variable=self.delete_sources_var,
        ).grid(row=5, column=0, sticky="w", pady=(10, 0))

        buttons = ttk.Frame(body)
        buttons.grid(row=6, column=0, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Scal", style="Accent.TButton", command=self._save).pack(side="right")

    def _select_all_sources(self) -> None:
        self.sources_list.selection_set(0, tk.END)

    def _clear_sources(self) -> None:
        self.sources_list.selection_clear(0, tk.END)

    def _save(self) -> None:
        target_label = self.target_var.get().strip()
        if not target_label:
            messagebox.showwarning("Scalanie projektow", "Wybierz projekt docelowy.", parent=self)
            return

        selected_indexes = list(self.sources_list.curselection())
        if not selected_indexes:
            messagebox.showwarning("Scalanie projektow", "Wybierz przynajmniej jeden projekt zrodlowy.", parent=self)
            return

        options_by_label = {label: item_id for item_id, label in self.options}
        target_id = options_by_label.get(target_label)
        if target_id is None:
            messagebox.showwarning("Scalanie projektow", "Nie znaleziono wybranego projektu docelowego.", parent=self)
            return

        source_ids: list[int] = []
        for index in selected_indexes:
            source_label = self.sources_list.get(index)
            source_id = options_by_label.get(source_label)
            if source_id is not None and source_id != target_id:
                source_ids.append(source_id)

        if not source_ids:
            messagebox.showwarning(
                "Scalanie projektow",
                "Lista projektow zrodlowych po odfiltrowaniu projektu docelowego jest pusta.",
                parent=self,
            )
            return

        self.result = {
            "target_id": target_id,
            "source_ids": source_ids,
            "delete_sources": bool(self.delete_sources_var.get()),
        }
        self.destroy()


class MergeTasksDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, options: list[tuple[int, str]]) -> None:
        super().__init__(parent, "Scal taski")
        self.options = options
        self.target_var = tk.StringVar(value=options[0][1] if options else "")
        self.delete_sources_var = tk.BooleanVar(value=False)
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Task docelowy").grid(row=0, column=0, sticky="w")
        self.target_combo = ttk.Combobox(
            body,
            textvariable=self.target_var,
            values=[label for _, label in self.options],
            state="readonly",
            width=42,
        )
        self.target_combo.grid(row=1, column=0, sticky="ew", pady=(4, 12))

        ttk.Label(body, text="Taski zrodlowe do scalenia (mozesz wybrac wiele)").grid(row=2, column=0, sticky="w")
        list_wrap = ttk.Frame(body)
        list_wrap.grid(row=3, column=0, sticky="nsew", pady=(4, 0))
        list_wrap.columnconfigure(0, weight=1)
        list_wrap.rowconfigure(0, weight=1)

        self.sources_list = tk.Listbox(list_wrap, selectmode=tk.EXTENDED, height=10, exportselection=False)
        self.sources_list.grid(row=0, column=0, sticky="nsew")
        for _, label in self.options:
            self.sources_list.insert(tk.END, label)

        scrollbar = ttk.Scrollbar(list_wrap, orient="vertical", command=self.sources_list.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.sources_list.configure(yscrollcommand=scrollbar.set)

        quick_actions = ttk.Frame(body)
        quick_actions.grid(row=4, column=0, sticky="w", pady=(8, 0))
        ttk.Button(quick_actions, text="Wybierz wszystkie", command=self._select_all_sources).pack(side="left")
        ttk.Button(quick_actions, text="Wyczysc wybor", command=self._clear_sources).pack(side="left", padx=(8, 0))

        ttk.Checkbutton(
            body,
            text="Usun taski zrodlowe po udanym scaleniu",
            variable=self.delete_sources_var,
        ).grid(row=5, column=0, sticky="w", pady=(10, 0))

        buttons = ttk.Frame(body)
        buttons.grid(row=6, column=0, sticky="e", pady=(12, 0))
        ttk.Button(buttons, text="Anuluj", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(buttons, text="Scal", style="Accent.TButton", command=self._save).pack(side="right")

    def _select_all_sources(self) -> None:
        self.sources_list.selection_set(0, tk.END)

    def _clear_sources(self) -> None:
        self.sources_list.selection_clear(0, tk.END)

    def _save(self) -> None:
        target_label = self.target_var.get().strip()
        if not target_label:
            messagebox.showwarning("Scalanie taskow", "Wybierz task docelowy.", parent=self)
            return

        selected_indexes = list(self.sources_list.curselection())
        if not selected_indexes:
            messagebox.showwarning("Scalanie taskow", "Wybierz przynajmniej jeden task zrodlowy.", parent=self)
            return

        options_by_label = {label: item_id for item_id, label in self.options}
        target_id = options_by_label.get(target_label)
        if target_id is None:
            messagebox.showwarning("Scalanie taskow", "Nie znaleziono wybranego taska docelowego.", parent=self)
            return

        source_ids: list[int] = []
        for index in selected_indexes:
            source_label = self.sources_list.get(index)
            source_id = options_by_label.get(source_label)
            if source_id is not None and source_id != target_id:
                source_ids.append(source_id)

        if not source_ids:
            messagebox.showwarning(
                "Scalanie taskow",
                "Lista taskow zrodlowych po odfiltrowaniu taska docelowego jest pusta.",
                parent=self,
            )
            return

        self.result = {
            "target_id": target_id,
            "source_ids": source_ids,
            "delete_sources": bool(self.delete_sources_var.get()),
        }
        self.destroy()


class SplitTaskDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, tasks, initial_task_id: int | None = None) -> None:
        super().__init__(parent, "Podziel task")
        self.tasks = list(tasks)
        self.tasks_by_label = {
            f"{task.name} | obrazy: {task.image_count}": task
            for task in self.tasks
        }
        initial_task = next((task for task in self.tasks if task.id == initial_task_id), self.tasks[0] if self.tasks else None)
        initial_label = next((label for label, task in self.tasks_by_label.items() if initial_task and task.id == initial_task.id), "")
        self.task_var = tk.StringVar(value=initial_label)
        self.part_count_var = tk.IntVar(value=2)
        self.delete_source_var = tk.BooleanVar(value=False)
        self.summary_var = TrStringVar()
        self._build()
        self._update_summary()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="Task do podziału").grid(row=0, column=0, sticky="w")
        task_combo = ttk.Combobox(
            body,
            textvariable=self.task_var,
            values=list(self.tasks_by_label),
            state="readonly",
            width=48,
        )
        task_combo.grid(row=1, column=0, sticky="ew", pady=(4, 12))
        task_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_summary())
        ttk.Label(body, text="Liczba nowych tasków").grid(row=2, column=0, sticky="w")
        part_spinbox = ttk.Spinbox(body, from_=2, to=9999, textvariable=self.part_count_var, width=10)
        part_spinbox.grid(row=3, column=0, sticky="w", pady=(4, 4))
        part_spinbox.bind("<KeyRelease>", lambda _event: self._update_summary())
        part_spinbox.bind("<<Increment>>", lambda _event: self.after_idle(self._update_summary))
        part_spinbox.bind("<<Decrement>>", lambda _event: self.after_idle(self._update_summary))
        ttk.Label(body, textvariable=self.summary_var).grid(row=4, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            body,
            text="Usuń oryginalny task po udanym podziale",
            variable=self.delete_source_var,
        ).grid(row=5, column=0, sticky="w", pady=(12, 0))
        actions = ttk.Frame(body)
        actions.grid(row=6, column=0, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Podziel", style="Accent.TButton", command=self._save).pack(side="right")

    def _update_summary(self) -> None:
        task = self.tasks_by_label.get(self.task_var.get())
        try:
            part_count = int(self.part_count_var.get())
        except (tk.TclError, ValueError):
            self.summary_var.set("Podaj poprawną liczbę części.")
            return
        if task is None or part_count < 2:
            self.summary_var.set("")
            return
        if part_count > task.image_count:
            self.summary_var.set("Liczba części jest większa od liczby obrazów.")
            return
        base_size, remaining_images = divmod(task.image_count, part_count)
        sizes = [base_size] * (part_count - 1) + [base_size + remaining_images]
        self.summary_var.set(f"Rozmiary nowych tasków: {', '.join(str(size) for size in sizes)} obrazów")

    def _save(self) -> None:
        task = self.tasks_by_label.get(self.task_var.get())
        try:
            part_count = int(self.part_count_var.get())
        except (tk.TclError, ValueError):
            part_count = 0
        if task is None or part_count < 2 or part_count > task.image_count:
            messagebox.showwarning(
                "Podział taska",
                "Wybierz task i liczbę części od 2 do liczby jego obrazów.",
                parent=self,
            )
            return
        self.result = {
            "task_id": task.id,
            "part_count": part_count,
            "delete_source": bool(self.delete_source_var.get()),
        }
        self.destroy()


class RenameLabelDialog(BaseDialog):
    """New name of a label; the list offers the other labels of the same type (choosing one merges)."""

    def __init__(self, parent: tk.Misc, label_name: str, label_type: str, existing_names: list[str], task_scope: bool) -> None:
        super().__init__(parent, "Zmień nazwę etykiety")
        self.label_name = label_name
        self.name_var = tk.StringVar(value=label_name)
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text=f"Nowa nazwa etykiety '{label_name}' ({label_type})").grid(row=0, column=0, sticky="w")
        combo = ttk.Combobox(body, textvariable=self.name_var, values=existing_names, width=44)
        combo.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        hint = (
            "Wybierz istniejącą etykietę z listy, aby przepiąć na nią adnotacje z tego taska."
            if task_scope
            else "Wybierz istniejącą etykietę z listy, aby połączyć z nią tę etykietę."
        )
        if not existing_names:
            hint = "Projekt nie ma innych etykiet tego typu, z którymi można połączyć tę etykietę."
        ttk.Label(body, text=hint, style="Muted.TLabel", wraplength=380, justify="left").grid(row=2, column=0, sticky="w")
        actions = ttk.Frame(body)
        actions.grid(row=3, column=0, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Zapisz", style="Accent.TButton", command=self._save).pack(side="right")
        combo.focus_set()
        combo.select_range(0, "end")
        self.bind("<Return>", lambda _event: self._save())
        self.bind("<Escape>", lambda _event: self._close())

    def _save(self) -> None:
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Zmiana nazwy etykiety", "Podaj nazwę etykiety.", parent=self)
            return
        if name == self.label_name:
            self._close()
            return
        self.result = name
        self.destroy()


class LabelManagerDialog(BaseDialog):
    """Labels of a project with their annotation counts in the whole project or in one task.

    "Zmień nazwę" and "Usuń" are applied at once through the callbacks (each one confirmed first);
    show() returns {"changed": True} when anything was changed.
    """

    def __init__(
        self,
        parent: tk.Misc,
        project_name: str,
        tasks,
        load_usage,
        rename_label,
        delete_label,
        initial_task_id: int | None = None,
    ) -> None:
        super().__init__(parent, "Etykiety w zbiorze")
        self.resizable(True, True)
        self.rowconfigure(0, weight=1)
        self.project_name = project_name
        # load_usage(task_id | None) -> rows; rename_label(label_id, name, task_id | None) -> result;
        # delete_label(label_id, task_id | None) -> deleted annotation count.
        self.load_usage = load_usage
        self.rename_label_action = rename_label
        self.delete_label_action = delete_label
        self.task_names: dict[int, str] = {int(task.id): str(task.name) for task in tasks}
        # Combobox values are shown as they are (not translated by gui.i18n), hence tr() here.
        self.scope_options: dict[str, int | None] = {tr("Cały projekt"): None}
        for task in tasks:
            option = f"{tr('Task')}: {task.name}"
            if option in self.scope_options:
                option = f"{option} (#{task.id})"
            self.scope_options[option] = int(task.id)
        initial_option = next(
            (option for option, task_id in self.scope_options.items() if task_id == initial_task_id),
            next(iter(self.scope_options)),
        )
        self.scope_var = tk.StringVar(value=initial_option)
        self.scope_hint_var = TrStringVar()
        self.summary_var = TrStringVar()
        self.status_var = TrStringVar()
        self.rows: list[dict[str, object]] = []
        self._build()
        self._refresh()

    @property
    def task_id(self) -> int | None:
        return self.scope_options.get(self.scope_var.get())

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(4, weight=1)

        ttk.Label(body, text=f"Projekt: {self.project_name}", style="SubHeader.TLabel").grid(row=0, column=0, sticky="w")
        scope_row = ttk.Frame(body)
        scope_row.grid(row=1, column=0, sticky="ew", pady=(10, 4))
        scope_row.columnconfigure(1, weight=1)
        ttk.Label(scope_row, text="Zakres").grid(row=0, column=0, sticky="w", padx=(0, 10))
        scope_combo = ttk.Combobox(
            scope_row,
            textvariable=self.scope_var,
            values=list(self.scope_options),
            state="readonly",
            width=48,
        )
        scope_combo.grid(row=0, column=1, sticky="ew")
        scope_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_scope_changed())
        ttk.Label(body, textvariable=self.scope_hint_var, style="Muted.TLabel", wraplength=560, justify="left").grid(
            row=2, column=0, sticky="w", pady=(0, 10)
        )

        ttk.Label(body, textvariable=self.summary_var).grid(row=3, column=0, sticky="w", pady=(0, 4))
        tree_frame = ttk.Frame(body)
        tree_frame.grid(row=4, column=0, sticky="nsew")
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            tree_frame,
            columns=("name", "type", "annotations", "images"),
            show="headings",
            height=12,
            selectmode="browse",
        )
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.heading("name", text="Etykieta")
        self.tree.heading("type", text="Typ")
        self.tree.heading("annotations", text="Adnotacje")
        self.tree.heading("images", text="Obrazy")
        self.tree.column("name", width=220, anchor="w")
        self.tree.column("type", width=150, anchor="w")
        self.tree.column("annotations", width=100, anchor="e")
        self.tree.column("images", width=80, anchor="e")
        self.tree.bind("<Double-1>", lambda _event: self._rename_selected())
        self.tree.bind("<F2>", lambda _event: self._rename_selected())
        self.tree.bind("<Delete>", lambda _event: self._delete_selected())

        ttk.Label(body, textvariable=self.status_var, style="Muted.TLabel", wraplength=560, justify="left").grid(
            row=5, column=0, sticky="w", pady=(8, 0)
        )
        actions = ttk.Frame(body)
        actions.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        ttk.Button(actions, text="Zmień nazwę (F2)", command=self._rename_selected).pack(side="left")
        ttk.Button(actions, text="Usuń (Delete)", style="Danger.TButton", command=self._delete_selected).pack(
            side="left", padx=(8, 0)
        )
        ttk.Button(actions, text="Zamknij", command=self._close).pack(side="right")
        self.bind("<Escape>", lambda _event: self._close())

    def _on_scope_changed(self) -> None:
        self.status_var.set("")
        self._refresh()

    def _refresh(self) -> None:
        if self.task_id is None:
            self.scope_hint_var.set(
                "Zmiana nazwy obejmuje cały projekt; nazwa innej etykiety tego samego typu łączy obie etykiety. "
                "Usunięcie kasuje etykietę z projektu razem ze wszystkimi jej adnotacjami."
            )
        else:
            self.scope_hint_var.set(
                "Zmiany obejmują tylko ten task: zmiana nazwy przepina jego adnotacje na etykietę o podanej nazwie "
                "(istniejącą albo nową), a usunięcie kasuje adnotacje etykiety w tym tasku. Etykieta zostaje w projekcie."
            )
        selected_label_id = self._selected_label_id()
        try:
            self.rows = list(self.load_usage(self.task_id))
        except Exception as error:  # noqa: BLE001 - shown to the user, the dialog stays usable
            self.rows = []
            messagebox.showerror("Etykiety w zbiorze", str(error), parent=self)
        self.tree.delete(*self.tree.get_children())
        for row in self.rows:
            self.tree.insert(
                "",
                "end",
                iid=str(row["id"]),
                values=(row["name"], tr(str(row["label_type"])), row["annotation_count"], row["image_count"]),
            )
        if selected_label_id is not None:
            self._select(selected_label_id)
        annotation_total = sum(int(row["annotation_count"]) for row in self.rows)
        self.summary_var.set(f"Etykiety: {len(self.rows)}  ·  adnotacje: {annotation_total}")

    def _select(self, label_id: int) -> None:
        item_id = str(label_id)
        if self.tree.exists(item_id):
            self.tree.selection_set(item_id)
            self.tree.focus(item_id)
            self.tree.see(item_id)

    def _selected_label_id(self) -> int | None:
        selection = self.tree.selection()
        return int(selection[0]) if selection else None

    def _selected_row(self) -> dict[str, object] | None:
        label_id = self._selected_label_id()
        row = next((item for item in self.rows if item["id"] == label_id), None)
        if row is None:
            messagebox.showinfo("Etykiety w zbiorze", "Najpierw zaznacz etykietę na liście.", parent=self)
            return None
        if self.task_id is not None and not int(row["annotation_count"]):
            messagebox.showinfo(
                "Etykiety w zbiorze",
                f"Etykieta '{row['name']}' nie ma adnotacji w wybranym tasku.",
                parent=self,
            )
            return None
        return row

    def _regrab(self) -> None:
        # A nested dialog takes the grab and releases it when it closes.
        try:
            if self.winfo_exists():
                self.grab_set()
                self.lift()
        except tk.TclError:
            return

    def _rename_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            return
        task_id = self.task_id
        other_names = [
            str(item["name"])
            for item in self.rows
            if item["id"] != row["id"] and item["label_type"] == row["label_type"]
        ]
        new_name = RenameLabelDialog(
            self,
            str(row["name"]),
            tr(str(row["label_type"])),
            other_names,
            task_scope=task_id is not None,
        ).show()
        self._regrab()
        if not new_name:
            return

        target = next(
            (
                item
                for item in self.rows
                if item["id"] != row["id"] and str(item["name"]).strip().casefold() == new_name.strip().casefold()
            ),
            None,
        )
        if target is not None and target["label_type"] == row["label_type"]:
            if task_id is None:
                question = (
                    f"Etykieta '{target['name']}' już istnieje. Połączyć z nią etykietę '{row['name']}'?\n\n"
                    f"Adnotacje do przepięcia: {row['annotation_count']}. "
                    f"Etykieta '{row['name']}' zostanie usunięta z projektu."
                )
            else:
                question = (
                    f"Przepiąć adnotacje etykiety '{row['name']}' w tasku '{self.task_names.get(task_id, '')}' "
                    f"na istniejącą etykietę '{target['name']}'?\n\nAdnotacje do przepięcia: {row['annotation_count']}."
                )
            if not messagebox.askyesno("Łączenie etykiet", question, parent=self):
                return

        try:
            result = self.rename_label_action(int(row["id"]), new_name, task_id)
        except Exception as error:  # noqa: BLE001 - validation errors of the service
            messagebox.showerror("Zmiana nazwy etykiety", str(error), parent=self)
            self._refresh()
            return
        self.result = {"changed": True}
        action = result.get("action")
        target_name = str(result.get("target_name") or new_name)
        count = int(result.get("annotation_count") or 0)
        if action == "merged":
            self.status_var.set(f"Połączono '{row['name']}' z etykietą '{target_name}'. Przepięte adnotacje: {count}.")
        elif action == "created":
            self.status_var.set(f"Dodano etykietę '{target_name}' i przepięto na nią adnotacje z taska: {count}.")
        else:
            self.status_var.set(f"Zmieniono nazwę etykiety '{row['name']}' na '{target_name}'. Adnotacje: {count}.")
        self._refresh()
        # Every label of the project is listed in both scopes, so the target is found by its name.
        target_row = next((item for item in self.rows if str(item["name"]).casefold() == target_name.casefold()), None)
        if target_row is not None:
            self._select(int(target_row["id"]))

    def _delete_selected(self) -> None:
        row = self._selected_row()
        if row is None:
            return
        task_id = self.task_id
        if task_id is None:
            if len(self.rows) <= 1:
                messagebox.showwarning("Usuwanie etykiety", "Projekt musi mieć przynajmniej jedną etykietę.", parent=self)
                return
            question = (
                f"Usunąć etykietę '{row['name']}' z projektu?\n\n"
                f"Zostaną usunięte wszystkie jej adnotacje: {row['annotation_count']} (obrazy: {row['image_count']}). "
                "Tej operacji nie można cofnąć."
            )
        else:
            question = (
                f"Usunąć adnotacje etykiety '{row['name']}' z taska '{self.task_names.get(task_id, '')}'?\n\n"
                f"Adnotacje do usunięcia: {row['annotation_count']} (obrazy: {row['image_count']}). "
                "Etykieta pozostanie w projekcie. Tej operacji nie można cofnąć."
            )
        if not messagebox.askyesno("Usuwanie etykiety", question, icon="warning", parent=self):
            return
        try:
            deleted = int(self.delete_label_action(int(row["id"]), task_id) or 0)
        except Exception as error:  # noqa: BLE001 - validation errors of the service
            messagebox.showerror("Usuwanie etykiety", str(error), parent=self)
            self._refresh()
            return
        self.result = {"changed": True}
        if task_id is None:
            self.status_var.set(f"Usunięto etykietę '{row['name']}' i jej adnotacje: {deleted}.")
        else:
            self.status_var.set(f"Usunięto adnotacje etykiety '{row['name']}' z taska: {deleted}.")
        self._refresh()


class CreateProjectDialog(BaseDialog):
    PREVIEW_CANVAS_SIZE = (520, 320)

    def __init__(
        self,
        parent: tk.Misc,
        default_storage_folder: str = "",
        initial_project: dict[str, object] | None = None,
    ) -> None:
        self.initial_project = dict(initial_project or {})
        self.is_editing = bool(self.initial_project)
        super().__init__(parent, "Edytuj projekt" if self.is_editing else "Nowy projekt")
        self.resizable(True, True)
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.name_var = tk.StringVar(value=str(self.initial_project.get("name") or ""))
        self.project_type_var = tk.StringVar(
            value=str(self.initial_project.get("project_type") or AppService.PROJECT_TYPES[0])
        )
        self.storage_folder_var = tk.StringVar(
            value=str(self.initial_project.get("storage_folder") or default_storage_folder)
        )
        self.label_name_var = tk.StringVar()
        self.label_type_var = tk.StringVar(value=AppService.LABEL_TYPES[0])
        self.label_preview_var = tk.StringVar()
        self.skeleton_points_var = tk.IntVar(value=4)
        self.preview_status_var = TrStringVar(value="Wybierz zdjęcie przykładowe, aby przygotować szkic etykiety.")
        self.labels: list[dict[str, object]] = [dict(label) for label in self.initial_project.get("labels", [])]
        self._editing_label_index: int | None = None
        self._preview_points: list[dict[str, float]] = []
        self._preview_box: tuple[float, float, float, float] | None = None
        self._preview_dragging_bbox = False
        self._preview_photo = None
        self._scroll_canvas: tk.Canvas | None = None
        self._scroll_window_id: int | None = None
        self.label_type_combo: ttk.Combobox | None = None
        self.preview_source_label: ttk.Label | None = None
        self.preview_source_entry: ttk.Entry | None = None
        self.preview_source_button: ttk.Button | None = None
        self.preview_controls: ttk.Frame | None = None
        self.preview_status_label: ttk.Label | None = None
        self._classification_hidden_widgets: list[tk.Widget] = []
        self._build()
        self.project_type_var.trace_add("write", self._on_project_type_changed)
        self.label_type_var.trace_add("write", self._on_preview_type_changed)
        self.label_preview_var.trace_add("write", self._on_preview_source_changed)
        self.skeleton_points_var.trace_add("write", self._on_skeleton_points_changed)
        self._on_project_type_changed()
        self._update_preview_tools()
        self._refresh_preview_canvas()
        self._refresh_labels_tree()
        self._configure_scroll_geometry()

    def _build(self) -> None:
        outer = ttk.Frame(self)
        outer.grid(row=0, column=0, sticky="nsew")
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)

        self._scroll_canvas = tk.Canvas(outer, highlightthickness=0)
        self._scroll_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(outer, orient="vertical", command=self._scroll_canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._scroll_canvas.configure(yscrollcommand=scrollbar.set)

        container = ttk.Frame(self._scroll_canvas, padding=18)
        self._scroll_window_id = self._scroll_canvas.create_window((0, 0), window=container, anchor="nw")
        container.bind("<Configure>", self._on_scroll_content_configure)
        self._scroll_canvas.bind("<Configure>", self._on_scroll_canvas_configure)
        self._scroll_canvas.bind("<Enter>", self._bind_scroll_events)
        self._scroll_canvas.bind("<Leave>", self._unbind_scroll_events)

        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)

        ttk.Label(container, text="Nazwa projektu").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Entry(container, textvariable=self.name_var, width=52).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 12))

        ttk.Label(container, text="Typ projektu").grid(row=2, column=0, columnspan=2, sticky="w")
        project_type_combo = ttk.Combobox(
            container,
            textvariable=self.project_type_var,
            values=AppService.PROJECT_TYPES,
            state="disabled" if self.is_editing else "readonly",
            width=48,
        )
        project_type_combo.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 12))

        ttk.Label(container, text="Folder zapisu projektu").grid(row=4, column=0, columnspan=2, sticky="w")
        storage_entry = ttk.Entry(container, textvariable=self.storage_folder_var, width=52)
        storage_entry.grid(row=5, column=0, sticky="ew", pady=(4, 12))
        storage_button = ttk.Button(container, text="Wybierz folder", command=self._browse_storage_folder)
        storage_button.grid(row=5, column=1, sticky="ew", padx=(8, 0), pady=(4, 12))
        if self.is_editing:
            storage_entry.state(["disabled"])
            storage_button.state(["disabled"])

        ttk.Separator(container, orient="horizontal").grid(row=6, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        ttk.Label(container, text="Dodaj etykietę startową").grid(row=7, column=0, columnspan=2, sticky="w")

        ttk.Label(container, text="Nazwa etykiety").grid(row=8, column=0, sticky="w", pady=(8, 0))
        ttk.Entry(container, textvariable=self.label_name_var, width=28).grid(row=9, column=0, sticky="ew", pady=(4, 12))

        ttk.Label(container, text="Typ etykiety").grid(row=8, column=1, sticky="w", pady=(8, 0))
        self.label_type_combo = ttk.Combobox(
            container,
            textvariable=self.label_type_var,
            values=AppService.LABEL_TYPES,
            state="readonly",
            width=26,
        )
        self.label_type_combo.grid(row=9, column=1, sticky="ew", pady=(4, 12), padx=(8, 0))

        self.preview_source_label = ttk.Label(container, text="Zdjęcie przykładowe dla etykiety")
        self.preview_source_label.grid(row=10, column=0, columnspan=2, sticky="w")
        self.preview_source_entry = ttk.Entry(container, textvariable=self.label_preview_var, width=52)
        self.preview_source_entry.grid(row=11, column=0, sticky="ew", pady=(4, 0))
        self.preview_source_button = ttk.Button(container, text="Wybierz zdjęcie", command=self._browse_label_preview)
        self.preview_source_button.grid(row=11, column=1, sticky="ew", padx=(8, 0), pady=(4, 0))

        self.preview_controls = ttk.Frame(container)
        self.preview_controls.grid(row=12, column=0, columnspan=2, sticky="ew", pady=(12, 8))
        ttk.Label(self.preview_controls, text="Interaktywny podgląd etykiety").pack(side="left")
        ttk.Label(self.preview_controls, text="Punkty skeletonu").pack(side="left", padx=(16, 4))
        self.skeleton_points_spinbox = ttk.Spinbox(
            self.preview_controls,
            from_=2,
            to=32,
            textvariable=self.skeleton_points_var,
            width=5,
        )
        self.skeleton_points_spinbox.pack(side="left")
        ttk.Button(self.preview_controls, text="Wyczyść szkic", command=self._clear_preview_definition).pack(side="right")
        ttk.Button(self.preview_controls, text="Cofnij", command=self._undo_preview_step).pack(side="right", padx=(0, 8))

        self.preview_canvas = tk.Canvas(
            container,
            width=self.PREVIEW_CANVAS_SIZE[0],
            height=self.PREVIEW_CANVAS_SIZE[1],
            background="#111827",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
            cursor="crosshair",
        )
        self.preview_canvas.grid(row=13, column=0, columnspan=2, sticky="nsew")
        self.preview_canvas.bind("<ButtonPress-1>", self._on_preview_canvas_press)
        self.preview_canvas.bind("<B1-Motion>", self._on_preview_canvas_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._on_preview_canvas_release)

        self.preview_status_label = ttk.Label(
            container,
            textvariable=self.preview_status_var,
            justify="left",
            wraplength=560,
        )
        self.preview_status_label.grid(row=14, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self._classification_hidden_widgets = [
            self.preview_source_label,
            self.preview_source_entry,
            self.preview_source_button,
            self.preview_controls,
            self.preview_canvas,
            self.preview_status_label,
        ]

        label_actions = ttk.Frame(container)
        label_actions.grid(row=15, column=0, columnspan=2, sticky="ew", pady=(12, 12))
        ttk.Button(label_actions, text="Dodaj etykietę", command=self._add_current_label).pack(side="left")
        ttk.Button(label_actions, text="Zapisz zmiany etykiety", command=self._update_selected_label).pack(side="left", padx=(8, 0))
        ttk.Button(label_actions, text="Wyczyść pola", command=self._clear_label_form).pack(side="left", padx=(8, 0))
        ttk.Button(label_actions, text="Usuń zaznaczoną", command=self._remove_selected_label).pack(side="right")

        self.labels_tree = ttk.Treeview(container, columns=("type", "preview", "shape"), show="tree headings", height=7)
        self.labels_tree.grid(row=16, column=0, columnspan=2, sticky="nsew")
        self.labels_tree.heading("#0", text="Etykieta")
        self.labels_tree.heading("type", text="Typ")
        self.labels_tree.heading("preview", text="Zdjęcie przykładowe")
        self.labels_tree.heading("shape", text="Szkic")
        self.labels_tree.column("#0", width=180, anchor="w")
        self.labels_tree.column("type", width=160, anchor="center")
        self.labels_tree.column("preview", width=200, anchor="w")
        self.labels_tree.column("shape", width=120, anchor="center")
        self.labels_tree.bind("<<TreeviewSelect>>", self._load_selected_label)

        actions = ttk.Frame(container)
        actions.grid(row=17, column=0, columnspan=2, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(
            actions,
            text="Zapisz zmiany" if self.is_editing else "Utwórz projekt",
            style="Accent.TButton",
            command=self._save,
        ).grid(row=0, column=1)

    def _on_scroll_content_configure(self, _event: tk.Event) -> None:
        if self._scroll_canvas is not None:
            self._scroll_canvas.configure(scrollregion=self._scroll_canvas.bbox("all"))

    def _is_classification_project(self) -> bool:
        return self.project_type_var.get() == "Klasyfikacja"

    def _get_available_label_types_for_project(self) -> list[str]:
        if self._is_classification_project():
            return ["Klasyfikacja"]
        return list(AppService.LABEL_TYPES)

    def _on_project_type_changed(self, *_args) -> None:
        available_label_types = self._get_available_label_types_for_project()
        if self.label_type_combo is not None:
            self.label_type_combo.configure(values=available_label_types)
        if self.label_type_var.get() not in available_label_types:
            self.label_type_var.set(available_label_types[0])

        if self._is_classification_project():
            self.label_preview_var.set("")
            self._preview_points = []

        self._update_preview_visibility()
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _update_preview_visibility(self) -> None:
        if self._is_classification_project():
            for widget in self._classification_hidden_widgets:
                widget.grid_remove()
            return
        for widget in self._classification_hidden_widgets:
            widget.grid()

    def _on_scroll_canvas_configure(self, event: tk.Event) -> None:
        if self._scroll_canvas is not None and self._scroll_window_id is not None:
            self._scroll_canvas.itemconfigure(self._scroll_window_id, width=event.width)

    def destroy(self) -> None:
        self._unbind_scroll_events(None)
        self._release_preview_photo()
        self._scroll_canvas = None
        super().destroy()

    def _release_preview_photo(self) -> None:
        if self._preview_photo is None:
            return
        try:
            self.tk.call("image", "delete", str(self._preview_photo))
        except tk.TclError:
            pass
        self._preview_photo = None

    def _bind_scroll_events(self, _event: tk.Event) -> None:
        self.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_scroll_events(self, _event: tk.Event) -> None:
        self.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event: tk.Event) -> None:
        canvas = self._scroll_canvas
        if canvas is None:
            return
        try:
            if int(canvas.winfo_exists()) != 1:
                self._scroll_canvas = None
                return
            canvas.yview_scroll(int(-event.delta / 120), "units")
        except tk.TclError:
            self._scroll_canvas = None

    def _configure_scroll_geometry(self) -> None:
        self.update_idletasks()
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        target_width = min(max(self.winfo_reqwidth(), 720), max(720, screen_width - 120))
        target_height = min(max(560, int(screen_height * 0.8)), self.winfo_reqheight())
        self.geometry(f"{target_width}x{target_height}")
        self.minsize(720, 560)

    def _browse_storage_folder(self) -> None:
        directory = filedialog.askdirectory(parent=self, title="Wybierz folder dla projektów")
        if directory:
            self.storage_folder_var.set(directory)

    def _browse_label_preview(self) -> None:
        file_path = filedialog.askopenfilename(
            parent=self,
            title="Wybierz zdjęcie przykładowe",
            filetypes=[("Obrazy", "*.png *.jpg *.jpeg *.bmp *.gif *.webp")],
        )
        if file_path:
            self.label_preview_var.set(file_path)

    def _on_preview_type_changed(self, *_args) -> None:
        self._preview_points = []
        self._preview_dragging_bbox = False
        self._update_preview_tools()
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _on_preview_source_changed(self, *_args) -> None:
        self._preview_points = []
        self._preview_dragging_bbox = False
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _on_skeleton_points_changed(self, *_args) -> None:
        if self.label_type_var.get() != "Skeleton":
            return
        max_points = self._get_skeleton_point_count()
        if len(self._preview_points) > max_points:
            self._preview_points = self._preview_points[:max_points]
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _update_preview_tools(self) -> None:
        if self.label_type_var.get() == "Skeleton":
            self.skeleton_points_spinbox.state(["!disabled"])
        else:
            self.skeleton_points_spinbox.state(["disabled"])

    def _refresh_preview_canvas(self) -> None:
        self.preview_canvas.delete("all")
        self._release_preview_photo()
        self._preview_box = None

        preview_path = self.label_preview_var.get().strip()
        if not preview_path:
            self.preview_canvas.create_text(
                self.PREVIEW_CANVAS_SIZE[0] / 2,
                self.PREVIEW_CANVAS_SIZE[1] / 2,
                text="Wybierz zdjęcie przykładowe, aby zobaczyć podgląd.",
                fill="#e5e7eb",
                width=320,
                justify="center",
            )
            return

        if Image is None or ImageTk is None or ImageOps is None:
            self.preview_canvas.create_text(
                self.PREVIEW_CANVAS_SIZE[0] / 2,
                self.PREVIEW_CANVAS_SIZE[1] / 2,
                text="Brak Pillow. Nie mogę wyrenderować podglądu obrazu.",
                fill="#e5e7eb",
                width=320,
                justify="center",
            )
            return

        image_file = Path(preview_path)
        if not image_file.exists():
            self.preview_canvas.create_text(
                self.PREVIEW_CANVAS_SIZE[0] / 2,
                self.PREVIEW_CANVAS_SIZE[1] / 2,
                text="Wybrane zdjęcie nie istnieje.",
                fill="#e5e7eb",
            )
            return

        try:
            with Image.open(image_file) as source_image:
                image = ImageOps.contain(source_image.convert("RGB"), self.PREVIEW_CANVAS_SIZE)
        except OSError:
            self.preview_canvas.create_text(
                self.PREVIEW_CANVAS_SIZE[0] / 2,
                self.PREVIEW_CANVAS_SIZE[1] / 2,
                text="Nie udało się odczytać wybranego obrazu.",
                fill="#e5e7eb",
            )
            return

        self._preview_photo = ImageTk.PhotoImage(image)
        x0 = (self.PREVIEW_CANVAS_SIZE[0] - image.size[0]) / 2
        y0 = (self.PREVIEW_CANVAS_SIZE[1] - image.size[1]) / 2
        x1 = x0 + image.size[0]
        y1 = y0 + image.size[1]
        self._preview_box = (x0, y0, x1, y1)
        self.preview_canvas.create_image(self.PREVIEW_CANVAS_SIZE[0] / 2, self.PREVIEW_CANVAS_SIZE[1] / 2, image=self._preview_photo)
        self.preview_canvas.create_rectangle(x0, y0, x1, y1, outline="#94a3b8")
        self._draw_preview_overlay()

    def _draw_preview_overlay(self) -> None:
        if self._preview_box is None:
            return

        canvas_points = [self._to_canvas_point(point) for point in self._preview_points]
        label_type = self.label_type_var.get()

        if label_type == "Bounding box":
            if len(canvas_points) == 1:
                x_pos, y_pos = canvas_points[0]
                self.preview_canvas.create_oval(x_pos - 4, y_pos - 4, x_pos + 4, y_pos + 4, fill="#ef4444", outline="")
            elif len(canvas_points) >= 2:
                (x0, y0), (x1, y1) = canvas_points[:2]
                self.preview_canvas.create_rectangle(x0, y0, x1, y1, outline="#ef4444", width=2)
            return

        if label_type in {"Polyline", "Skeleton", "Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 2:
            flat_points = [value for point in canvas_points for value in point]
            self.preview_canvas.create_line(*flat_points, fill="#22c55e", width=2)
            if label_type in {"Polygon", "Segmentacja (maska)"} and len(canvas_points) >= 3:
                first_x, first_y = canvas_points[0]
                last_x, last_y = canvas_points[-1]
                self.preview_canvas.create_line(last_x, last_y, first_x, first_y, fill="#22c55e", width=2)

        for index, (x_pos, y_pos) in enumerate(canvas_points, start=1):
            self.preview_canvas.create_oval(x_pos - 5, y_pos - 5, x_pos + 5, y_pos + 5, fill="#ef4444", outline="#ffffff")
            if label_type == "Skeleton":
                self.preview_canvas.create_text(x_pos + 10, y_pos - 10, text=str(index), fill="#ffffff", anchor="w")

    def _on_preview_canvas_press(self, event: tk.Event) -> None:
        point = self._to_normalized_point(event.x, event.y)
        if point is None:
            return

        label_type = self.label_type_var.get()
        if label_type == "Bounding box":
            self._preview_points = [point, dict(point)]
            self._preview_dragging_bbox = True
            self.preview_status_var.set("Przeciagaj myszka, aby okreslic przeciwlegly rog bounding boxa.")
            self._refresh_preview_canvas()
            return

        self._on_preview_canvas_click(event)

    def _on_preview_canvas_click(self, event: tk.Event) -> None:
        point = self._to_normalized_point(event.x, event.y)
        if point is None:
            return

        label_type = self.label_type_var.get()
        if label_type == "Klasyfikacja":
            self.preview_status_var.set("Typ klasyfikacja nie wymaga klikanego szkicu. Zdjęcie działa tu jako referencja.")
            return

        if label_type == "Point":
            self._preview_points = [point]
        elif label_type == "Bounding box":
            self.preview_status_var.set("Bounding box rysuje sie przez przeciaganie myszka na podgladzie.")
            return
        else:
            if label_type == "Skeleton" and len(self._preview_points) >= self._get_skeleton_point_count():
                self.preview_status_var.set("Skeleton ma już komplet punktów. Użyj Cofnij albo Wyczyść szkic.")
                return
            self._preview_points.append(point)

        self._update_preview_status()
        self._refresh_preview_canvas()

    def _on_preview_canvas_drag(self, event: tk.Event) -> None:
        if not self._preview_dragging_bbox or len(self._preview_points) < 2:
            return
        point = self._to_normalized_point(event.x, event.y)
        if point is None:
            return
        self._preview_points[1] = point
        self._refresh_preview_canvas()

    def _on_preview_canvas_release(self, _event: tk.Event) -> None:
        if not self._preview_dragging_bbox:
            return
        self._preview_dragging_bbox = False
        if len(self._preview_points) >= 2:
            start_point = self._preview_points[0]
            end_point = self._preview_points[1]
            if start_point["x"] == end_point["x"] and start_point["y"] == end_point["y"]:
                self._preview_points = []
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _undo_preview_step(self) -> None:
        if not self._preview_points:
            return
        if self.label_type_var.get() == "Bounding box" and len(self._preview_points) == 2:
            self._preview_points = []
            self._preview_dragging_bbox = False
            self._update_preview_status()
            self._refresh_preview_canvas()
            return
        self._preview_points.pop()
        self._preview_dragging_bbox = False
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _clear_preview_definition(self) -> None:
        self._preview_points = []
        self._preview_dragging_bbox = False
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _to_normalized_point(self, canvas_x: float, canvas_y: float) -> dict[str, float] | None:
        if self._preview_box is None:
            return None
        x0, y0, x1, y1 = self._preview_box
        if canvas_x < x0 or canvas_x > x1 or canvas_y < y0 or canvas_y > y1:
            return None
        width = max(1.0, x1 - x0)
        height = max(1.0, y1 - y0)
        return {
            "x": round((canvas_x - x0) / width, 4),
            "y": round((canvas_y - y0) / height, 4),
        }

    def _to_canvas_point(self, point: dict[str, float]) -> tuple[float, float]:
        x0, y0, x1, y1 = self._preview_box or (0.0, 0.0, 1.0, 1.0)
        return (x0 + point["x"] * (x1 - x0), y0 + point["y"] * (y1 - y0))

    def _get_skeleton_point_count(self) -> int:
        try:
            return max(2, int(self.skeleton_points_var.get()))
        except (TypeError, tk.TclError, ValueError):
            return 4

    def _update_preview_status(self) -> None:
        preview_path = self.label_preview_var.get().strip()
        label_type = self.label_type_var.get()
        point_count = len(self._preview_points)
        if self._is_classification_project() or label_type == "Klasyfikacja":
            self.preview_status_var.set("Projekt klasyfikacyjny nie wymaga zdjęcia przykładowego ani szkicu etykiety.")
            return
        if not preview_path:
            self.preview_status_var.set("Wybierz zdjęcie przykładowe, aby zobaczyć podgląd i przygotować szkic etykiety.")
            return
        if label_type == "Skeleton":
            expected = self._get_skeleton_point_count()
            self.preview_status_var.set(f"Klikaj kolejne punkty skeletonu: {point_count}/{expected}.")
            return
        if label_type == "Bounding box":
            self.preview_status_var.set("Nacisnij i przeciagnij myszka, aby narysowac bounding box na obrazie.")
            return
        if label_type in {"Polygon", "Segmentacja (maska)"}:
            self.preview_status_var.set(f"Klikaj wierzchołki obszaru. Aktualnie: {point_count} punktów.")
            return
        if label_type == "Polyline":
            self.preview_status_var.set(f"Klikaj kolejne punkty linii. Aktualnie: {point_count} punktów.")
            return
        if label_type == "Point":
            self.preview_status_var.set("Kliknij pojedynczy punkt referencyjny na obrazie.")
            return
        self.preview_status_var.set("Zaznacz szkic etykiety na obrazie.")

    def _build_preview_definition(self) -> dict[str, object] | None:
        label_type = self.label_type_var.get()
        if label_type == "Klasyfikacja":
            return None
        if not self._preview_points:
            return None

        payload: dict[str, object] = {
            "type": label_type,
            "points": list(self._preview_points),
        }
        if label_type == "Skeleton":
            payload["point_count"] = self._get_skeleton_point_count()
        return payload

    def _validate_preview_definition(
        self,
        preview_path: str | None,
        preview_definition: dict[str, object] | None,
    ) -> str | None:
        label_type = self.label_type_var.get()
        if not preview_path or label_type == "Klasyfikacja":
            return None
        if preview_definition is None:
            return "Po wybraniu zdjęcia przykładowego zaznacz szkic etykiety na podglądzie."

        points = preview_definition.get("points", [])
        point_count = len(points) if isinstance(points, list) else 0
        if label_type == "Skeleton" and point_count != self._get_skeleton_point_count():
            return f"Skeleton musi mieć dokładnie {self._get_skeleton_point_count()} punktów."
        if label_type == "Bounding box" and point_count != 2:
            return "Bounding box wymaga przeciagniecia myszka od jednego rogu do przeciwleglego."
        if label_type == "Point" and point_count != 1:
            return "Typ Point wymaga dokładnie jednego punktu."
        if label_type == "Polyline" and point_count < 2:
            return "Polyline wymaga co najmniej dwóch punktów."
        if label_type in {"Polygon", "Segmentacja (maska)"} and point_count < 3:
            return "Polygon i maska wymagają co najmniej trzech punktów."
        return None

    def _describe_preview_definition(self, preview_definition: dict[str, object] | None) -> str:
        if not preview_definition:
            return "brak"
        points = preview_definition.get("points", [])
        point_count = len(points) if isinstance(points, list) else 0
        return f"{point_count} pkt"

    def _add_current_label(self) -> None:
        name = self.label_name_var.get().strip()
        if not name:
            messagebox.showwarning("Brak danych", "Podaj nazwę etykiety.", parent=self)
            return

        preview_path = None if self._is_classification_project() else (self.label_preview_var.get().strip() or None)
        if preview_path and not Path(preview_path).exists():
            messagebox.showwarning("Nieprawidłowa ścieżka", "Wybrane zdjęcie przykładowe nie istnieje.", parent=self)
            return

        preview_definition = None if self._is_classification_project() else self._build_preview_definition()
        validation_error = self._validate_preview_definition(preview_path, preview_definition)
        if validation_error:
            messagebox.showwarning("Niepełny szkic", validation_error, parent=self)
            return

        self.labels.append(
            {
                "id": None,
                "name": name,
                "label_type": self.label_type_var.get(),
                "preview_image_path": preview_path,
                "preview_definition": preview_definition,
            }
        )
        self._refresh_labels_tree()
        self._clear_label_form()

    def _load_selected_label(self, _event=None) -> None:
        selected = self.labels_tree.selection()
        if not selected:
            return
        label_index = int(selected[0])
        if not 0 <= label_index < len(self.labels):
            return
        self._editing_label_index = label_index
        label = self.labels[label_index]
        self.label_name_var.set(str(label["name"]))
        self.label_type_var.set(str(label["label_type"]))
        self.label_preview_var.set(str(label.get("preview_image_path") or ""))
        preview_definition = label.get("preview_definition")
        points = preview_definition.get("points", []) if isinstance(preview_definition, dict) else []
        self._preview_points = [dict(point) for point in points if isinstance(point, dict)]
        if isinstance(preview_definition, dict) and label["label_type"] == "Skeleton":
            self.skeleton_points_var.set(int(preview_definition.get("point_count") or len(self._preview_points) or 4))
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _update_selected_label(self) -> None:
        label_index = self._editing_label_index
        if label_index is None or not 0 <= label_index < len(self.labels):
            messagebox.showinfo("Edycja etykiety", "Najpierw zaznacz etykietę na liście.", parent=self)
            return
        name = self.label_name_var.get().strip()
        if not name:
            messagebox.showwarning("Brak danych", "Podaj nazwę etykiety.", parent=self)
            return
        preview_path = None if self._is_classification_project() else (self.label_preview_var.get().strip() or None)
        if preview_path and not Path(preview_path).exists():
            messagebox.showwarning("Nieprawidłowa ścieżka", "Wybrane zdjęcie podglądowe nie istnieje.", parent=self)
            return
        preview_definition = None if self._is_classification_project() else self._build_preview_definition()
        validation_error = self._validate_preview_definition(preview_path, preview_definition)
        if validation_error:
            messagebox.showwarning("Niepełny szkic", validation_error, parent=self)
            return
        label_id = self.labels[label_index].get("id")
        self.labels[label_index] = {
            "id": label_id,
            "name": name,
            "label_type": self.label_type_var.get(),
            "preview_image_path": preview_path,
            "preview_definition": preview_definition,
        }
        self._refresh_labels_tree()
        self._clear_label_form()

    def _clear_label_form(self) -> None:
        self._editing_label_index = None
        self.label_name_var.set("")
        self.label_preview_var.set("")
        self.label_type_var.set(self._get_available_label_types_for_project()[0])
        self.skeleton_points_var.set(4)
        self._preview_points = []
        self._update_preview_status()
        self._refresh_preview_canvas()

    def _remove_selected_label(self) -> None:
        selected = self.labels_tree.selection()
        if not selected:
            return
        label_index = int(selected[0])
        del self.labels[label_index]
        self._editing_label_index = None
        self._refresh_labels_tree()
        self._clear_label_form()

    def _refresh_labels_tree(self) -> None:
        for item_id in self.labels_tree.get_children():
            self.labels_tree.delete(item_id)
        for index, label in enumerate(self.labels):
            preview_name = Path(label["preview_image_path"]).name if label["preview_image_path"] else "-"
            self.labels_tree.insert(
                "",
                "end",
                iid=str(index),
                text=label["name"],
                values=(label["label_type"], preview_name, self._describe_preview_definition(label.get("preview_definition"))),
            )

    def _save(self) -> None:
        name = self.name_var.get().strip()
        if not name:
            messagebox.showwarning("Brak danych", "Podaj nazwę projektu.", parent=self)
            return
        if not self.labels:
            messagebox.showwarning("Brak danych", "Dodaj przynajmniej jedną etykietę startową.", parent=self)
            return
        normalized_label_names = [str(label["name"]).strip().casefold() for label in self.labels]
        if len(normalized_label_names) != len(set(normalized_label_names)):
            messagebox.showwarning("Nieprawidłowe etykiety", "Nazwy etykiet muszą być unikalne.", parent=self)
            return
        if not self.storage_folder_var.get().strip():
            messagebox.showwarning("Brak danych", "Wybierz folder, w którym mają być zapisywane projekty.", parent=self)
            return
        if self._is_classification_project() and any(label["label_type"] != "Klasyfikacja" for label in self.labels):
            messagebox.showwarning(
                "Nieprawidłowe etykiety",
                "Projekt typu Klasyfikacja może zawierać wyłącznie etykiety typu Klasyfikacja.",
                parent=self,
            )
            return
        self.result = {
            "name": name,
            "project_type": self.project_type_var.get(),
            "storage_folder": self.storage_folder_var.get().strip(),
            "labels": list(self.labels),
        }
        self.destroy()


class BatchProgressDialog(tk.Toplevel):
    def __init__(self, parent: tk.Misc, title: str, total_steps: int) -> None:
        super().__init__(parent)
        self.title(title)
        self.transient(parent)
        self.resizable(True, False)
        self.protocol("WM_DELETE_WINDOW", self._handle_close)
        self.columnconfigure(0, weight=1)
        self._cancel_callback = None
        self._cancel_requested = False
        bind_dialog_to_parent_window(self, parent)

        self.total_steps = max(1, int(total_steps))
        self.status_var = TrStringVar(value="Przygotowanie autolabelingu...")
        self.counter_var = TrStringVar(value=f"0 / {self.total_steps}")
        self.details_var = TrStringVar(value="")

        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, textvariable=self.status_var, justify="left", wraplength=420).grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(body, mode="determinate", maximum=self.total_steps, value=0, length=420)
        self.progress.grid(row=1, column=0, sticky="ew", pady=(12, 8))
        ttk.Label(body, textvariable=self.counter_var).grid(row=2, column=0, sticky="w")
        ttk.Label(body, textvariable=self.details_var, justify="left", wraplength=420).grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.cancel_button = ttk.Button(body, text="Anuluj", command=self._request_cancel)

        self.after_idle(lambda: show_window_initially_on_top(self))
        self._refresh()

    def set_indeterminate(self, enabled: bool) -> None:
        if enabled:
            self.progress.configure(mode="indeterminate")
            self.progress.start(10)
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate")
        self._refresh()

    def update_progress(self, completed_steps: int, current_image_name: str, total_annotations: int) -> None:
        bounded_steps = max(0, min(int(completed_steps), self.total_steps))
        self.progress.configure(value=bounded_steps)
        self.status_var.set(f"Autolabeling obrazu {bounded_steps}/{self.total_steps}: {current_image_name}")
        self.counter_var.set(f"{bounded_steps} / {self.total_steps}")
        self.details_var.set(f"Dodane annotacje lacznie: {total_annotations}")
        self._refresh()

    def enable_cancel(self, callback) -> None:
        self._cancel_callback = callback
        self.cancel_button.grid(row=4, column=0, sticky="e", pady=(12, 0))

    def _request_cancel(self) -> None:
        if self._cancel_callback is None or self._cancel_requested:
            return
        self._cancel_requested = True
        self.cancel_button.state(["disabled"])
        self.status_var.set("Anulowanie...")
        self.details_var.set("Kończenie bieżącego kroku obliczeń.")
        self._cancel_callback()

    def _handle_close(self) -> None:
        if self._cancel_callback is not None:
            self._request_cancel()
        else:
            self.iconify()

    def _refresh(self) -> None:
        self.update_idletasks()
        self.update()

    def close(self) -> None:
        if self.winfo_exists():
            self.progress.stop()
            self.destroy()


class ModelLoopDialog(BaseDialog):
    def __init__(self, parent: tk.Misc, cuda_available: bool, cuda_name: str = "") -> None:
        super().__init__(parent, "Model in the loop")
        self.stage_one_epochs_var = tk.IntVar(value=20)
        self.discard_percent_var = tk.DoubleVar(value=10.0)
        self.stage_two_epochs_var = tk.IntVar(value=10)
        self.device_options = ["Auto", "CPU"]
        if cuda_available:
            self.device_options.append(f"CUDA: {cuda_name or 'GPU 0'}")
        self.device_var = tk.StringVar(value="Auto")
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Epoki etapu 1").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Spinbox(body, from_=1, to=10000, textvariable=self.stage_one_epochs_var, width=10).grid(row=0, column=1, sticky="e", pady=4)
        ttk.Label(body, text="Odrzucane próbki z największym błędem (%)").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(body, from_=0, to=99, increment=1, textvariable=self.discard_percent_var, width=10).grid(row=1, column=1, sticky="e", pady=4)
        ttk.Label(body, text="Epoki etapu 2").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Spinbox(body, from_=1, to=10000, textvariable=self.stage_two_epochs_var, width=10).grid(row=2, column=1, sticky="e", pady=4)
        ttk.Label(body, text="Urządzenie treningowe").grid(row=3, column=0, sticky="w", pady=4)
        ttk.Combobox(
            body,
            textvariable=self.device_var,
            values=self.device_options,
            state="readonly",
            width=28,
        ).grid(row=3, column=1, sticky="e", pady=4)
        if not self.device_options[-1].startswith("CUDA"):
            ttk.Label(
                body,
                text="CUDA niedostępna w bieżącym interpreterze PyTorch.",
                foreground="#b45309",
            ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))

        actions = ttk.Frame(body)
        actions.grid(row=5, column=0, columnspan=2, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Uruchom", style="Accent.TButton", command=self._save).pack(side="right")

    def _save(self) -> None:
        try:
            stage_one_epochs = int(self.stage_one_epochs_var.get())
            stage_two_epochs = int(self.stage_two_epochs_var.get())
            discard_percent = float(self.discard_percent_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Model in the loop", "Wprowadź poprawne wartości liczbowe.", parent=self)
            return
        if stage_one_epochs < 1 or stage_two_epochs < 1 or not 0 <= discard_percent < 100:
            messagebox.showwarning(
                "Model in the loop",
                "Epoki muszą być dodatnie, a procent odrzucenia musi być w zakresie 0-99.",
                parent=self,
            )
            return
        self.result = {
            "stage_one_epochs": stage_one_epochs,
            "discard_percent": discard_percent,
            "stage_two_epochs": stage_two_epochs,
            "device": "0" if self.device_var.get().startswith("CUDA") else ("cpu" if self.device_var.get() == "CPU" else "auto"),
        }
        self.destroy()


class KeypointValidationDialog(BaseDialog):
    SEGMENTATION_OFF = "Wyłączona"

    def __init__(
        self,
        parent: tk.Misc,
        labels: list[tuple[int, str]],
        package_status: dict[str, object],
        segmentation_models: list[str],
        cuda_available: bool,
        cuda_name: str = "",
        initial_options: dict[str, object] | None = None,
    ) -> None:
        super().__init__(parent, "Walidacja keypointów")
        initial = dict(initial_options or {})
        self.labels = list(labels)
        self.package_available = bool(package_status.get("available"))
        self.package_message = str(package_status.get("message") or "")
        self.distance_models = [str(name) for name in package_status.get("distance_models") or []] or ["random_forest"]
        self.segmentation_values = [self.SEGMENTATION_OFF, *segmentation_models]

        self.label_values = [f"{label_id}|{name}" for label_id, name in self.labels]
        initial_label = next(
            (value for value in self.label_values if value.split("|", 1)[0] == str(initial.get("label_id"))),
            self.label_values[0] if self.label_values else "",
        )
        self.label_var = tk.StringVar(value=initial_label)
        self.run_ml_var = tk.BooleanVar(value=self.package_available and bool(initial.get("run_ml", True)))
        self.distance_weight_var = tk.DoubleVar(value=float(initial.get("distance_weight", 1.0)))
        self.lbp_weight_var = tk.DoubleVar(value=float(initial.get("lbp_weight", 1.0)))
        self.segmentation_weight_var = tk.DoubleVar(value=float(initial.get("segmentation_weight", 0.0)))
        initial_distance_model = str(initial.get("distance_model") or "random_forest")
        self.distance_model_var = tk.StringVar(
            value=initial_distance_model if initial_distance_model in self.distance_models else self.distance_models[0]
        )
        initial_segmentation = str(initial.get("segmentation_model") or self.SEGMENTATION_OFF)
        self.segmentation_model_var = tk.StringVar(
            value=initial_segmentation if initial_segmentation in self.segmentation_values else self.SEGMENTATION_OFF
        )
        self.segmentation_class_var = tk.StringVar(value=str(initial.get("segmentation_class") or "person"))
        self.flag_top_percent_var = tk.DoubleVar(value=float(initial.get("flag_top_percent", 5.0)))
        self.device_options = ["Auto", "CPU"]
        if cuda_available:
            self.device_options.append(f"CUDA: {cuda_name or 'GPU 0'}")
        initial_device = str(initial.get("device") or "auto")
        self.device_var = tk.StringVar(
            value=self.device_options[-1] if initial_device == "cuda" and cuda_available else ("CPU" if initial_device == "cpu" else "Auto")
        )
        self._ml_widgets: list[tk.Widget] = []
        self._build()
        self._sync_ml_state()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(1, weight=1)

        ttk.Label(body, text="Etykieta (Skeleton)").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Combobox(body, textvariable=self.label_var, values=self.label_values, state="readonly", width=34).grid(
            row=0, column=1, sticky="ew", pady=4
        )
        ttk.Label(
            body,
            text=(
                "Reguły strukturalne są sprawdzane zawsze: liczba keypointów, współrzędne poza obrazem lub NaN, "
                "ukryte i nakładające się keypointy, zdublowane adnotacje, nietypowe długości odcinków."
            ),
            wraplength=460,
            justify="left",
            foreground="#475569",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 10))

        ttk.Checkbutton(
            body,
            text="Ranking anomalii ML (pakiet pose_data_validation)",
            variable=self.run_ml_var,
            command=self._sync_ml_state,
            state="normal" if self.package_available else "disabled",
        ).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(
            body,
            text=self.package_message,
            wraplength=460,
            justify="left",
            foreground="#475569" if self.package_available else "#b45309",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(2, 8))

        rows = [
            ("Waga: odległości między keypointami", ttk.Spinbox(body, from_=0, to=10, increment=0.5, textvariable=self.distance_weight_var, width=8)),
            ("Waga: tekstura LBP wokół keypointów", ttk.Spinbox(body, from_=0, to=10, increment=0.5, textvariable=self.lbp_weight_var, width=8)),
            ("Waga: zgodność z maską segmentacji", ttk.Spinbox(body, from_=0, to=10, increment=0.5, textvariable=self.segmentation_weight_var, width=8)),
            ("Model regresji odległości", ttk.Combobox(body, textvariable=self.distance_model_var, values=self.distance_models, state="readonly", width=24)),
            ("Model segmentacji", ttk.Combobox(body, textvariable=self.segmentation_model_var, values=self.segmentation_values, state="readonly", width=24)),
            ("Klasa obiektu w segmentacji", ttk.Entry(body, textvariable=self.segmentation_class_var, width=24)),
            ("Oznacz jako podejrzane top % rankingu", ttk.Spinbox(body, from_=0, to=50, increment=1, textvariable=self.flag_top_percent_var, width=8)),
            ("Urządzenie (CLIP / segmentacja)", ttk.Combobox(body, textvariable=self.device_var, values=self.device_options, state="readonly", width=24)),
        ]
        for offset, (text, widget) in enumerate(rows, start=4):
            ttk.Label(body, text=text).grid(row=offset, column=0, sticky="w", pady=3)
            widget.grid(row=offset, column=1, sticky="e", pady=3)
            self._ml_widgets.append(widget)
        ttk.Label(
            body,
            text=(
                "Segmentacja jest opcjonalna: gdy jest włączona, osoby z widocznymi keypointami poza maską trafiają "
                "na początek rankingu (także przy wadze 0). Pierwsze użycie pobiera wagi CLIP/YOLO z internetu."
            ),
            wraplength=460,
            justify="left",
            foreground="#475569",
        ).grid(row=4 + len(rows), column=0, columnspan=2, sticky="w", pady=(8, 0))

        actions = ttk.Frame(body)
        actions.grid(row=5 + len(rows), column=0, columnspan=2, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Uruchom", style="Accent.TButton", command=self._save).pack(side="right")

    def _sync_ml_state(self) -> None:
        state = "normal" if self.run_ml_var.get() and self.package_available else "disabled"
        for widget in self._ml_widgets:
            if isinstance(widget, ttk.Combobox):
                widget.configure(state="readonly" if state == "normal" else "disabled")
            else:
                widget.configure(state=state)

    def _save(self) -> None:
        if not self.label_var.get():
            messagebox.showwarning("Walidacja keypointów", "Wybierz etykietę typu Skeleton.", parent=self)
            return
        try:
            distance_weight = float(self.distance_weight_var.get())
            lbp_weight = float(self.lbp_weight_var.get())
            segmentation_weight = float(self.segmentation_weight_var.get())
            flag_top_percent = float(self.flag_top_percent_var.get())
        except (tk.TclError, ValueError):
            messagebox.showwarning("Walidacja keypointów", "Wprowadź poprawne wartości liczbowe.", parent=self)
            return
        segmentation_model = self.segmentation_model_var.get()
        segmentation_model = None if segmentation_model == self.SEGMENTATION_OFF else segmentation_model
        run_ml = bool(self.run_ml_var.get()) and self.package_available
        if run_ml:
            if min(distance_weight, lbp_weight, segmentation_weight) < 0:
                messagebox.showwarning("Walidacja keypointów", "Wagi nie mogą być ujemne.", parent=self)
                return
            if segmentation_weight > 0 and segmentation_model is None:
                messagebox.showwarning(
                    "Walidacja keypointów",
                    "Waga segmentacji wymaga wybrania modelu segmentacji.",
                    parent=self,
                )
                return
            if distance_weight + lbp_weight + (segmentation_weight if segmentation_model else 0.0) <= 0:
                messagebox.showwarning("Walidacja keypointów", "Suma wag musi być dodatnia.", parent=self)
                return
            if segmentation_model and not self.segmentation_class_var.get().strip():
                messagebox.showwarning("Walidacja keypointów", "Podaj klasę obiektu dla segmentacji (np. person).", parent=self)
                return
        if not 0 <= flag_top_percent <= 50:
            messagebox.showwarning("Walidacja keypointów", "Procent oznaczanych próbek musi być w zakresie 0-50.", parent=self)
            return
        device_label = self.device_var.get()
        self.result = {
            "label_id": int(self.label_var.get().split("|", 1)[0]),
            "run_ml": run_ml,
            "distance_weight": distance_weight,
            "lbp_weight": lbp_weight,
            "segmentation_weight": segmentation_weight if segmentation_model else 0.0,
            "distance_model": self.distance_model_var.get(),
            "segmentation_model": segmentation_model,
            "segmentation_class": self.segmentation_class_var.get().strip() or "person",
            "flag_top_percent": flag_top_percent,
            "device": "cuda" if device_label.startswith("CUDA") else ("cpu" if device_label == "CPU" else "auto"),
        }
        self.destroy()


class _SegmentedTrainingOptions:
    """The "train in segments" option of the YOLO training dialogs (3 grid rows)."""

    def _init_segment_options(self) -> None:
        self.segmented_var = tk.BooleanVar(value=False)
        self.segment_epochs_var = tk.IntVar(value=10)

    def _build_segment_options(self, body: ttk.Frame, row: int) -> None:
        ttk.Checkbutton(
            body,
            text="Trenuj etapami (przerwa po każdym etapie)",
            variable=self.segmented_var,
            command=self._update_segment_options,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(12, 0))
        segment_row = ttk.Frame(body)
        segment_row.grid(row=row + 1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(segment_row, text="Epok w etapie").pack(side="left")
        self._segment_spinbox = ttk.Spinbox(segment_row, from_=1, to=10000, textvariable=self.segment_epochs_var, width=8)
        self._segment_spinbox.pack(side="left", padx=(8, 0))
        ttk.Label(
            body,
            text=(
                "Po każdym etapie trening zatrzymuje się, zapisuje stan na dysku i zwalnia RAM/VRAM. "
                "Kolejny etap uruchomisz od razu albo później przyciskiem „Wznów trening”."
            ),
            style="Muted.TLabel",
            wraplength=460,
            justify="left",
        ).grid(row=row + 2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._update_segment_options()

    def _update_segment_options(self) -> None:
        self._segment_spinbox.configure(state="normal" if self.segmented_var.get() else "disabled")

    def _segment_epochs(self, title: str) -> int | None:
        """Epochs per segment: 0 without segments; ``None`` (after a warning) for an invalid value."""
        if not self.segmented_var.get():
            return 0
        try:
            value = int(self.segment_epochs_var.get())
        except (tk.TclError, ValueError):
            value = 0
        if value < 1:
            messagebox.showwarning(title, "Podaj dodatnią liczbę epok w etapie.", parent=self)
            return None
        return value


class YoloTrainingDialog(_SegmentedTrainingOptions, BaseDialog):
    def __init__(self, parent: tk.Misc, project_name: str, tasks, default_model: str, cuda_available: bool, cuda_name: str = "") -> None:
        super().__init__(parent, "Trenowanie YOLO")
        self.project_name = project_name
        self.tasks = list(tasks)
        self.task_vars = {task.id: tk.BooleanVar(value=True) for task in self.tasks}
        self.model_path_var = tk.StringVar(value=default_model)
        self.output_model_path_var = tk.StringVar(value="")
        self.epochs_var = tk.IntVar(value=100)
        self.image_size_var = tk.IntVar(value=640)
        self.batch_size_var = tk.IntVar(value=16)
        self.validation_percent_var = tk.IntVar(value=20)
        self.split_summary_var = TrStringVar(value="Trening: 80% | Walidacja: 20%")
        self.device_options = ["Auto", "CPU"]
        if cuda_available:
            self.device_options.append(f"CUDA: {cuda_name or 'GPU 0'}")
        self.device_var = tk.StringVar(value="Auto")
        self._init_segment_options()
        self._build()

    def _show_on_top(self) -> None:
        keep_window_on_top_while_visible(self)

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text=f"Projekt: {self.project_name}", style="SubHeader.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="Taski użyte do treningu").grid(row=1, column=0, columnspan=2, sticky="w", pady=(14, 4))
        task_list = ttk.Frame(body)
        task_list.grid(row=2, column=0, columnspan=2, sticky="ew")
        for index, task in enumerate(self.tasks):
            ttk.Checkbutton(
                task_list,
                text=f"{task.name}  |  obrazy: {task.image_count}  |  adnotacje: {task.annotation_count}",
                variable=self.task_vars[task.id],
            ).grid(row=index, column=0, sticky="w", pady=2)

        ttk.Label(body, text="Wagi startowe YOLO").grid(row=3, column=0, sticky="w", pady=(14, 0))
        ttk.Entry(body, textvariable=self.model_path_var, width=42).grid(row=4, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(body, text="Wybierz plik", command=self._browse_model).grid(row=4, column=1, padx=(8, 0))
        ttk.Label(body, text="Zapisz wytrenowany model .pt (opcjonalnie)").grid(row=5, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(body, textvariable=self.output_model_path_var, width=42).grid(row=6, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(body, text="Wybierz plik", command=self._browse_output_model).grid(row=6, column=1, padx=(8, 0))
        ttk.Label(body, text="Liczba epok").grid(row=7, column=0, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=1, to=10000, textvariable=self.epochs_var, width=10).grid(row=8, column=0, sticky="w", pady=(4, 0))
        ttk.Label(body, text="Rozmiar obrazu").grid(row=7, column=1, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=32, to=2048, increment=32, textvariable=self.image_size_var, width=10).grid(row=8, column=1, sticky="w", pady=(4, 0))
        self._build_segment_options(body, 9)
        ttk.Label(body, text="Batch size").grid(row=12, column=1, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=1, to=1024, textvariable=self.batch_size_var, width=10).grid(row=13, column=1, sticky="w", pady=(4, 0))
        ttk.Label(body, text="Urządzenie").grid(row=12, column=0, sticky="w", pady=(12, 0))
        ttk.Combobox(body, textvariable=self.device_var, values=self.device_options, state="readonly", width=28).grid(
            row=13, column=0, sticky="ew", pady=(4, 0)
        )
        ttk.Label(body, text="Dane walidacyjne (%)").grid(row=14, column=0, sticky="w", pady=(12, 0))
        validation_scale = tk.Scale(
            body,
            from_=1,
            to=99,
            orient="horizontal",
            variable=self.validation_percent_var,
            command=self._update_split_summary,
            showvalue=True,
        )
        validation_scale.grid(row=15, column=0, columnspan=2, sticky="ew")
        ttk.Label(body, textvariable=self.split_summary_var).grid(row=16, column=0, columnspan=2, sticky="w", pady=(4, 0))
        actions = ttk.Frame(body)
        actions.grid(row=17, column=0, columnspan=2, sticky="e", pady=(18, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Trenuj", style="Accent.TButton", command=self._save).pack(side="right")

    def _browse_model(self) -> None:
        selected = filedialog.askopenfilename(parent=self, title="Wybierz wagi YOLO", filetypes=[("Wagi YOLO", "*.pt"), ("Wszystkie", "*.*")])
        if selected:
            self.model_path_var.set(selected)

    def _browse_output_model(self) -> None:
        selected = filedialog.asksaveasfilename(
            parent=self,
            title="Zapisz wytrenowany model",
            defaultextension=".pt",
            filetypes=[("Wagi YOLO", "*.pt"), ("Wszystkie", "*.*")],
        )
        if selected:
            self.output_model_path_var.set(selected)

    def _update_split_summary(self, _value=None) -> None:
        validation_percent = int(self.validation_percent_var.get())
        self.split_summary_var.set(f"Trening: {100 - validation_percent}% | Walidacja: {validation_percent}%")

    def _save(self) -> None:
        task_ids = [task_id for task_id, variable in self.task_vars.items() if variable.get()]
        model_path = self.model_path_var.get().strip()
        output_model_path = self.output_model_path_var.get().strip()
        if not task_ids or not model_path:
            messagebox.showwarning("Trenowanie YOLO", "Wybierz co najmniej jeden task i wagi startowe.", parent=self)
            return
        if self.epochs_var.get() < 1 or self.image_size_var.get() < 32 or self.batch_size_var.get() < 1:
            messagebox.showwarning("Trenowanie YOLO", "Podaj dodatnią liczbę epok, batch size i rozmiar obrazu co najmniej 32.", parent=self)
            return
        segment_epochs = self._segment_epochs("Trenowanie YOLO")
        if segment_epochs is None:
            return
        if output_model_path and not output_model_path.lower().endswith(".pt"):
            output_model_path = f"{output_model_path}.pt"
        self.result = {
            "task_ids": task_ids,
            "model_path": model_path,
            "output_model_path": output_model_path or None,
            "segment_epochs": segment_epochs,
            "epochs": int(self.epochs_var.get()),
            "image_size": int(self.image_size_var.get()),
            "batch_size": int(self.batch_size_var.get()),
            "validation_percent": int(self.validation_percent_var.get()),
            "device": "0" if self.device_var.get().startswith("CUDA") else ("cpu" if self.device_var.get() == "CPU" else "auto"),
        }
        self.destroy()


class FineTuneYoloDialog(_SegmentedTrainingOptions, BaseDialog):
    def __init__(
        self,
        parent: tk.Misc,
        project_options: list[dict[str, object]],
        cuda_available: bool,
        cuda_name: str = "",
        initial_project_id: int | None = None,
        initial_task_ids: list[int] | None = None,
    ) -> None:
        super().__init__(parent, "Dotrenowanie YOLO")
        self.project_options = list(project_options)
        self.initial_task_ids = set(initial_task_ids or [])
        self.project_id_by_display: dict[str, int] = {}
        self.current_task_vars: dict[int, tk.BooleanVar] = {}

        display_values: list[str] = []
        for item in self.project_options:
            project_id = int(item["project_id"])
            project_name = str(item["project_name"])
            display = f"{project_name} (ID: {project_id})"
            self.project_id_by_display[display] = project_id
            display_values.append(display)

        if not display_values:
            raise ValueError("Brak projektów dostępnych do dotrenowania YOLO.")

        default_display = display_values[0]
        if initial_project_id is not None:
            for display in display_values:
                if self.project_id_by_display[display] == initial_project_id:
                    default_display = display
                    break

        self.project_var = tk.StringVar(value=default_display)
        selected_project = self._get_selected_project_option()
        self.model_path_var = tk.StringVar(value=str(selected_project["default_model"]))
        self.output_model_path_var = tk.StringVar(value="")
        self.epochs_var = tk.IntVar(value=30)
        self.image_size_var = tk.IntVar(value=640)
        self.batch_size_var = tk.IntVar(value=16)
        self.validation_percent_var = tk.IntVar(value=20)
        self.split_summary_var = TrStringVar(value="Trening: 80% | Walidacja: 20%")
        self.task_summary_var = TrStringVar(value="")
        self.device_options = ["Auto", "CPU"]
        if cuda_available:
            self.device_options.append(f"CUDA: {cuda_name or 'GPU 0'}")
        self.device_var = tk.StringVar(value="Auto")
        self._init_segment_options()
        self._build(display_values)
        self._refresh_tasks(force_apply_initial_selection=True)

    def _show_on_top(self) -> None:
        keep_window_on_top_while_visible(self)

    def _get_selected_project_option(self) -> dict[str, object]:
        selected_display = self.project_var.get()
        selected_id = self.project_id_by_display.get(selected_display)
        if selected_id is None:
            return self.project_options[0]
        for item in self.project_options:
            if int(item["project_id"]) == selected_id:
                return item
        return self.project_options[0]

    def _build(self, project_display_values: list[str]) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Projekt i taski do dotrenowania", style="SubHeader.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(body, text="Projekt").grid(row=1, column=0, sticky="w", pady=(12, 0))
        project_combo = ttk.Combobox(body, textvariable=self.project_var, values=project_display_values, state="readonly", width=42)
        project_combo.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        project_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_project_changed())

        ttk.Label(body, text="Taski użyte do dotrenowania").grid(row=3, column=0, columnspan=2, sticky="w", pady=(12, 4))
        self.task_list_frame = ttk.Frame(body)
        self.task_list_frame.grid(row=4, column=0, columnspan=2, sticky="ew")

        ttk.Label(body, textvariable=self.task_summary_var).grid(row=5, column=0, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(body, text="Wagi modelu do dotrenowania (.pt)").grid(row=6, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(body, textvariable=self.model_path_var, width=42).grid(row=7, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(body, text="Wybierz plik", command=self._browse_model).grid(row=7, column=1, padx=(8, 0))

        ttk.Label(body, text="Zapisz dotrenowany model .pt (opcjonalnie)").grid(row=8, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(body, textvariable=self.output_model_path_var, width=42).grid(row=9, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(body, text="Wybierz plik", command=self._browse_output_model).grid(row=9, column=1, padx=(8, 0))

        ttk.Label(body, text="Liczba epok").grid(row=10, column=0, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=1, to=10000, textvariable=self.epochs_var, width=10).grid(row=11, column=0, sticky="w", pady=(4, 0))
        ttk.Label(body, text="Rozmiar obrazu").grid(row=10, column=1, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=32, to=2048, increment=32, textvariable=self.image_size_var, width=10).grid(row=11, column=1, sticky="w", pady=(4, 0))
        self._build_segment_options(body, 12)

        ttk.Label(body, text="Batch size").grid(row=15, column=1, sticky="w", pady=(12, 0))
        ttk.Spinbox(body, from_=1, to=1024, textvariable=self.batch_size_var, width=10).grid(row=16, column=1, sticky="w", pady=(4, 0))
        ttk.Label(body, text="Urządzenie").grid(row=15, column=0, sticky="w", pady=(12, 0))
        ttk.Combobox(body, textvariable=self.device_var, values=self.device_options, state="readonly", width=28).grid(
            row=16, column=0, sticky="ew", pady=(4, 0)
        )

        ttk.Label(body, text="Dane walidacyjne (%)").grid(row=17, column=0, sticky="w", pady=(12, 0))
        validation_scale = tk.Scale(
            body,
            from_=1,
            to=99,
            orient="horizontal",
            variable=self.validation_percent_var,
            command=self._update_split_summary,
            showvalue=True,
        )
        validation_scale.grid(row=18, column=0, columnspan=2, sticky="ew")
        ttk.Label(body, textvariable=self.split_summary_var).grid(row=19, column=0, columnspan=2, sticky="w", pady=(4, 0))

        actions = ttk.Frame(body)
        actions.grid(row=20, column=0, columnspan=2, sticky="e", pady=(18, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Dotrenuj", style="Accent.TButton", command=self._save).pack(side="right")

    def _on_project_changed(self) -> None:
        selected_project = self._get_selected_project_option()
        self.model_path_var.set(str(selected_project["default_model"]))
        self._refresh_tasks(force_apply_initial_selection=False)

    def _refresh_tasks(self, force_apply_initial_selection: bool) -> None:
        for child in self.task_list_frame.winfo_children():
            child.destroy()

        selected_project = self._get_selected_project_option()
        selected_tasks = list(selected_project["tasks"])
        task_ids = [task.id for task in selected_tasks]
        apply_initial_selection = force_apply_initial_selection and bool(self.initial_task_ids)
        self.current_task_vars = {}
        for row_index, task in enumerate(selected_tasks):
            is_selected = task.id in self.initial_task_ids if apply_initial_selection else True
            variable = tk.BooleanVar(value=is_selected)
            self.current_task_vars[task.id] = variable
            ttk.Checkbutton(
                self.task_list_frame,
                text=f"{task.name}  |  obrazy: {task.image_count}  |  adnotacje: {task.annotation_count}",
                variable=variable,
            ).grid(row=row_index, column=0, sticky="w", pady=2)

        self.task_summary_var.set(f"Dostępne taski: {len(task_ids)}")

    def _browse_model(self) -> None:
        selected = filedialog.askopenfilename(parent=self, title="Wybierz model YOLO do dotrenowania", filetypes=[("Wagi YOLO", "*.pt"), ("Wszystkie", "*.*")])
        if selected:
            self.model_path_var.set(selected)

    def _browse_output_model(self) -> None:
        selected = filedialog.asksaveasfilename(
            parent=self,
            title="Zapisz dotrenowany model",
            defaultextension=".pt",
            filetypes=[("Wagi YOLO", "*.pt"), ("Wszystkie", "*.*")],
        )
        if selected:
            self.output_model_path_var.set(selected)

    def _update_split_summary(self, _value=None) -> None:
        validation_percent = int(self.validation_percent_var.get())
        self.split_summary_var.set(f"Trening: {100 - validation_percent}% | Walidacja: {validation_percent}%")

    def _save(self) -> None:
        selected_project = self._get_selected_project_option()
        task_ids = [task_id for task_id, variable in self.current_task_vars.items() if variable.get()]
        model_path = self.model_path_var.get().strip()
        output_model_path = self.output_model_path_var.get().strip()

        if not task_ids:
            messagebox.showwarning("Dotrenowanie YOLO", "Wybierz co najmniej jeden task do dotrenowania.", parent=self)
            return
        if not model_path:
            messagebox.showwarning("Dotrenowanie YOLO", "Wskaż model .pt do dotrenowania.", parent=self)
            return
        if self.epochs_var.get() < 1 or self.image_size_var.get() < 32 or self.batch_size_var.get() < 1:
            messagebox.showwarning("Dotrenowanie YOLO", "Podaj dodatnią liczbę epok, batch size i rozmiar obrazu co najmniej 32.", parent=self)
            return
        segment_epochs = self._segment_epochs("Dotrenowanie YOLO")
        if segment_epochs is None:
            return

        if output_model_path and not output_model_path.lower().endswith(".pt"):
            output_model_path = f"{output_model_path}.pt"

        self.result = {
            "project_id": int(selected_project["project_id"]),
            "task_ids": task_ids,
            "model_path": model_path,
            "output_model_path": output_model_path or None,
            "segment_epochs": segment_epochs,
            "epochs": int(self.epochs_var.get()),
            "image_size": int(self.image_size_var.get()),
            "batch_size": int(self.batch_size_var.get()),
            "validation_percent": int(self.validation_percent_var.get()),
            "device": "0" if self.device_var.get().startswith("CUDA") else ("cpu" if self.device_var.get() == "CPU" else "auto"),
        }
        self.destroy()


class ResumeYoloTrainingDialog(BaseDialog):
    """Paused (or cut off) YOLO trainings: choose one and run its next segment.

    ``discard_callback(session_dir)`` gives up a training and returns the updated list."""

    STATUS_TEXTS = {"paused": "wstrzymany", "running": "przerwany", "interrupted": "przerwany"}

    def __init__(
        self,
        parent: tk.Misc,
        sessions: list[dict[str, object]],
        cuda_available: bool,
        cuda_name: str = "",
        discard_callback=None,
    ) -> None:
        super().__init__(parent, "Wznów trening YOLO")
        self.sessions = list(sessions)
        self.discard_callback = discard_callback
        self.cuda_label = f"CUDA: {cuda_name or 'GPU 0'}" if cuda_available else None
        self.device_options = ["Auto", "CPU"] + ([self.cuda_label] if self.cuda_label else [])
        self.device_var = tk.StringVar(value="Auto")
        self.segment_epochs_var = tk.IntVar(value=10)
        self.batch_size_var = tk.IntVar(value=16)
        self.details_var = TrStringVar(value="")
        self._build()
        self._fill_tree()

    def _show_on_top(self) -> None:
        keep_window_on_top_while_visible(self)

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="Wstrzymane treningi YOLO", style="SubHeader.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            body,
            text=(
                "Trening wznawia się od ostatniej zapisanej epoki, z tym samym zbiorem danych, liczbą epok "
                "i harmonogramem uczenia. Przerwany = aplikacja zamknęła się albo wystąpił błąd w trakcie etapu."
            ),
            style="Muted.TLabel",
            wraplength=660,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(4, 10))

        tree_frame = ttk.Frame(body)
        tree_frame.grid(row=2, column=0, sticky="nsew")
        tree_frame.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            tree_frame,
            columns=("project", "progress", "status", "updated", "folder"),
            show="headings",
            height=8,
            selectmode="browse",
        )
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        for column, heading, width, anchor in (
            ("project", "Projekt", 170, "w"),
            ("progress", "Epoki", 80, "center"),
            ("status", "Stan", 90, "w"),
            ("updated", "Ostatnia zmiana", 140, "w"),
            ("folder", "Folder", 220, "w"),
        ):
            self.tree.heading(column, text=heading)
            self.tree.column(column, width=width, anchor=anchor)
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self._on_select())
        self.tree.bind("<Double-1>", lambda _event: self._save())

        ttk.Label(body, textvariable=self.details_var, style="Muted.TLabel", wraplength=660, justify="left").grid(
            row=3, column=0, sticky="w", pady=(8, 0)
        )
        options = ttk.Frame(body)
        options.grid(row=4, column=0, sticky="w", pady=(12, 0))
        ttk.Label(options, text="Epok w tym etapie").grid(row=0, column=0, sticky="w")
        self.segment_spinbox = ttk.Spinbox(options, from_=1, to=10000, textvariable=self.segment_epochs_var, width=8)
        self.segment_spinbox.grid(row=1, column=0, sticky="w", pady=(4, 0))
        ttk.Label(options, text="Batch size").grid(row=0, column=1, sticky="w", padx=(18, 0))
        ttk.Spinbox(options, from_=1, to=1024, textvariable=self.batch_size_var, width=8).grid(
            row=1, column=1, sticky="w", padx=(18, 0), pady=(4, 0)
        )
        ttk.Label(options, text="Urządzenie").grid(row=0, column=2, sticky="w", padx=(18, 0))
        ttk.Combobox(options, textvariable=self.device_var, values=self.device_options, state="readonly", width=28).grid(
            row=1, column=2, sticky="w", padx=(18, 0), pady=(4, 0)
        )

        actions = ttk.Frame(body)
        actions.grid(row=5, column=0, sticky="ew", pady=(18, 0))
        ttk.Button(actions, text="Porzuć trening", style="Danger.TButton", command=self._discard).pack(side="left")
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Wznów", style="Accent.TButton", command=self._save).pack(side="right")

    def _fill_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for index, session in enumerate(self.sessions):
            self.tree.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    str(session.get("project_name") or "-"),
                    f"{int(session.get('completed_epochs') or 0)}/{int(session.get('total_epochs') or 0)}",
                    tr(self.STATUS_TEXTS.get(str(session.get("status")), str(session.get("status") or ""))),
                    str(session.get("updated_at") or "").replace("T", " "),
                    Path(str(session.get("session_dir") or "")).name,
                ),
            )
        if self.sessions:
            self.tree.selection_set("0")
            self.tree.focus("0")
        self._on_select()

    def _selected_session(self) -> dict[str, object] | None:
        selection = self.tree.selection()
        if not selection:
            return None
        index = int(selection[0])
        return self.sessions[index] if 0 <= index < len(self.sessions) else None

    @staticmethod
    def _remaining_epochs(session: dict[str, object]) -> int:
        return max(1, int(session.get("total_epochs") or 0) - int(session.get("completed_epochs") or 0))

    def _on_select(self) -> None:
        session = self._selected_session()
        if session is None:
            self.details_var.set("")
            return
        remaining = self._remaining_epochs(session)
        segment = int(session.get("segment_epochs") or 0)
        self.segment_spinbox.configure(to=remaining)
        self.segment_epochs_var.set(min(segment, remaining) if segment > 0 else remaining)
        self.batch_size_var.set(int(session.get("batch_size") or 16))
        device = str(session.get("device") or "auto")
        self.device_var.set("CPU" if device == "cpu" else (self.cuda_label if device == "0" and self.cuda_label else "Auto"))
        self.details_var.set(
            f"Wagi startowe: {session.get('model_path') or '-'} | rozmiar obrazu: {int(session.get('image_size') or 0)} | "
            f"pozostało epok: {remaining}\nFolder: {session.get('session_dir')}"
        )

    def _discard(self) -> None:
        session = self._selected_session()
        if session is None or self.discard_callback is None:
            return
        if not messagebox.askyesno(
            "Porzuć trening",
            f"Porzucić trening projektu „{session.get('project_name') or '-'}” "
            f"({int(session.get('completed_epochs') or 0)}/{int(session.get('total_epochs') or 0)} epok)?\n\n"
            "Zostanie usunięty tylko checkpoint do wznowienia. Wytrenowane dotąd modele (last.pt, best.pt), "
            f"dataset i wyniki zostają w folderze:\n{session.get('session_dir')}",
            parent=self,
        ):
            return
        try:
            self.sessions = list(self.discard_callback(str(session.get("session_dir"))))
        except (OSError, ValueError) as error:
            messagebox.showerror("Porzuć trening", str(error), parent=self)
            return
        if not self.sessions:
            self.destroy()
            return
        self._fill_tree()

    def _save(self) -> None:
        session = self._selected_session()
        if session is None:
            messagebox.showwarning("Wznów trening YOLO", "Wybierz trening do wznowienia.", parent=self)
            return
        try:
            segment_epochs = int(self.segment_epochs_var.get())
            batch_size = int(self.batch_size_var.get())
        except (tk.TclError, ValueError):
            segment_epochs = batch_size = 0
        if segment_epochs < 1 or batch_size < 1:
            messagebox.showwarning("Wznów trening YOLO", "Podaj dodatnią liczbę epok w etapie i batch size.", parent=self)
            return
        device_label = self.device_var.get()
        self.result = {
            "session": session,
            "segment_epochs": min(segment_epochs, self._remaining_epochs(session)),
            "batch_size": batch_size,
            "device": "0" if device_label.startswith("CUDA") else ("cpu" if device_label == "CPU" else "auto"),
        }
        self.destroy()


def _remove_binding(widget: tk.Misc, sequence: str, funcid: str | None) -> None:
    """Remove one callback added with ``bind(..., add="+")`` and keep the widget's other callbacks
    for ``sequence`` (before Python 3.13 ``unbind(sequence, funcid)`` drops all of them)."""
    if not funcid:
        return
    try:
        script = widget.bind(sequence) or ""
        widget.bind(sequence, "\n".join(line for line in script.split("\n") if funcid not in line))
        widget.deletecommand(funcid)
    except tk.TclError:
        return


class TrainingProgressDialog(tk.Toplevel):
    """Training preview shown while a training runs in the background.

    Not a transient window, so it has its own minimize button and taskbar entry: it can be
    minimized on its own, and when the main window is minimized it is minimized with it (never
    withdrawn), so it can always be brought back from the taskbar.
    """

    def __init__(self, parent: tk.Misc, title: str) -> None:
        super().__init__(parent)
        self.title(title)
        self.resizable(True, True)
        self.protocol("WM_DELETE_WINDOW", self._handle_close)
        self.geometry("720x460")
        self.minsize(560, 360)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._minimized_with_parent = False
        self._state_before_parent_minimize = "normal"
        self._follow_parent_minimize(parent)
        self.after_idle(lambda: keep_window_on_top_while_visible(self))

        self.phase_var = TrStringVar(value="Przygotowanie treningu...")
        self.epoch_var = TrStringVar(value="Epoka: -")
        self.metrics_var = TrStringVar(value="Oczekiwanie na pierwsze metryki.")

        body = ttk.Frame(self, padding=18)
        body.grid(row=0, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(5, weight=1)
        ttk.Label(body, textvariable=self.phase_var, style="SubHeader.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(body, textvariable=self.epoch_var).grid(row=1, column=0, sticky="w", pady=(10, 4))
        self.progress = ttk.Progressbar(body, mode="determinate", maximum=1, value=0)
        self.progress.grid(row=2, column=0, sticky="ew")
        ttk.Label(body, textvariable=self.metrics_var, justify="left", wraplength=660).grid(row=3, column=0, sticky="w", pady=(8, 12))
        ttk.Label(body, text="Dziennik").grid(row=4, column=0, sticky="w")
        self.log = tk.Text(body, height=12, wrap="word", state="disabled")
        self.log.grid(row=5, column=0, sticky="nsew", pady=(4, 0))

        actions = ttk.Frame(body)
        actions.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        actions.columnconfigure(0, weight=1)
        ttk.Label(
            actions,
            text="Trening działa w tle - okno można zminimalizować i przywrócić z paska zadań.",
            style="Muted.TLabel",
            justify="left",
            wraplength=480,
        ).grid(row=0, column=0, sticky="w")
        ttk.Button(actions, text="Minimalizuj", command=self.minimize).grid(row=0, column=1, sticky="e", padx=(12, 0))

    def minimize(self) -> None:
        """Minimize on the user's request; restoring the main window does not bring it back."""
        try:
            self._minimized_with_parent = False
            self.iconify()
        except tk.TclError:
            return

    def minimize_with_parent(self) -> None:
        """Minimize because the main window is minimized; restore_with_parent brings it back."""
        try:
            if not self.winfo_exists():
                return
            state = self.state()
            if state in ("iconic", "withdrawn"):
                return
            self._state_before_parent_minimize = state
            self._minimized_with_parent = True
            self.iconify()
        except tk.TclError:
            return

    def restore_with_parent(self) -> None:
        try:
            if not self.winfo_exists():
                return
            state = self.state()
            minimized_with_parent = self._minimized_with_parent
            self._minimized_with_parent = False
            # A withdrawn window has no taskbar entry: always bring it back with the main window.
            if state == "withdrawn" or (minimized_with_parent and state == "iconic"):
                self.deiconify()
                if self._state_before_parent_minimize == "zoomed":
                    self.state("zoomed")
                self.lift()
        except tk.TclError:
            return

    def _follow_parent_minimize(self, parent: tk.Misc) -> None:
        """Minimize together with the main window and come back when it is restored."""

        # A binding on a toplevel also receives <Map>/<Unmap> of every widget inside it;
        # only the parent window itself counts.
        def is_parent_event(event) -> bool:
            return getattr(event, "widget", None) is parent

        # The main window also unmaps and maps again while it stays visible (its custom title bar
        # switches overrideredirect, which rebuilds the window): only a real minimize counts.
        def parent_is_minimized() -> bool:
            try:
                return parent.state() in ("iconic", "withdrawn")
            except tk.TclError:
                return False

        def on_parent_unmap(event) -> None:
            if is_parent_event(event) and parent_is_minimized():
                self.minimize_with_parent()

        def on_parent_map(event) -> None:
            if is_parent_event(event) and not parent_is_minimized():
                self.restore_with_parent()

        bindings = [
            ("<Unmap>", parent.bind("<Unmap>", on_parent_unmap, add="+")),
            ("<Map>", parent.bind("<Map>", on_parent_map, add="+")),
        ]

        def remove_parent_bindings(event) -> None:
            if getattr(event, "widget", None) is not self:
                return
            for sequence, funcid in bindings:
                _remove_binding(parent, sequence, funcid)

        self.bind("<Destroy>", remove_parent_bindings, add="+")

    def _handle_close(self) -> None:
        # Keep the progress window visible while wait_window is active.
        try:
            self.bell()
            self.deiconify()
            self.lift()
            self.focus_force()
        except tk.TclError:
            return

    def update_training(self, phase: str, completed: float, total: int, text: str | None) -> None:
        """``completed`` may be fractional (an epoch partly done); ``text=None`` only moves the bar."""
        safe_total = max(1, int(total))
        safe_completed = max(0.0, min(float(completed), float(safe_total)))
        self.phase_var.set(phase)
        percent = 100.0 * safe_completed / safe_total
        self.epoch_var.set(f"Postęp: {int(safe_completed)} / {safe_total} ({percent:.0f}%)")
        self.progress.configure(maximum=safe_total, value=safe_completed)
        if text is None:
            return
        self.metrics_var.set(text)
        self.append_log(f"{phase}: {text}")

    def append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def close(self) -> None:
        if self.winfo_exists():
            self.destroy()


class ModelInferenceDialog(BaseDialog):
    MODE_DEFAULTS = {
        "Klasyfikacja": {"input_width": 224, "input_height": 224, "confidence": 0.25, "iou": 0.45},
        "Detekcja obiektow": {"input_width": 640, "input_height": 640, "confidence": 0.25, "iou": 0.45},
        "Pose / Keypointy": {"input_width": 640, "input_height": 640, "confidence": 0.25, "iou": 0.45},
        "Segmentacja": {"input_width": 640, "input_height": 640, "confidence": 0.25, "iou": 0.45},
    }

    def __init__(
        self,
        parent: tk.Misc,
        available_modes: list[str],
        initial_config: dict[str, object] | None = None,
        title: str = "Uruchom model",
        confirm_text: str = "Uruchom model",
    ) -> None:
        super().__init__(parent, title)
        self.available_modes = available_modes
        self._confirm_text = confirm_text
        initial_config = dict(initial_config or {})
        self._preserve_initial_mode_defaults = bool(initial_config)
        requested_mode = str(initial_config.get("mode") or "").strip()
        first_mode = requested_mode if requested_mode in available_modes else (available_modes[0] if available_modes else "")
        defaults = self.MODE_DEFAULTS.get(first_mode, {"input_width": 640, "input_height": 640, "confidence": 0.25, "iou": 0.45})
        self.mode_var = tk.StringVar(value=first_mode)
        self.model_path_var = tk.StringVar(value=str(initial_config.get("model_path") or ""))
        runtime_label = AppService.MODEL_RUNTIME_OPTIONS.get(
            str(initial_config.get("runtime") or "auto").strip().casefold(),
            AppService.MODEL_RUNTIME_OPTIONS["auto"],
        )
        self.runtime_var = tk.StringVar(value=runtime_label)
        self.labels_path_var = tk.StringVar(value=str(initial_config.get("labels_path") or ""))
        self.input_width_var = tk.IntVar(value=int(initial_config.get("input_width") or defaults["input_width"]))
        self.input_height_var = tk.IntVar(value=int(initial_config.get("input_height") or defaults["input_height"]))
        self.confidence_var = tk.DoubleVar(value=float(initial_config.get("confidence_threshold") or defaults["confidence"]))
        self.iou_var = tk.DoubleVar(value=float(initial_config.get("iou_threshold") or defaults["iou"]))
        self.summary_var = TrStringVar(
            value="Wybierz model .onnx, .pt/.pth/.ts/.jit/.ckpt albo TensorFlow (.h5/.keras/.tflite lub katalog SavedModel). Plik klas jest opcjonalny - bez niego zostanie uzyta kolejnosc etykiet projektu."
        )
        self._build()
        self.model_path_var.trace_add("write", self._on_model_path_changed)

    def _build(self) -> None:
        container = ttk.Frame(self, padding=18)
        container.grid(sticky="nsew")
        container.columnconfigure(0, weight=1)

        ttk.Label(container, text="Tryb inferencji").grid(row=0, column=0, sticky="w")
        self.mode_combo = ttk.Combobox(
            container,
            textvariable=self.mode_var,
            values=self.available_modes,
            state="readonly",
            width=38,
        )
        self.mode_combo.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 12))
        self.mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_mode_changed())

        ttk.Label(container, text="Plik modelu").grid(row=2, column=0, sticky="w")
        ttk.Entry(container, textvariable=self.model_path_var, width=42).grid(row=3, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(container, text="Wybierz model", command=self._browse_model).grid(row=3, column=1, sticky="ew", padx=(8, 0))

        ttk.Label(container, text="Implementacja modelu").grid(row=4, column=0, sticky="w", pady=(12, 0))
        self.runtime_combo = ttk.Combobox(
            container,
            textvariable=self.runtime_var,
            values=AppService.get_model_runtime_labels_for_path(self.model_path_var.get().strip()),
            state="readonly",
            width=38,
        )
        self.runtime_combo.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.runtime_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_mode_changed())

        ttk.Label(container, text="Plik klas (opcjonalny)").grid(row=6, column=0, sticky="w", pady=(12, 0))
        ttk.Entry(container, textvariable=self.labels_path_var, width=42).grid(row=7, column=0, sticky="ew", pady=(4, 0))
        ttk.Button(container, text="Wybierz klasy", command=self._browse_labels).grid(row=7, column=1, sticky="ew", padx=(8, 0))

        size_frame = ttk.Frame(container)
        size_frame.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Label(size_frame, text="Input width").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(size_frame, from_=16, to=4096, textvariable=self.input_width_var, width=8).grid(row=0, column=1, padx=(8, 16))
        ttk.Label(size_frame, text="Input height").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(size_frame, from_=16, to=4096, textvariable=self.input_height_var, width=8).grid(row=0, column=3, padx=(8, 0))

        threshold_frame = ttk.Frame(container)
        threshold_frame.grid(row=9, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Label(threshold_frame, text="Confidence").grid(row=0, column=0, sticky="w")
        ttk.Entry(threshold_frame, textvariable=self.confidence_var, width=8).grid(row=0, column=1, padx=(8, 16))
        self.iou_label = ttk.Label(threshold_frame, text="IOU")
        self.iou_label.grid(row=0, column=2, sticky="w")
        self.iou_entry = ttk.Entry(threshold_frame, textvariable=self.iou_var, width=8)
        self.iou_entry.grid(row=0, column=3, padx=(8, 0))

        ttk.Label(container, textvariable=self.summary_var, justify="left", wraplength=420).grid(
            row=10,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(12, 0),
        )

        actions = ttk.Frame(container)
        actions.grid(row=11, column=0, columnspan=2, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(actions, text=self._confirm_text, style="Accent.TButton", command=self._save).grid(row=0, column=1)
        self._refresh_runtime_options()
        self._on_mode_changed()

    def _browse_model(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self,
            title="Wybierz model",
            filetypes=[("Modele inferencyjne", "*.onnx *.pt *.pth *.ts *.jit *.ckpt *.torchscript *.h5 *.keras *.tflite"), ("Wszystkie", "*.*")],
        )
        if selected:
            self.model_path_var.set(selected)

    def _browse_labels(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self,
            title="Wybierz plik klas",
            filetypes=[("Pliki tekstowe", "*.txt *.names"), ("Wszystkie", "*.*")],
        )
        if selected:
            self.labels_path_var.set(selected)

    def _on_model_path_changed(self, *_args) -> None:
        self._refresh_runtime_options()
        self._on_mode_changed()

    def _refresh_runtime_options(self) -> None:
        runtime_labels = AppService.get_model_runtime_labels_for_path(self.model_path_var.get().strip())
        current_runtime = self.runtime_var.get().strip()
        self.runtime_combo.configure(values=runtime_labels)
        if current_runtime not in runtime_labels:
            self.runtime_var.set(runtime_labels[0])

    def _on_mode_changed(self) -> None:
        mode = self.mode_var.get().strip()
        runtime_label = self.runtime_var.get().strip() or AppService.MODEL_RUNTIME_OPTIONS["auto"]
        defaults = self.MODE_DEFAULTS.get(mode)
        if defaults is not None and not self._preserve_initial_mode_defaults:
            self.input_width_var.set(int(defaults["input_width"]))
            self.input_height_var.set(int(defaults["input_height"]))
            self.confidence_var.set(float(defaults["confidence"]))
            self.iou_var.set(float(defaults["iou"]))
        self._preserve_initial_mode_defaults = False
        if mode == "Klasyfikacja":
            self.summary_var.set(
                f"Model zwroci jedna etykiete dla aktualnego obrazu. Wybrana implementacja: {runtime_label}."
            )
            self.iou_label.grid_remove()
            self.iou_entry.grid_remove()
        elif mode == "Pose / Keypointy":
            self.summary_var.set(
                f"Model zwroci keypointy dla aktualnego obrazu i zapisze je jako Point albo Skeleton. Wybrana implementacja: {runtime_label}."
            )
            self.iou_label.grid()
            self.iou_entry.grid()
        elif mode == "Segmentacja":
            self.summary_var.set(
                f"Model zwroci maske lub obrys dla aktualnego obrazu i zapisze go jako Polygon albo Segmentacja (maska). Wybrana implementacja: {runtime_label}."
            )
            self.iou_label.grid()
            self.iou_entry.grid()
        else:
            self.summary_var.set(
                f"Model zwroci bounding boxy dla aktualnego obrazu. Wybrana implementacja: {runtime_label}."
            )
            self.iou_label.grid()
            self.iou_entry.grid()

    def _save(self) -> None:
        model_path = self.model_path_var.get().strip()
        labels_path = self.labels_path_var.get().strip()
        if not self.mode_var.get().strip():
            messagebox.showwarning("Model", "Wybierz tryb inferencji.", parent=self)
            return
        if not model_path:
            messagebox.showwarning("Model", "Wybierz plik modelu.", parent=self)
            return
        if not Path(model_path).exists():
            messagebox.showwarning("Model", "Wybrany plik modelu nie istnieje.", parent=self)
            return
        if labels_path and not Path(labels_path).exists():
            messagebox.showwarning("Model", "Wybrany plik klas nie istnieje.", parent=self)
            return
        if self.input_width_var.get() < 16 or self.input_height_var.get() < 16:
            messagebox.showwarning("Model", "Input width i height musza byc dodatnie.", parent=self)
            return
        if not 0 <= float(self.confidence_var.get()) <= 1:
            messagebox.showwarning("Model", "Confidence musi byc w zakresie 0-1.", parent=self)
            return
        if self.mode_var.get() != "Klasyfikacja" and not 0 <= float(self.iou_var.get()) <= 1:
            messagebox.showwarning("Model", "IOU musi byc w zakresie 0-1.", parent=self)
            return

        self.result = {
            "mode": self.mode_var.get().strip(),
            "model_path": model_path,
            "runtime": AppService.get_model_runtime_key_from_label(self.runtime_var.get().strip()),
            "labels_path": labels_path or None,
            "input_width": int(self.input_width_var.get()),
            "input_height": int(self.input_height_var.get()),
            "confidence_threshold": float(self.confidence_var.get()),
            "iou_threshold": float(self.iou_var.get()),
        }
        self.destroy()


def auto_label_target_indexes(
    annotated: list[bool],
    current_index: int,
    scope: str,
    skip_annotated: bool,
) -> list[int]:
    """Indexes of task images to auto-label.

    ``annotated[i]`` says whether image ``i`` (in the order shown in the task view) already has
    annotations; ``scope`` is ``"from_current"`` (current image to the end) or ``"all"``.
    """
    start = max(0, min(int(current_index), len(annotated) - 1)) if scope == "from_current" and annotated else 0
    return [index for index in range(start, len(annotated)) if not (skip_annotated and annotated[index])]


class AutoLabelScopeDialog(BaseDialog):
    """Which task images an auto-labeling run covers; the result holds the chosen image indexes."""

    def __init__(self, parent: tk.Misc, annotated: list[bool], current_index: int) -> None:
        super().__init__(parent, "Autoadnotacja taska")
        self.annotated = list(annotated)
        self.current_index = max(0, min(int(current_index), len(self.annotated) - 1)) if self.annotated else 0
        self.scope_var = tk.StringVar(value="from_current")
        self.skip_annotated_var = tk.BooleanVar(value=False)
        self.summary_var = TrStringVar()
        self._build()
        self._update_summary()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=18)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)
        ttk.Label(body, text="Zakres zdjęć", style="SubHeader.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))
        total = len(self.annotated)
        ttk.Radiobutton(
            body,
            text=f"Od bieżącego zdjęcia ({self.current_index + 1}/{total}) do końca taska",
            value="from_current",
            variable=self.scope_var,
            command=self._update_summary,
        ).grid(row=1, column=0, sticky="w")
        ttk.Radiobutton(
            body,
            text=f"Cały task ({total} zdjęć)",
            value="all",
            variable=self.scope_var,
            command=self._update_summary,
        ).grid(row=2, column=0, sticky="w", pady=(4, 0))
        ttk.Checkbutton(
            body,
            text="Pomiń zdjęcia, które mają już adnotacje",
            variable=self.skip_annotated_var,
            command=self._update_summary,
        ).grid(row=3, column=0, sticky="w", pady=(12, 0))
        ttk.Label(
            body,
            text="Na przetwarzanych zdjęciach poprzednie predykcje modelu są zastępowane nowymi, ręczne adnotacje zostają.",
            style="Muted.TLabel",
            wraplength=420,
            justify="left",
        ).grid(row=4, column=0, sticky="w", pady=(10, 0))
        ttk.Label(body, textvariable=self.summary_var, style="SubHeader.TLabel").grid(row=5, column=0, sticky="w", pady=(12, 0))
        actions = ttk.Frame(body)
        actions.grid(row=6, column=0, sticky="e", pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="right", padx=(8, 0))
        ttk.Button(actions, text="Uruchom", style="Accent.TButton", command=self._save).pack(side="right")
        self.bind("<Return>", lambda _event: self._save())
        self.bind("<Escape>", lambda _event: self._close())

    def _selected_indexes(self) -> list[int]:
        return auto_label_target_indexes(
            self.annotated,
            self.current_index,
            self.scope_var.get(),
            bool(self.skip_annotated_var.get()),
        )

    def _update_summary(self) -> None:
        self.summary_var.set(f"Zdjęcia do przetworzenia: {len(self._selected_indexes())}")

    def _save(self) -> None:
        indexes = self._selected_indexes()
        if not indexes:
            messagebox.showinfo("Autoadnotacja taska", "Brak zdjęć do przetworzenia w wybranym zakresie.", parent=self)
            return
        self.result = {
            "scope": self.scope_var.get(),
            "skip_annotated": bool(self.skip_annotated_var.get()),
            "indexes": indexes,
        }
        self.destroy()


class CreateTaskDialog(BaseDialog):
    VIDEO_PREVIEWS_PER_PAGE = 10

    IMPORT_SOURCE_OPTIONS = {
        "Folder ze zdjęciami": "folder",
        "Dataset z etykietami": "dataset",
        "Pojedyncze zdjęcia": "images",
        "Plik wideo": "video",
    }

    def __init__(self, parent: tk.Misc, initial_config: dict[str, object] | None = None) -> None:
        super().__init__(parent, "Nowy task")
        self.resizable(True, True)
        self.geometry("700x380")
        self.minsize(620, 340)
        initial_config = dict(initial_config or {})
        default_source_type = next(iter(self.IMPORT_SOURCE_OPTIONS))
        requested_source_type = str(initial_config.get("source_type") or "").strip()
        initial_source_type = requested_source_type if requested_source_type in self.IMPORT_SOURCE_OPTIONS else default_source_type
        requested_dataset_format = str(initial_config.get("dataset_format") or "").strip()
        initial_dataset_format = (
            requested_dataset_format
            if requested_dataset_format in AppService.DATASET_IMPORT_FORMATS
            else (AppService.DATASET_IMPORT_FORMATS[0] if AppService.DATASET_IMPORT_FORMATS else "")
        )
        try:
            requested_stride = int(initial_config.get("frame_stride") or 30)
        except (TypeError, ValueError):
            requested_stride = 30
        initial_stride = requested_stride if requested_stride >= 1 else 30

        self.name_var = tk.StringVar()
        self.source_path_var = tk.StringVar(value=str(initial_config.get("source_path") or ""))
        self.source_type_var = tk.StringVar(value=initial_source_type)
        self.dataset_format_var = tk.StringVar(value=initial_dataset_format)
        self.frame_stride_var = tk.IntVar(value=initial_stride)
        self.images: list[str] = []
        configured_source_paths = initial_config.get("source_paths")
        self.source_paths: list[str] = [
            str(path).strip()
            for path in (configured_source_paths if isinstance(configured_source_paths, list) else [])
            if str(path).strip()
        ]
        # Keep backward compatibility with older session payloads that stored only one source path.
        if not self.source_paths and self.source_path_var.get().strip() and self._current_import_mode() in {"folder", "video"}:
            self.source_paths = [self.source_path_var.get().strip()]
        self.selection_summary_var = TrStringVar(value="Nie wybrano jeszcze źródła danych.")
        self._video_preview_canvas: tk.Canvas | None = None
        self._video_preview_list_frame: ttk.Frame | None = None
        self._video_preview_window_id: int | None = None
        self._video_preview_photos: list[object] = []
        self._video_preview_page = 0
        self._video_preview_page_var = TrStringVar()
        self._build()

    def _build(self) -> None:
        container = ttk.Frame(self, padding=18)
        container.grid(sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=0)

        ttk.Label(container, text="Nazwa taska").grid(row=0, column=0, sticky="w")
        ttk.Entry(container, textvariable=self.name_var, width=40).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 12))

        ttk.Label(container, text="Źródło importu").grid(row=2, column=0, columnspan=2, sticky="w")
        self.source_type_combo = ttk.Combobox(
            container,
            textvariable=self.source_type_var,
            values=list(self.IMPORT_SOURCE_OPTIONS.keys()),
            state="readonly",
            width=38,
        )
        self.source_type_combo.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 12))
        self.source_type_combo.bind("<<ComboboxSelected>>", lambda _event: self._update_source_mode())

        self.source_label = ttk.Label(container, text="Folder z obrazami lub datasetem")
        self.source_label.grid(row=4, column=0, sticky="w")
        self.source_entry = ttk.Entry(container, textvariable=self.source_path_var, width=40)
        self.source_entry.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        self.source_button = ttk.Button(container, text="Wybierz", command=self._browse_source)
        self.source_button.grid(row=5, column=1, sticky="ew", padx=(8, 0))

        self.images_button = ttk.Button(container, text="Wybierz zdjęcia", command=self._browse_images)
        self.images_button.grid(row=6, column=1, sticky="ew", padx=(8, 0), pady=(12, 0))
        self.images_summary = ttk.Label(container, textvariable=self.selection_summary_var, justify="left", wraplength=320)
        self.images_summary.grid(row=6, column=0, sticky="ew", pady=(12, 0))

        self.video_list_wrap = ttk.LabelFrame(container, text="Wybrane pliki wideo", padding=8)
        self.video_list_wrap.grid(row=7, column=0, columnspan=2, sticky="nsew", pady=(12, 0))
        self.video_list_wrap.columnconfigure(0, weight=1)
        self.video_list_wrap.rowconfigure(0, weight=1)

        self._video_preview_canvas = tk.Canvas(self.video_list_wrap, highlightthickness=0, height=180)
        self._video_preview_canvas.grid(row=0, column=0, sticky="nsew")
        video_scrollbar = ttk.Scrollbar(self.video_list_wrap, orient="vertical", command=self._video_preview_canvas.yview)
        video_scrollbar.grid(row=0, column=1, sticky="ns")
        self._video_preview_canvas.configure(yscrollcommand=video_scrollbar.set)

        self._video_preview_list_frame = ttk.Frame(self._video_preview_canvas)
        self._video_preview_window_id = self._video_preview_canvas.create_window(
            (0, 0),
            window=self._video_preview_list_frame,
            anchor="nw",
        )
        self._video_preview_list_frame.bind("<Configure>", self._on_video_preview_list_configure)
        self._video_preview_canvas.bind("<Configure>", self._on_video_preview_canvas_configure)

        video_preview_navigation = ttk.Frame(self.video_list_wrap)
        video_preview_navigation.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        video_preview_navigation.columnconfigure(1, weight=1)
        self._video_preview_previous_button = ttk.Button(
            video_preview_navigation,
            text="Poprzednie",
            command=lambda: self._change_video_preview_page(-1),
        )
        self._video_preview_previous_button.grid(row=0, column=0, sticky="w")
        ttk.Label(video_preview_navigation, textvariable=self._video_preview_page_var).grid(row=0, column=1)
        self._video_preview_next_button = ttk.Button(
            video_preview_navigation,
            text="Nastepne",
            command=lambda: self._change_video_preview_page(1),
        )
        self._video_preview_next_button.grid(row=0, column=2, sticky="e")

        self.dataset_format_label = ttk.Label(container, text="Format datasetu")
        self.dataset_format_combo = ttk.Combobox(
            container,
            textvariable=self.dataset_format_var,
            values=AppService.DATASET_IMPORT_FORMATS,
            state="readonly",
            width=38,
        )
        self.dataset_format_label.grid(row=7, column=0, sticky="w", pady=(12, 0))
        self.dataset_format_combo.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(4, 0))

        self.frame_stride_label = ttk.Label(container, text="Zapisz co N-tą klatkę")
        self.frame_stride_spinbox = ttk.Spinbox(container, from_=1, to=500, textvariable=self.frame_stride_var, width=10)
        self.frame_stride_label.grid(row=10, column=0, sticky="w", pady=(12, 0))
        self.frame_stride_spinbox.grid(row=10, column=1, sticky="w", pady=(12, 0))

        actions = ttk.Frame(container)
        actions.grid(row=11, column=0, columnspan=2, pady=(16, 0))
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Utwórz task", style="Accent.TButton", command=self._save).pack(side="left")

        self._update_source_mode()

    def _on_video_preview_list_configure(self, _event: tk.Event) -> None:
        if self._video_preview_canvas is None:
            return
        self._video_preview_canvas.configure(scrollregion=self._video_preview_canvas.bbox("all"))

    def _on_video_preview_canvas_configure(self, event: tk.Event) -> None:
        if self._video_preview_canvas is None or self._video_preview_window_id is None:
            return
        self._video_preview_canvas.itemconfigure(self._video_preview_window_id, width=event.width)

    def _build_video_thumbnail(self, video_path: str, size: tuple[int, int] = (128, 72)):
        if Image is None or ImageTk is None or ImageOps is None or cv2 is None:
            return None

        capture = cv2.VideoCapture(video_path)
        try:
            if not capture.isOpened():
                return None
            success, frame = capture.read()
            if not success or frame is None:
                return None
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(frame_rgb)
            image = ImageOps.contain(image, size)
            return ImageTk.PhotoImage(image)
        except Exception:
            return None
        finally:
            capture.release()

    def _release_video_preview_photos(self) -> None:
        for photo in self._video_preview_photos:
            try:
                self.tk.call("image", "delete", str(photo))
            except tk.TclError:
                pass
        self._video_preview_photos = []

    def _change_video_preview_page(self, page_change: int) -> None:
        total_pages = max(1, (len(self.source_paths) + self.VIDEO_PREVIEWS_PER_PAGE - 1) // self.VIDEO_PREVIEWS_PER_PAGE)
        self._video_preview_page = max(0, min(self._video_preview_page + page_change, total_pages - 1))
        self._refresh_video_previews()

    def _refresh_video_previews(self) -> None:
        if self._video_preview_list_frame is None:
            return

        self._release_video_preview_photos()
        for child in self._video_preview_list_frame.winfo_children():
            child.destroy()

        if not self.source_paths:
            self._video_preview_page = 0
            self._video_preview_page_var.set("Strona 0 z 0")
            self._video_preview_previous_button.state(["disabled"])
            self._video_preview_next_button.state(["disabled"])
            ttk.Label(
                self._video_preview_list_frame,
                text="Brak wybranych plików wideo.",
            ).grid(row=0, column=0, sticky="w")
            return

        total_pages = (len(self.source_paths) + self.VIDEO_PREVIEWS_PER_PAGE - 1) // self.VIDEO_PREVIEWS_PER_PAGE
        self._video_preview_page = min(self._video_preview_page, total_pages - 1)
        first_index = self._video_preview_page * self.VIDEO_PREVIEWS_PER_PAGE
        video_paths = self.source_paths[first_index : first_index + self.VIDEO_PREVIEWS_PER_PAGE]
        self._video_preview_page_var.set(f"Strona {self._video_preview_page + 1} z {total_pages}")
        self._video_preview_previous_button.state(["!disabled"] if self._video_preview_page else ["disabled"])
        self._video_preview_next_button.state(["!disabled"] if self._video_preview_page < total_pages - 1 else ["disabled"])

        for index, video_path in enumerate(video_paths):
            row = ttk.Frame(self._video_preview_list_frame, padding=(0, 0, 0, 8))
            row.grid(row=index, column=0, sticky="ew")
            row.columnconfigure(1, weight=1)

            thumbnail = self._build_video_thumbnail(video_path)
            thumb_holder = tk.Canvas(row, width=128, height=72, background="#0f172a", highlightthickness=0)
            if thumbnail is not None:
                thumb_holder.create_image(64, 36, image=thumbnail)
                self._video_preview_photos.append(thumbnail)
            else:
                thumb_holder.create_text(64, 36, text="Brak\nminiatury", fill="#f8fafc", justify="center")
            thumb_holder.grid(row=0, column=0, rowspan=2, sticky="w")

            ttk.Label(row, text=Path(video_path).name, style="SubHeader.TLabel").grid(row=0, column=1, sticky="w", padx=(10, 0))
            ttk.Label(row, text=video_path, foreground="#64748b", wraplength=420).grid(row=1, column=1, sticky="w", padx=(10, 0))
            ttk.Button(row, text="Usun", width=8, command=lambda value=video_path: self._remove_video_source(value)).grid(
                row=0,
                column=2,
                rowspan=2,
                sticky="e",
                padx=(10, 0),
            )

    def destroy(self) -> None:
        self._release_video_preview_photos()
        super().destroy()

    def _remove_video_source(self, video_path: str) -> None:
        if not self.source_paths:
            return

        try:
            target_normalized = str(Path(video_path).resolve())
        except Exception:
            target_normalized = str(video_path).strip()

        remaining_paths: list[str] = []
        removed = False
        for candidate in self.source_paths:
            try:
                normalized = str(Path(candidate).resolve())
            except Exception:
                normalized = str(candidate).strip()
            if not removed and normalized == target_normalized:
                removed = True
                continue
            remaining_paths.append(candidate)

        if not removed:
            return

        self.source_paths = remaining_paths
        self.source_path_var.set(self.source_paths[0] if self.source_paths else "")
        self._update_source_mode()

    def _browse_source(self) -> None:
        mode = self._current_import_mode()
        if mode == "video":
            selected = filedialog.askopenfilenames(
                parent=self,
                title="Wybierz pliki wideo",
                filetypes=[("Wideo", "*.mp4 *.avi *.mov *.mkv *.webm"), ("Wszystkie", "*.*")],
            )
            if not selected:
                return
            self.source_paths = self._merge_unique_paths(self.source_paths, list(selected))
            self.source_path_var.set(self.source_paths[0] if self.source_paths else "")
            if not self.name_var.get().strip() and self.source_paths:
                self.name_var.set(Path(self.source_paths[0]).stem)
            self._update_source_mode()
            return

        if mode == "folder":
            directory = filedialog.askdirectory(
                parent=self,
                title="Wybierz folder ze zdjęciami",
            )
            if not directory:
                return
            self.source_paths = self._merge_unique_paths(self.source_paths, [directory])
            self.source_path_var.set(self.source_paths[0] if self.source_paths else "")
            if not self.name_var.get().strip() and self.source_paths:
                self.name_var.set(Path(self.source_paths[0]).name)
            self._update_source_mode()
            return

        directory = filedialog.askdirectory(
            parent=self,
            title="Wybierz folder datasetu",
        )
        if not directory:
            return
        self.source_paths = []
        self.source_path_var.set(directory)
        if not self.name_var.get().strip():
            self.name_var.set(Path(directory).name)
        self._update_source_mode()

    def _clear_selection(self) -> None:
        mode = self._current_import_mode()
        if mode == "images":
            self.images = []
        elif mode in {"folder", "video"}:
            self.source_paths = []
            self.source_path_var.set("")
        elif mode == "dataset":
            self.source_path_var.set("")
        self._update_source_mode()

    def _merge_unique_paths(self, existing: list[str], incoming: list[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for raw_path in [*existing, *incoming]:
            candidate = str(raw_path).strip()
            if not candidate:
                continue
            normalized = str(Path(candidate).resolve())
            if normalized in seen:
                continue
            seen.add(normalized)
            merged.append(candidate)
        return merged

    def _browse_images(self) -> None:
        selected = filedialog.askopenfilenames(
            parent=self,
            title="Wybierz zdjęcia do taska",
            filetypes=[("Obrazy", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"), ("Wszystkie", "*.*")],
        )
        if not selected:
            return
        self.images = self._merge_unique_paths(self.images, list(selected))
        if not self.name_var.get().strip() and self.images:
            first_parent = Path(self.images[0]).parent.name
            self.name_var.set(first_parent or "task")
        self._update_source_mode()

    def _current_import_mode(self) -> str:
        return self.IMPORT_SOURCE_OPTIONS.get(self.source_type_var.get(), "folder")

    def _update_source_mode(self) -> None:
        mode = self._current_import_mode()
        folder_mode = mode == "folder"
        dataset_mode = mode == "dataset"
        image_mode = mode == "images"
        video_mode = mode == "video"

        if video_mode:
            source_label_text = "Pliki wideo"
        elif dataset_mode:
            source_label_text = "Folder datasetu"
        else:
            source_label_text = "Foldery ze zdjęciami"
        self.source_label.configure(text=source_label_text)
        self.source_entry.state(["!disabled"] if dataset_mode else ["disabled"])
        self.source_button.state(["!disabled"] if not image_mode else ["disabled"])
        self.images_button.state(["!disabled"])
        if dataset_mode:
            self.dataset_format_label.grid()
            self.dataset_format_combo.grid()
        else:
            self.dataset_format_label.grid_remove()
            self.dataset_format_combo.grid_remove()

        if video_mode:
            self.source_button.configure(text="Dodaj wideo")
            self.images_button.configure(text="Wyczyść wybór", command=self._clear_selection)
            self.frame_stride_label.grid()
            self.frame_stride_spinbox.grid()
            self.video_list_wrap.grid()
            self._refresh_video_previews()
        elif folder_mode:
            self.source_button.configure(text="Dodaj folder")
            self.images_button.configure(text="Wyczyść wybór", command=self._clear_selection)
            self.frame_stride_label.grid_remove()
            self.frame_stride_spinbox.grid_remove()
            self.video_list_wrap.grid_remove()
        elif dataset_mode:
            self.source_button.configure(text="Wybierz folder")
            self.images_button.configure(text="Wyczyść wybór", command=self._clear_selection)
            self.frame_stride_label.grid_remove()
            self.frame_stride_spinbox.grid_remove()
            self.video_list_wrap.grid_remove()
        else:
            self.source_button.configure(text="Wybierz folder")
            self.images_button.configure(text="Dodaj zdjęcia", command=self._browse_images)
            self.frame_stride_label.grid_remove()
            self.frame_stride_spinbox.grid_remove()
            self.video_list_wrap.grid_remove()

        if folder_mode:
            if self.source_paths:
                folder_names = ", ".join(Path(path).name for path in self.source_paths[:2])
                suffix = "" if len(self.source_paths) <= 2 else f" i jeszcze {len(self.source_paths) - 2}"
                self.selection_summary_var.set(f"Wybrano {len(self.source_paths)} foldery: {folder_names}{suffix}")
            else:
                self.selection_summary_var.set("Dodaj jeden lub więcej folderów ze zdjęciami bez etykiet.")
            return

        if dataset_mode:
            if self.source_path_var.get().strip():
                self.selection_summary_var.set(
                    f"Dataset: {Path(self.source_path_var.get().strip()).name} | format: {self.dataset_format_var.get()}"
                )
            else:
                self.selection_summary_var.set("Wybierz folder datasetu i format importu etykiet.")
            return

        if image_mode:
            if self.images:
                first_names = ", ".join(Path(path).name for path in self.images[:2])
                suffix = "" if len(self.images) <= 2 else f" i jeszcze {len(self.images) - 2}"
                self.selection_summary_var.set(f"Wybrano {len(self.images)} zdjęć: {first_names}{suffix}")
            else:
                self.selection_summary_var.set("Dodaj pojedyncze zdjęcia do zaimportowania.")
            return

        if self.source_paths:
            video_names = ", ".join(Path(path).name for path in self.source_paths[:2])
            suffix = "" if len(self.source_paths) <= 2 else f" i jeszcze {len(self.source_paths) - 2}"
            self.selection_summary_var.set(f"Wybrano {len(self.source_paths)} pliki wideo: {video_names}{suffix}")
        else:
            self.selection_summary_var.set("Dodaj jeden lub więcej plików wideo i ustaw odstęp między klatkami.")

    def _save(self) -> None:
        if not self.name_var.get().strip():
            messagebox.showwarning("Brak danych", "Podaj nazwę taska.", parent=self)
            return
        import_mode = self._current_import_mode()
        source_path = self.source_path_var.get().strip()
        image_paths = list(self.images)
        folder_paths = list(self.source_paths)
        video_paths = list(self.source_paths)
        if import_mode == "folder" and source_path and not folder_paths:
            folder_paths = [source_path]
        if import_mode == "video" and source_path and not video_paths:
            video_paths = [source_path]
        if import_mode == "folder" and not folder_paths:
            messagebox.showwarning("Brak danych", "Wybierz przynajmniej jeden folder ze zdjęciami.", parent=self)
            return
        if import_mode == "dataset" and not source_path:
            messagebox.showwarning("Brak danych", "Wybierz folder datasetu.", parent=self)
            return
        if import_mode == "dataset" and not self.dataset_format_var.get().strip():
            messagebox.showwarning("Brak danych", "Wybierz format datasetu do importu etykiet.", parent=self)
            return
        if import_mode == "images" and not image_paths:
            messagebox.showwarning("Brak danych", "Wybierz przynajmniej jedno zdjęcie.", parent=self)
            return
        if import_mode == "video" and not video_paths:
            messagebox.showwarning("Brak danych", "Wybierz przynajmniej jeden plik wideo.", parent=self)
            return
        if import_mode == "video" and self.frame_stride_var.get() < 1:
            messagebox.showwarning("Brak danych", "Odstęp między klatkami musi być dodatni.", parent=self)
            return
        self.result = {
            "task_name": self.name_var.get().strip(),
            "import_mode": import_mode,
            "dataset_folder": source_path if import_mode == "dataset" else (folder_paths[0] if folder_paths else ""),
            "dataset_folders": folder_paths if import_mode == "folder" else [],
            "dataset_format": self.dataset_format_var.get().strip() if import_mode == "dataset" else "",
            "image_paths": image_paths,
            "video_path": video_paths[0] if video_paths else "",
            "video_paths": video_paths if import_mode == "video" else [],
            "frame_stride": int(self.frame_stride_var.get()),
            "dialog_state": {
                "source_type": self.source_type_var.get().strip(),
                "source_path": source_path if import_mode == "dataset" else (folder_paths[0] if folder_paths else ""),
                "source_paths": folder_paths if import_mode == "folder" else (video_paths if import_mode == "video" else []),
                "dataset_format": self.dataset_format_var.get().strip(),
                "frame_stride": int(self.frame_stride_var.get()),
            },
        }
        self.destroy()


class MoveTaskDialog(BaseDialog):
    def __init__(
        self,
        parent: tk.Misc,
        tasks: list[tuple[int, str]],
        target_projects: list[tuple[int, str]],
        selected_task_id: int | None = None,
    ) -> None:
        super().__init__(parent, "Przenieś task")
        self.tasks = tasks
        self.target_projects = target_projects
        selected_task_name = next((name for task_id, name in tasks if task_id == selected_task_id), "")
        self.task_var = tk.StringVar(value=selected_task_name or (tasks[0][1] if tasks else ""))
        self.target_var = tk.StringVar(value=target_projects[0][1] if target_projects else "")
        self._build()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=16)
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Task do przeniesienia").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            body,
            textvariable=self.task_var,
            values=[name for _, name in self.tasks],
            state="readonly",
            width=44,
        ).grid(row=1, column=0, sticky="ew", pady=(4, 12))
        ttk.Label(body, text="Projekt docelowy").grid(row=2, column=0, sticky="w")
        ttk.Combobox(
            body,
            textvariable=self.target_var,
            values=[name for _, name in self.target_projects],
            state="readonly",
            width=44,
        ).grid(row=3, column=0, sticky="ew", pady=(4, 12))

        actions = ttk.Frame(body)
        actions.grid(row=4, column=0, sticky="e")
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="left")
        ttk.Button(actions, text="Przenieś", style="Accent.TButton", command=self._save).pack(side="left", padx=(8, 0))

    def _save(self) -> None:
        task_id = next((item_id for item_id, name in self.tasks if name == self.task_var.get()), None)
        target_project_id = next(
            (item_id for item_id, name in self.target_projects if name == self.target_var.get()),
            None,
        )
        if task_id is None or target_project_id is None:
            messagebox.showwarning("Przenoszenie taska", "Wybierz task i projekt docelowy.", parent=self)
            return
        self.result = {"task_id": task_id, "target_project_id": target_project_id}
        self.destroy()


class MoveImageTargetDialog(BaseDialog):
    """Pick the project and task that "move image" sends images to.

    ``targets`` holds ``(project_id, project_name, [(task_id, task_name, image_count), ...])``.
    The result is ``{"project_id": int, "task_id": int | None, "new_task_name": str | None}``;
    ``task_id`` is ``None`` when a new task should be created with ``new_task_name``.
    """

    NEW_TASK_LABEL = "+ Nowy task..."

    def __init__(
        self,
        parent: tk.Misc,
        source_project_name: str,
        targets: list[tuple[int, str, list[tuple[int, str, int]]]],
        current_project_id: int | None = None,
        current_task_id: int | None = None,
        confirm_text: str = "Zapisz cel",
    ) -> None:
        super().__init__(parent, "Cel przenoszenia zdjęć")
        self.source_project_name = source_project_name
        self.targets = targets
        self.confirm_text = confirm_text
        project_index = next(
            (index for index, (project_id, _name, _tasks) in enumerate(targets) if project_id == current_project_id),
            0,
        )
        self.project_var = tk.StringVar()
        self.task_var = tk.StringVar()
        self.new_task_name_var = tk.StringVar(value=f"Przeniesione z {source_project_name}")
        self._initial_task_id = current_task_id
        self._build()
        self.project_combo.current(project_index)
        self._on_project_selected()

    def _build(self) -> None:
        body = ttk.Frame(self, padding=(22, 20))
        body.grid(sticky="nsew")
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Dokąd przenosić zdjęcia?", style="SubHeader.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            body,
            text=(
                f"Wybrany cel zostanie zapamiętany dla projektu '{self.source_project_name}' - kolejne zdjęcia "
                "będą przenoszone od razu jednym kliknięciem. Cel zmienisz przyciskiem z ołówkiem obok."
            ),
            wraplength=420,
            justify="left",
            style="Muted.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 16))

        ttk.Label(body, text="Projekt docelowy").grid(row=2, column=0, sticky="w")
        self.project_combo = ttk.Combobox(
            body,
            textvariable=self.project_var,
            values=[name for _project_id, name, _tasks in self.targets],
            state="readonly",
            width=46,
        )
        self.project_combo.grid(row=3, column=0, sticky="ew", pady=(4, 12))
        self.project_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_project_selected())

        ttk.Label(body, text="Task docelowy").grid(row=4, column=0, sticky="w")
        self.task_combo = ttk.Combobox(body, textvariable=self.task_var, state="readonly", width=46)
        self.task_combo.grid(row=5, column=0, sticky="ew", pady=(4, 12))
        self.task_combo.bind("<<ComboboxSelected>>", lambda _event: self._on_task_selected())

        self.new_task_label = ttk.Label(body, text="Nazwa nowego taska")
        self.new_task_label.grid(row=6, column=0, sticky="w")
        self.new_task_entry = ttk.Entry(body, textvariable=self.new_task_name_var, width=48)
        self.new_task_entry.grid(row=7, column=0, sticky="ew", pady=(4, 12))

        ttk.Label(
            body,
            text="Brakujące etykiety zostaną dodane do projektu docelowego.",
            style="Muted.TLabel",
        ).grid(row=8, column=0, sticky="w", pady=(0, 16))

        actions = ttk.Frame(body)
        actions.grid(row=9, column=0, sticky="e")
        ttk.Button(actions, text="Anuluj", command=self._close).pack(side="left")
        ttk.Button(actions, text=self.confirm_text, style="Accent.TButton", command=self._save).pack(side="left", padx=(8, 0))
        self.bind("<Return>", lambda _event: self._save())
        self.bind("<Escape>", lambda _event: self._close())

    def _current_tasks(self) -> list[tuple[int, str, int]]:
        index = self.project_combo.current()
        if index < 0 or index >= len(self.targets):
            return []
        return self.targets[index][2]

    def _on_project_selected(self) -> None:
        tasks = self._current_tasks()
        self.task_combo.configure(
            values=[f"{name}  ({image_count} obr.)" for _task_id, name, image_count in tasks] + [self.NEW_TASK_LABEL]
        )
        task_index = next(
            (index for index, (task_id, _name, _count) in enumerate(tasks) if task_id == self._initial_task_id),
            None,
        )
        if task_index is None:
            # Default to the first existing task; a project without tasks starts on "new task".
            task_index = 0
        self._initial_task_id = None
        self.task_combo.current(task_index)
        self._on_task_selected()

    def _is_new_task_selected(self) -> bool:
        return self.task_combo.current() >= len(self._current_tasks())

    def _on_task_selected(self) -> None:
        if self._is_new_task_selected():
            self.new_task_label.grid()
            self.new_task_entry.grid()
            self.new_task_entry.focus_set()
            self.new_task_entry.select_range(0, "end")
        else:
            self.new_task_label.grid_remove()
            self.new_task_entry.grid_remove()

    def _save(self) -> None:
        project_index = self.project_combo.current()
        if project_index < 0 or project_index >= len(self.targets):
            messagebox.showwarning("Przenoszenie zdjęć", "Wybierz projekt docelowy.", parent=self)
            return
        project_id = self.targets[project_index][0]
        if self._is_new_task_selected():
            new_task_name = self.new_task_name_var.get().strip()
            if not new_task_name:
                messagebox.showwarning("Przenoszenie zdjęć", "Podaj nazwę nowego taska.", parent=self)
                return
            self.result = {"project_id": project_id, "task_id": None, "new_task_name": new_task_name}
        else:
            task_id = self._current_tasks()[self.task_combo.current()][0]
            self.result = {"project_id": project_id, "task_id": task_id, "new_task_name": None}
        self.destroy()