from __future__ import annotations

import gc
import os
from pathlib import Path
from queue import Empty, Queue
import threading
from tkinter import messagebox

from database.repositories import AppRepository
from database.sqlite_db import DatabaseManager
from gui import i18n
from gui.app_view import AppView
from gui.dialogs import (
    AutoLabelScopeDialog,
    CreateProjectDialog,
    CreateTaskDialog,
    ExportDialog,
    FineTuneYoloDialog,
    ImportDatasetDialog,
    KeypointValidationDialog,
    LabelManagerDialog,
    MergeProjectsDialog,
    ImportTypeFilterDialog,
    MergeTasksDialog,
    MoveTaskDialog,
    ModelInferenceDialog,
    ModelLoopDialog,
    MoveImageTargetDialog,
    ResumeYoloTrainingDialog,
    SplitTaskDialog,
    TrainingProgressDialog,
    YoloTrainingDialog,
)
from model.entities import LabelTemplate, SessionState
from model.keypoint_validation_service import KeypointValidationService, ValidationCancelled
from model.label_position_service import LabelPositionService, PositionAnalysisCancelled
from model import progress
from model.labels_checks_service import LabelsChecksService
from model.model_history import forget_model_config, model_config_key, model_display_titles, remember_model_config
from model.services import AppService

KEYPOINT_VALIDATION_ORDER_LABEL = "Walidacja keypointów"
OVERLAP_ORDER_LABEL = "Nakładające się etykiety"
DUPLICATES_ORDER_LABEL = "Grupy podobieństwa"
POSITION_ORDER_LABEL = "Analiza położenia etykiet"


class AppController:
    def __init__(self) -> None:
        self.root_dir = Path(__file__).resolve().parent.parent
        # ANNOTATIO_DB_PATH allows running against a copy of the database (tests, experiments).
        database_path = Path(os.environ.get("ANNOTATIO_DB_PATH") or self.root_dir / "database" / "annotatio.sqlite")

        self.database = DatabaseManager(database_path)
        self.repository = AppRepository(self.database)
        self.service = AppService(self.repository, self.root_dir / "projects")
        self.labels_checks_service = LabelsChecksService(
            self.repository,
            self.root_dir / "verification_runs",
            self.root_dir / "model_trainings",
        )
        # pose_data_validation is imported lazily; when it is not pip-installed, these
        # local checkouts of SKELETON-DATA-VALIDATION-TOOL are tried (env var
        # POSE_DATA_VALIDATION_PATH takes precedence).
        self.keypoint_validation_service = KeypointValidationService(
            self.repository,
            self.root_dir / "verification_runs",
            [
                self.root_dir.parent / "Validation_skeleton_klaudiusz" / "Skrypty" / "github",
                self.root_dir.parent / "SKELETON-DATA-VALIDATION-TOOL",
            ],
        )
        self.label_position_service = LabelPositionService(self.repository)
        # The language must be known before the first widget (splash screen) is created.
        i18n.install()
        try:
            i18n.set_language(self.service.load_session_state().language)
        except Exception:  # noqa: BLE001 - an unreadable session falls back to the default language
            i18n.set_language(i18n.DEFAULT_LANGUAGE)
        self.view = AppView()

        self.current_page = "home"
        self.current_project_id: int | None = None
        self.current_task_id: int | None = None
        self.current_image_index = 0
        self._last_image_id_by_task: dict[int, int] = {}
        self._task_workspace_cache: dict | None = None
        self._task_image_order: list[int] | None = None
        self._task_image_order_label: str | None = None
        self._model_loop_results_task_id: int | None = None
        self._model_loop_results: list[dict[str, object]] = []
        self._model_loop_results_page = 0
        self._keypoint_validation_result: dict[str, object] | None = None
        self._keypoint_validation_options: dict[str, object] | None = None
        self._keypoint_validation_page = 0
        # Last similarity groups (CLIP): {"task_id", "groups", "threshold", "page"}; kept so that
        # opening an image from the groups can return to them without computing them again.
        self._duplicate_results: dict[str, object] | None = None
        # Last overlapping-labels search: {"task_id", "results"}; used to confirm their removal.
        self._overlap_results: dict[str, object] | None = None
        self._position_result: dict[str, object] | None = None
        self._position_page = 0
        # A YOLO training (one segment) is running in a worker thread.
        self._yolo_training_active = False
        self.session_state = SessionState()

        self._bind_callbacks()

    def _get_task_workspace(self, task_id: int, force_reload: bool = False) -> dict:
        if not force_reload and self.current_task_id == task_id and self._task_workspace_cache is not None:
            workspace = self._task_workspace_cache
        else:
            workspace = self.service.get_task_workspace(task_id)
            self._task_workspace_cache = workspace
        return self._apply_task_image_order(workspace)

    def _apply_task_image_order(self, workspace: dict) -> dict:
        if not self._task_image_order:
            return workspace
        images_by_id = {image.id: image for image in workspace["images"]}
        ordered_workspace = dict(workspace)
        ordered_workspace["images"] = [
            images_by_id[image_id]
            for image_id in self._task_image_order
            if image_id in images_by_id
        ]
        ordered_workspace["image_order_label"] = self._task_image_order_label or "Ranking Model in the loop"
        return ordered_workspace

    def _invalidate_task_workspace_cache(self) -> None:
        self._task_workspace_cache = None

    def _bind_callbacks(self) -> None:
        self.view.set_navigation_callback(self.open_page)
        self.view.set_create_project_callback(self.open_create_project_dialog)
        self.view.set_edit_project_callback(self.open_edit_project_dialog)
        self.view.set_export_project_callback(self.open_export_dialog)
        self.view.set_import_dataset_callback(self.open_import_dataset_dialog)
        self.view.set_open_project_callback(self.open_project)
        self.view.set_back_to_projects_callback(self.show_projects_page)
        self.view.set_create_task_callback(self.open_create_task_dialog)
        self.view.set_open_task_callback(self.open_task)
        self.view.set_delete_project_callback(self.delete_project)
        self.view.set_delete_task_callback(self.delete_task)
        self.view.set_merge_projects_callback(self.open_merge_projects_dialog)
        self.view.set_merge_tasks_callback(self.open_merge_tasks_dialog)
        self.view.set_move_task_callback(self.open_move_task_dialog)
        self.view.set_split_task_callback(self.open_split_task_dialog)
        self.view.set_manage_labels_callback(self.open_label_manager_dialog)
        self.view.set_train_yolo_callback(self.open_yolo_training_dialog)
        self.view.set_finetune_yolo_callback(self.open_yolo_finetune_dialog)
        self.view.set_resume_yolo_training_callback(self.open_resume_yolo_training_dialog)
        self.view.set_add_annotation_callback(self.add_annotation)
        self.view.set_update_annotation_callback(self.update_annotation)
        self.view.set_update_annotations_callback(self.update_annotations)
        self.view.set_toggle_annotation_callback(self.toggle_annotation_visibility)
        self.view.set_delete_annotation_callback(self.delete_annotation)
        self.view.set_clear_image_annotations_callback(self.clear_current_image_annotations)
        self.view.set_delete_image_callback(self.delete_current_image)
        self.view.set_auto_label_callback(self.auto_label_current_image)
        self.view.set_auto_label_task_callback(self.auto_label_task_images)
        self.view.set_run_last_model_callback(self.run_last_model_for_current_image)
        self.view.set_auto_label_model_callbacks(
            self.get_auto_label_model_state,
            self.select_auto_label_model,
            self.choose_auto_label_model,
            self.forget_auto_label_model,
        )
        self.view.set_copy_previous_annotation_callback(self.copy_annotation_from_previous_image)
        self.view.set_change_image_callback(self.change_image)
        self.view.set_next_unlabeled_image_callback(self.change_to_next_unlabeled_image)
        self.view.set_previous_unlabeled_image_callback(self.change_to_previous_unlabeled_image)
        self.view.set_labels_checks_callbacks(
            self.open_labels_checks_project,
            self.open_labels_checks_task,
            self.find_task_duplicates,
            self.find_task_annotation_overlaps,
            self.run_task_model_loop,
            self.open_checked_image,
            self.delete_checked_image,
            self.delete_duplicates_in_group,
            self.delete_similarity_group,
            self.delete_duplicates_in_all_groups,
            self.return_to_model_loop_results,
        )
        self.view.set_keypoint_validation_callback(self.run_task_keypoint_validation)
        self.view.set_delete_selected_images_callback(self.delete_selected_duplicate_images)
        self.view.set_delete_overlapping_annotations_callback(self.delete_overlapping_annotations)
        self.view.set_label_position_callback(self.run_task_label_position_analysis)
        self.view.set_move_image_callbacks(self.move_current_image_to_project, self.change_move_image_target)
        self.view.set_change_language_callback(self.change_language)
        self.view.set_show_model_result_dialog_callback(self.change_show_model_result_dialog)
        self.view.set_close_callback(self.on_close)

    def _run_dataset_import_with_progress(self, action):
        progress_dialog = self.view.show_loading_overlay("Import datasetu")
        progress_dialog.status_var.set("Trwa import datasetu. To moze potrwac chwile...")
        progress_dialog.counter_var.set("0 / 1")
        progress_dialog.details_var.set("Zaimportowane annotacje: 0")
        progress_dialog.set_indeterminate(True)
        progress_dialog._refresh()
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "result": None, "error": None, "last_annotations": 0}

        def on_progress(completed_images: int, total_images: int, current_image_name: str, imported_annotations: int) -> None:
            event_queue.put(("progress", int(completed_images), int(total_images), current_image_name, int(imported_annotations)))

        def on_fraction(fraction: float, counter: str, status: str | None, details: str | None) -> None:
            event_queue.put(("fraction", fraction, counter, status, details))

        def worker() -> None:
            try:
                # The bar follows the whole import (reading the annotation files, then adding the
                # images); ``on_progress`` describes the image being added.
                with progress.reporting(on_fraction):
                    result = action(on_progress)
                event_queue.put(("done", result))
            except Exception as error:
                event_queue.put(("error", error))

        def poll_queue() -> None:
            latest_fraction = None
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break

                event_type = event[0]
                if event_type == "fraction":
                    _, fraction, counter, status, details = event
                    latest_fraction = (fraction, counter)
                    if status is not None:
                        progress_dialog.status_var.set(str(status))
                    if details is not None:
                        progress_dialog.details_var.set(str(details))
                elif event_type == "progress":
                    _, completed_images, total_images, current_image_name, imported_annotations = event
                    if current_image_name:
                        progress_dialog.status_var.set(f"Import obrazu {int(completed_images)}/{int(total_images)}: {current_image_name}")
                    else:
                        progress_dialog.status_var.set("Trwa import datasetu. To moze potrwac chwile...")
                    progress_dialog.details_var.set(f"Zaimportowane annotacje: {int(imported_annotations)}")
                    state["last_annotations"] = int(imported_annotations)
                    progress_dialog._refresh()
                elif event_type == "done":
                    state["done"] = True
                    state["result"] = event[1]
                elif event_type == "error":
                    state["done"] = True
                    state["error"] = event[1]

            if bool(state["done"]):
                progress_dialog.set_indeterminate(False)
                progress_dialog.status_var.set("Import zakonczony")
                progress_dialog.details_var.set(f"Zaimportowane annotacje: {int(state['last_annotations'])}")
                progress_dialog._refresh()
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return

            if latest_fraction is not None:
                progress_dialog.set_fraction(*latest_fraction)
            if progress_dialog.winfo_exists():
                self.view.after(50, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        progress_dialog.wait_window(progress_dialog)
        if state["error"] is not None:
            raise state["error"]
        return state["result"]

    def _run_video_import_with_progress(self, action):
        progress_dialog = self.view.show_loading_overlay("Import klatek z wideo")
        progress_dialog.status_var.set("Trwa import klatek. To moze potrwac chwile...")
        progress_dialog.counter_var.set("0 / 1")
        progress_dialog.details_var.set("Zaimportowane klatki: 0")
        progress_dialog.set_indeterminate(True)
        progress_dialog._refresh()

        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "result": None, "error": None, "last_completed": 0, "last_total": 1}

        def on_progress(completed_images: int, total_images: int, current_image_name: str, _imported_annotations: int) -> None:
            event_queue.put(("progress", int(completed_images), int(total_images), current_image_name))

        def worker() -> None:
            try:
                result = action(on_progress)
                event_queue.put(("done", result))
            except Exception as error:
                event_queue.put(("error", error))

        def poll_queue() -> None:
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break

                event_type = event[0]
                if event_type == "progress":
                    _, completed_frames, total_frames, current_name = event
                    safe_total = max(1, int(total_frames))
                    bounded_completed = max(0, min(int(completed_frames), safe_total))
                    progress_dialog.set_indeterminate(False)
                    progress_dialog.progress.configure(maximum=safe_total, value=bounded_completed)
                    progress_dialog.counter_var.set(f"{int(completed_frames)} / {int(total_frames)}")
                    if current_name:
                        progress_dialog.status_var.set(
                            f"Import klatki {int(completed_frames)}/{int(total_frames)}: {current_name}"
                        )
                    else:
                        progress_dialog.status_var.set("Trwa import klatek. To moze potrwac chwile...")
                    progress_dialog.details_var.set(f"Zaimportowane klatki: {bounded_completed}")
                    progress_dialog._refresh()
                    state["last_completed"] = bounded_completed
                    state["last_total"] = safe_total
                elif event_type == "done":
                    state["done"] = True
                    state["result"] = event[1]
                elif event_type == "error":
                    state["done"] = True
                    state["error"] = event[1]

            if bool(state["done"]):
                progress_dialog.set_indeterminate(False)
                progress_dialog.status_var.set("Import klatek zakonczony")
                progress_dialog.counter_var.set(f"{int(state['last_completed'])} / {int(state['last_total'])}")
                progress_dialog.details_var.set(f"Zaimportowane klatki: {int(state['last_completed'])}")
                progress_dialog._refresh()
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return

            if progress_dialog.winfo_exists():
                self.view.after(50, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        progress_dialog.wait_window(progress_dialog)
        if state["error"] is not None:
            raise state["error"]
        return state["result"]

    def _run_with_loading(
        self,
        title: str,
        status_text: str,
        action,
        *,
        cancellable: bool = False,
        details_text: str = "Trwa operacja...",
    ) -> tuple[object, Exception | None, bool]:
        """Run ``action(report, cancel_event)`` in a worker thread behind the loading screen.

        The window stays responsive (the loading screen animates and covers the page, so nothing
        can be clicked meanwhile). From the worker, ``report(completed, total, status, details)``
        updates the screen; ``completed=None`` keeps the progress bar indeterminate. The worker
        also has a ``model.progress`` reporter installed, so services and the repository fill
        the bar from their own loops (within ``progress.stage``/``span`` parts of it).
        Returns ``(result, error, cancelled)``.
        """
        overlay = self.view.show_loading_overlay(title, status=status_text)
        overlay.details_var.set(details_text)
        overlay.set_indeterminate(True)
        cancel_event = threading.Event()
        if cancellable:
            overlay.enable_cancel(cancel_event.set)
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "result": None, "error": None, "cancelled": False}

        def report(completed: int | None = None, total: int | None = None, status: str | None = None, details: str | None = None) -> None:
            if completed is not None and total is not None and int(total) > 0:
                progress.report(completed, total, status=status, details=details)
            else:
                event_queue.put(("progress", completed, total, status, details))

        def on_fraction(fraction: float, counter: str, status: str | None, details: str | None) -> None:
            event_queue.put(("fraction", fraction, counter, status, details))

        def worker() -> None:
            try:
                with progress.reporting(on_fraction):
                    event_queue.put(("done", action(report, cancel_event)))
            except (InterruptedError, ValidationCancelled, PositionAnalysisCancelled):
                event_queue.put(("cancelled",))
            except Exception as error:  # noqa: BLE001 - returned to the caller, which reports it
                event_queue.put(("error", error))

        def poll_queue() -> None:
            latest_fraction = None
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break
                if event[0] == "fraction":
                    _, fraction, counter, status, details = event
                    if status is not None:
                        overlay.status_var.set(str(status))
                    if details is not None:
                        overlay.details_var.set(str(details))
                    # Only the newest position of the bar is drawn.
                    latest_fraction = (fraction, counter)
                elif event[0] == "progress":
                    _, completed, total, status, details = event
                    if status is not None:
                        overlay.status_var.set(str(status))
                    if details is not None:
                        overlay.details_var.set(str(details))
                    if completed is None and total is not None:
                        latest_fraction = None
                        overlay.set_indeterminate(True)
                elif event[0] == "done":
                    state["done"] = True
                    state["result"] = event[1]
                elif event[0] == "error":
                    state["done"] = True
                    state["error"] = event[1]
                elif event[0] == "cancelled":
                    state["done"] = True
                    state["cancelled"] = True
            if bool(state["done"]):
                overlay.close()
                return
            if latest_fraction is not None:
                overlay.set_fraction(*latest_fraction)
            if overlay.winfo_exists():
                self.view.after(60, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        self.view.wait_window(overlay)
        error = state["error"] if isinstance(state["error"], Exception) else None
        return state["result"], error, bool(state["cancelled"])

    @staticmethod
    def _start_worker(worker) -> None:
        """Start ``worker`` in a background thread.

        Widgets of previous pages (and their Tk variables) still waiting for the garbage
        collector are collected here, in the main thread: collected in the worker, their
        ``__del__`` would call Tk from the wrong thread ("main thread is not in main loop").
        """
        gc.collect()
        threading.Thread(target=worker, daemon=True).start()

    def _run_background_action_with_progress(self, title: str, status_text: str, action) -> Exception | None:
        _result, error, _cancelled = self._run_with_loading(title, status_text, lambda _report, _cancel_event: action())
        return error

    def _resolve_allowed_label_types(self, dataset_folder: str, dataset_format: str) -> list[str] | None:
        detected_types = self.service.detect_dataset_annotation_types(dataset_folder, dataset_format)
        if len(detected_types) <= 1:
            return detected_types or None

        dialog = ImportTypeFilterDialog(self.view, detected_types)
        payload = dialog.show()
        if not payload:
            return []
        selected = [label_type for label_type in payload.get("allowed_label_types", []) if isinstance(label_type, str)]
        return selected

    def run(self) -> None:
        self.session_state = self.service.load_session_state()
        if not self.session_state.recent_model_configs and isinstance(self.session_state.last_model_config, dict):
            # Sessions saved before the model list existed: the last model starts the list.
            self.session_state.recent_model_configs = [dict(self.session_state.last_model_config)]
        self.view.apply_session_state(self.session_state)

        # A task/project from the last session may have been deleted since; fall back
        # silently instead of showing an error on top of an empty page.
        restore_task_id = self.session_state.last_task_id if self.session_state.last_page == "task" else None
        restore_project_id = self.session_state.last_project_id if self.session_state.last_page == "project" else None
        if restore_task_id and self.repository.get_task(restore_task_id) is None:
            restore_task_id = None
            self.session_state.last_page = "projects"
        if restore_project_id and self.repository.get_project(restore_project_id) is None:
            restore_project_id = None
            self.session_state.last_page = "projects"

        if restore_task_id:
            self.open_task(restore_task_id, preferred_image_id=self.session_state.last_image_id)
        elif restore_project_id:
            self.open_project(restore_project_id)
        elif self.session_state.last_page == "projects":
            self.show_projects_page()
        elif self.session_state.last_page == "settings":
            self.show_settings_page()
        elif self.session_state.last_page == "labels-checks":
            self.show_labels_checks_page()
        elif self.session_state.last_page == "info":
            self.show_info_page()
        elif self.session_state.last_page == "docs":
            self.show_documentation_page()
        else:
            self.show_start_page()

        self.view.mainloop()

    def _build_session_state(self) -> SessionState:
        width = self.view.winfo_width() or self.session_state.window_width or 1400
        height = self.view.winfo_height() or self.session_state.window_height or 900
        last_image_id = None
        if self.current_page == "task" and self.current_task_id is not None:
            try:
                images = self._get_task_workspace(self.current_task_id)["images"]
                if images:
                    safe_index = max(0, min(self.current_image_index, len(images) - 1))
                    last_image_id = images[safe_index].id
            except ValueError:
                pass
        return SessionState(
            last_page=self.current_page,
            last_project_id=self.current_project_id,
            last_task_id=self.current_task_id,
            last_image_id=last_image_id,
            window_width=width,
            window_height=height,
            last_model_config=self.session_state.last_model_config,
            last_task_dialog_config=self.session_state.last_task_dialog_config,
            move_image_targets=self.session_state.move_image_targets,
            language=i18n.get_language(),
            show_model_result_dialog=self.session_state.show_model_result_dialog,
            recent_model_configs=self.session_state.recent_model_configs,
        )

    def _save_session_state(self) -> None:
        self.session_state = self._build_session_state()
        self.service.save_session_state(self.session_state)

    def _try_save_session_state(self) -> None:
        try:
            self._save_session_state()
        except Exception:  # noqa: BLE001 - the state stays in memory and is saved again on close
            pass

    # ------------------------------------------------------------------ auto-labeling model box (task page)

    def _compatible_model_configs(self, workspace: dict) -> tuple[list[str], list[dict[str, object]]]:
        """Inference modes of the task's project and the remembered models usable with them."""
        available_modes = self.service.get_available_model_inference_modes(
            workspace["project"].project_type,
            workspace["labels"],
        )
        configs = [
            dict(config)
            for config in (self.session_state.recent_model_configs or [])
            if isinstance(config, dict) and str(config.get("mode") or "").strip() in available_modes
        ]
        return available_modes, configs

    def _current_task_workspace_or_none(self) -> dict | None:
        if self.current_task_id is None:
            return None
        try:
            return self._get_task_workspace(self.current_task_id)
        except ValueError:
            return None

    def get_auto_label_model_state(self) -> dict[str, object]:
        """What the model box of the task page shows: the models for this project and the active one."""
        workspace = self._current_task_workspace_or_none()
        if workspace is None:
            return {"entries": [], "active_index": None, "unavailable_text": None}
        available_modes, configs = self._compatible_model_configs(workspace)
        if not available_modes:
            return {
                "entries": [],
                "active_index": None,
                "unavailable_text": "Etykiety tego projektu nie mają zgodnego trybu modelu "
                "(klasyfikacja, detekcja obiektów, pose albo segmentacja).",
            }
        last_config = self.session_state.last_model_config
        active_key = model_config_key(last_config) if isinstance(last_config, dict) else None
        active_index = next((index for index, config in enumerate(configs) if model_config_key(config) == active_key), None)
        entries: list[dict[str, object]] = []
        for title, config in zip(model_display_titles(configs, mode_label=i18n.tr), configs):
            runtime_key = str(config.get("runtime") or "auto").strip().casefold()
            model_path = str(config.get("model_path") or "").strip()
            entries.append(
                {
                    "title": title,
                    "mode": str(config.get("mode") or "").strip(),
                    "runtime_label": AppService.MODEL_RUNTIME_OPTIONS.get(runtime_key, AppService.MODEL_RUNTIME_OPTIONS["auto"]),
                    "confidence": config.get("confidence_threshold"),
                    "iou": config.get("iou_threshold"),
                    "path": model_path,
                    "missing": not model_path or not Path(model_path).exists(),
                }
            )
        return {"entries": entries, "active_index": active_index, "unavailable_text": None}

    def _remember_model_config(self, config: dict[str, object]) -> None:
        """``config`` becomes the active model (S, dialog defaults) and the first one of the model list."""
        self.session_state.last_model_config = dict(config)
        self.session_state.recent_model_configs = remember_model_config(self.session_state.recent_model_configs, config)
        self._try_save_session_state()
        self.view.refresh_auto_label_model_box()

    def select_auto_label_model(self, index: int) -> None:
        workspace = self._current_task_workspace_or_none()
        if workspace is None:
            return
        _available_modes, configs = self._compatible_model_configs(workspace)
        if 0 <= index < len(configs):
            # The list keeps its order while choosing; it is reordered when a model is run or set up.
            self.session_state.last_model_config = dict(configs[index])
            self._try_save_session_state()
        self.view.refresh_auto_label_model_box()

    def choose_auto_label_model(self) -> None:
        workspace = self._current_task_workspace_or_none()
        if workspace is None:
            return
        available_modes, _configs = self._compatible_model_configs(workspace)
        if not available_modes:
            messagebox.showinfo(
                "Model",
                "Dla tego projektu obslugiwane sa tylko zgodne tryby modelowe zalezne od typu etykiet: klasyfikacja, detekcja obiektow, pose albo segmentacja.",
                parent=self.view,
            )
            return
        payload = ModelInferenceDialog(
            self.view,
            available_modes,
            initial_config=self._get_last_model_config_for_modes(available_modes),
            title="Model autoadnotacji",
            confirm_text="Zapisz model",
        ).show()
        if payload:
            self._remember_model_config(payload)

    def forget_auto_label_model(self, index: int) -> None:
        workspace = self._current_task_workspace_or_none()
        if workspace is None:
            return
        _available_modes, configs = self._compatible_model_configs(workspace)
        if not 0 <= index < len(configs):
            return
        removed = configs[index]
        self.session_state.recent_model_configs = (
            forget_model_config(self.session_state.recent_model_configs, removed) or None
        )
        last_config = self.session_state.last_model_config
        if isinstance(last_config, dict) and model_config_key(last_config) == model_config_key(removed):
            # The next model of this project takes over (S keeps working), else the newest one of any project.
            _available_modes, remaining = self._compatible_model_configs(workspace)
            fallback = remaining or list(self.session_state.recent_model_configs or [])
            self.session_state.last_model_config = dict(fallback[0]) if fallback else None
        self._try_save_session_state()
        self.view.refresh_auto_label_model_box()

    def _get_last_model_config_for_modes(self, available_modes: list[str]) -> dict[str, object] | None:
        saved_config = self.session_state.last_model_config
        if not isinstance(saved_config, dict):
            return None
        payload = dict(saved_config)
        if available_modes:
            saved_mode = str(payload.get("mode") or "").strip()
            if saved_mode not in available_modes:
                payload["mode"] = available_modes[0]
        return payload

    def _get_auto_label_context(self) -> tuple[dict, list, list[str]] | None:
        if self.current_task_id is None:
            return None

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            messagebox.showinfo("Model", "Brak obrazow do oznaczenia.", parent=self.view)
            return None

        available_modes = self.service.get_available_model_inference_modes(
            workspace["project"].project_type,
            workspace["labels"],
        )
        if not available_modes:
            messagebox.showinfo(
                "Model",
                "Dla tego projektu obslugiwane sa tylko zgodne tryby modelowe zalezne od typu etykiet: klasyfikacja, detekcja obiektow, pose albo segmentacja.",
                parent=self.view,
            )
            return None

        return workspace, images, available_modes

    def _run_auto_label_payload(
        self,
        workspace: dict,
        images: list,
        payload: dict[str, object],
        save_as_last_used: bool = True,
        target_image_indexes: list[int] | None = None,
    ) -> None:
        if save_as_last_used:
            self._remember_model_config(payload)

        indexes = list(target_image_indexes) if target_image_indexes is not None else [self.current_image_index]

        def label_images(report, cancel_event) -> dict[str, object]:
            added = 0
            processed = 0
            failed: list[tuple[int, str, str]] = []
            for progress_index, image_index in enumerate(indexes, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    break
                image_record = images[image_index]
                image_name = Path(image_record.file_path).name
                if report is not None:
                    report(
                        progress_index - 1,
                        len(indexes),
                        f"Autolabeling obrazu {progress_index}/{len(indexes)}: {image_name}",
                        f"Dodane annotacje lacznie: {added}",
                    )
                try:
                    added += self.service.auto_label_image(
                        image_id=image_record.id,
                        image_path=image_record.file_path,
                        project_type=workspace["project"].project_type,
                        project_labels=workspace["labels"],
                        config=payload,
                    )
                except Exception as error:  # noqa: BLE001 - collected and summarised below
                    failed.append((progress_index, image_name, str(error)))
                processed += 1
            return {"added": added, "processed": processed, "failed": failed}

        if len(indexes) > 1:
            # Many images: worker thread behind the loading screen (the window does not freeze).
            outcome, error, _cancelled = self._run_with_loading(
                "Autolabeling taska",
                "Ładowanie modelu...",
                label_images,
                cancellable=True,
                details_text="Dodane annotacje lacznie: 0",
            )
            if error is not None:
                outcome = {"added": 0, "processed": 0, "failed": [(1, "-", str(error))]}
        else:
            # One image (also the S shortcut): short enough to run directly, without flashing a loading screen.
            self.view.configure(cursor="watch")
            self.view.update_idletasks()
            try:
                outcome = label_images(None, None)
            finally:
                self.view.configure(cursor="")
        outcome = outcome if isinstance(outcome, dict) else {"added": 0, "processed": 0, "failed": []}
        total_added_count = int(outcome.get("added") or 0)
        failed_images: list[tuple[int, str, str]] = list(outcome.get("failed") or [])
        processed_count = int(outcome.get("processed") or 0)

        self._get_task_workspace(self.current_task_id, force_reload=True)
        self.open_task(self.current_task_id, preserve_image_order=True)
        if processed_count < len(indexes) and len(indexes) > 1 and not failed_images:
            messagebox.showinfo(
                "Model",
                f"Przerwano autolabeling po {processed_count} z {len(indexes)} obrazow. Dodano {total_added_count} annotacji z modelu.",
                parent=self.view,
            )
            return
        if not failed_images:
            if len(indexes) == 1:
                message = f"Dodano {total_added_count} annotacji z modelu."
                if self.session_state.show_model_result_dialog:
                    messagebox.showinfo("Model", message, parent=self.view)
                else:
                    # Disabled in Settings: a toast does not interrupt annotating (e.g. the S shortcut).
                    self.view.show_toast(message, kind="success", duration_ms=2500)
                return
            messagebox.showinfo(
                "Model",
                f"Przetworzono {len(indexes)} obrazow i dodano {total_added_count} annotacji z modelu.",
                parent=self.view,
            )
            return

        preview_lines = [
            f"{position}/{len(indexes)} ({image_name}): {error_text}"
            for position, image_name, error_text in failed_images[:5]
        ]
        more_count = max(0, len(failed_images) - len(preview_lines))
        details = "\n".join(preview_lines)
        if more_count > 0:
            details += f"\n... i jeszcze {more_count} bledow."

        summary = (
            f"Przetworzono {len(indexes)} obrazow. Dodano {total_added_count} annotacji. "
            f"Bledy: {len(failed_images)}.\n\n{details}"
        )
        messagebox.showwarning("Model", summary, parent=self.view)

    def open_page(self, page_name: str) -> None:
        routing = {
            "home": self.show_start_page,
            "projects": self.show_projects_page,
            "settings": self.show_settings_page,
            "labels-checks": self.show_labels_checks_page,
            "info": self.show_info_page,
            "docs": self.show_documentation_page,
        }
        action = routing.get(page_name)
        if action:
            action()

    def show_start_page(self) -> None:
        self.current_page = "home"
        self.current_project_id = None
        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        self.view.show_start_page(self.service.get_start_description())

    def show_projects_page(self) -> None:
        self.current_page = "projects"
        self.current_project_id = None
        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        self.view.show_projects_page(self.service.list_projects())

    def show_settings_page(self) -> None:
        self.current_page = "settings"
        self.view.show_settings_page(
            self.service.get_settings_description(),
            show_model_result_dialog=self.session_state.show_model_result_dialog,
        )

    def change_show_model_result_dialog(self, enabled: bool) -> None:
        self.session_state.show_model_result_dialog = bool(enabled)
        try:
            self._save_session_state()
        except Exception:  # noqa: BLE001 - the choice stays in memory and is saved again on close
            pass

    def change_language(self, language: str) -> None:
        i18n.set_language(language)
        self.session_state.language = i18n.get_language()
        try:
            self._save_session_state()
        except Exception:  # noqa: BLE001 - the choice stays in memory and is saved again on close
            pass
        self.view.refresh_language()
        self.show_settings_page()

    def show_labels_checks_page(self) -> None:
        self.current_page = "labels-checks"
        self.current_project_id = None
        self.current_task_id = None
        self._invalidate_task_workspace_cache()
        self.view.show_labels_checks_page(self.service.list_projects())

    def open_labels_checks_project(self, project_id: int) -> None:
        try:
            project = self.service.get_project(project_id)
        except ValueError as error:
            messagebox.showerror("Weryfikacja", str(error), parent=self.view)
            self.show_labels_checks_page()
            return
        self.current_page = "labels-checks"
        self.current_project_id = project_id
        self.current_task_id = None
        self._invalidate_task_workspace_cache()
        self.view.show_labels_checks_project_page(project, self.service.list_tasks(project_id))

    def open_labels_checks_task(self, task_id: int) -> None:
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Weryfikacja", str(error), parent=self.view)
            return
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self._task_workspace_cache = workspace
        self.view.show_labels_checks_task_page(workspace)

    def find_task_duplicates(self, task_id: int, similarity_threshold: float, initial_page: int = 0) -> None:
        workspace = self.service.get_task_workspace(task_id)
        total_images = max(1, len(workspace["images"]))
        cancel_event = threading.Event()
        progress_dialog = self.view.show_loading_overlay("Wyszukiwanie duplikatów CLIP", total_images)
        progress_dialog.enable_cancel(cancel_event.set)
        progress_dialog.status_var.set("Ładowanie modelu CLIP...")
        progress_dialog.details_var.set("Przygotowanie embeddingów obrazów.")
        progress_dialog.set_indeterminate(True)
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "groups": None, "error": None}

        def on_progress(phase: str, completed: int, total: int, text: str) -> None:
            event_queue.put(("progress", phase, completed, total, text))

        def worker() -> None:
            try:
                groups = self.labels_checks_service.find_duplicate_images(
                    task_id,
                    similarity_threshold,
                    progress_callback=on_progress,
                    cancel_event=cancel_event,
                )
                event_queue.put(("done", groups))
            except InterruptedError:
                event_queue.put(("cancelled",))
            except Exception as error:
                event_queue.put(("error", error))

        phase_labels = {
            "model": "Ładowanie modelu CLIP",
            "embeddings": "Generowanie embeddingów obrazów",
            "similarities": "Porównywanie embeddingów",
            "groups": "Przygotowywanie grup duplikatów",
        }

        def poll_queue() -> None:
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break
                if event[0] == "progress":
                    _, phase, completed, total, text = event
                    indeterminate = phase == "model"
                    progress_dialog.set_indeterminate(indeterminate)
                    progress_dialog.status_var.set(phase_labels.get(str(phase), str(phase)))
                    progress_dialog.details_var.set(str(text))
                    if not indeterminate:
                        safe_total = max(1, int(total))
                        progress_dialog.progress.configure(maximum=safe_total, value=min(int(completed), safe_total))
                        progress_dialog.counter_var.set(f"{int(completed)} / {int(total)}")
                    progress_dialog._refresh()
                elif event[0] == "done":
                    state["done"] = True
                    state["groups"] = event[1]
                elif event[0] == "error":
                    state["done"] = True
                    state["error"] = event[1]
                elif event[0] == "cancelled":
                    state["done"] = True
                    state["cancelled"] = True
            if bool(state["done"]):
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return
            if progress_dialog.winfo_exists():
                self.view.after(75, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        progress_dialog.wait_window(progress_dialog)
        if bool(state.get("cancelled")):
            return
        if state["error"] is not None:
            messagebox.showerror("Wyszukiwanie duplikatów", str(state["error"]), parent=self.view)
            return
        groups = state["groups"] if isinstance(state["groups"], list) else []
        self._duplicate_results = {
            "task_id": task_id,
            "groups": groups,
            "threshold": similarity_threshold,
            "page": max(0, int(initial_page)),
        }
        self.view.reset_duplicate_view_state(task_id)
        self.show_duplicate_results(task_id)

    def show_duplicate_results(self, task_id: int, page: int | None = None) -> None:
        """Show the remembered similarity groups of a task (without running CLIP again)."""
        results = self._duplicate_results
        if not isinstance(results, dict) or int(results.get("task_id", -1)) != task_id:
            self.open_labels_checks_task(task_id)
            return
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Weryfikacja", str(error), parent=self.view)
            return
        # Images deleted meanwhile (e.g. on the annotation page) leave their groups; a group
        # with a single image left is no longer a group of similar images.
        active_image_ids = {image.id for image in workspace["images"]}
        groups = [
            [item for item in group if int(item["image_id"]) in active_image_ids]
            for group in list(results.get("groups") or [])
        ]
        results["groups"] = [group for group in groups if len(group) >= 2]
        if page is not None:
            results["page"] = max(0, int(page))
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self.current_image_index = 0
        self._task_image_order = None
        self._task_image_order_label = None
        self._task_workspace_cache = workspace
        self.view.show_duplicate_results(
            workspace,
            list(results["groups"]),
            float(results.get("threshold") or 0.0),
            int(results.get("page") or 0),
        )

    def find_task_annotation_overlaps(self, task_id: int) -> None:
        holder: dict[str, object] = {}

        def action() -> None:
            holder["workspace"] = self.service.get_task_workspace(task_id)
            holder["results"] = self.labels_checks_service.find_overlapping_annotations(task_id)

        error = self._run_background_action_with_progress(
            "Nakładające się etykiety",
            "Wyszukiwanie nakładających się etykiet...",
            action,
        )
        if error is not None:
            messagebox.showerror("Nakładające się etykiety", str(error), parent=self.view)
            return
        workspace = holder["workspace"]
        self._overlap_results = {"task_id": task_id, "results": holder["results"]}
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self._task_workspace_cache = workspace
        self.view.show_annotation_overlap_results(workspace, holder["results"])

    def delete_overlapping_annotations(self, task_id: int, image_ids: list[int] | None = None) -> None:
        """Delete overlapping labels (one of every overlapping group stays) on the given images or on all of them."""
        title = "Usuwanie nakładających się etykiet"
        stored = self._overlap_results
        results = (
            list(stored.get("results") or [])
            if isinstance(stored, dict) and int(stored.get("task_id", -1)) == task_id
            else []
        )
        if image_ids is not None:
            wanted = {int(image_id) for image_id in image_ids}
            results = [item for item in results if int(item["image_id"]) in wanted]
        planned = [item for item in results if item.get("redundant_annotation_ids")]
        planned_count = sum(len(item["redundant_annotation_ids"]) for item in planned)
        if not planned_count:
            messagebox.showinfo(title, "Nie ma nakładających się etykiet do usunięcia.", parent=self.view)
            return
        if not messagebox.askyesno(
            title,
            f"Usunąć nakładające się etykiety ({planned_count}) z obrazów ({len(planned)})?\n\n"
            "Z każdej grupy nakładających się etykiet zostanie jedna - dodana najwcześniej.",
            parent=self.view,
        ):
            return
        holder: dict[str, object] = {}

        def action() -> None:
            holder["result"] = self.labels_checks_service.remove_overlapping_annotations(
                task_id,
                [int(item["image_id"]) for item in planned],
            )

        error = self._run_background_action_with_progress(title, "Usuwanie nakładających się etykiet...", action)
        self._invalidate_task_workspace_cache()
        if error is not None:
            messagebox.showerror(title, str(error), parent=self.view)
        else:
            result = holder.get("result") if isinstance(holder.get("result"), dict) else {}
            self.view.show_toast(f"Usunięto nakładające się etykiety: {int(result.get('deleted', 0))}.", kind="success")
        self.find_task_annotation_overlaps(task_id)

    def _delete_images_with_loading(self, title: str, image_ids: list[int]) -> list[int]:
        """Delete images from their task behind the loading screen; returns the ids actually deleted."""
        unique_ids = list(dict.fromkeys(int(image_id) for image_id in image_ids))
        batch_size = 200

        def action(report, cancel_event) -> dict[str, object]:
            deleted: list[int] = []
            try:
                for start in range(0, len(unique_ids), batch_size):
                    if cancel_event.is_set():
                        break
                    batch = unique_ids[start : start + batch_size]
                    self.service.delete_images(batch)
                    deleted.extend(batch)
                    report(len(deleted), len(unique_ids), f"Usuwanie obrazów z taska: {len(deleted)} / {len(unique_ids)}")
            except Exception as error:  # noqa: BLE001 - the images deleted so far are still reported
                return {"deleted": deleted, "error": error}
            return {"deleted": deleted, "error": None}

        result, error, _cancelled = self._run_with_loading(
            title,
            "Usuwanie obrazów z taska...",
            action,
            cancellable=len(unique_ids) > batch_size,
            details_text="Pliki źródłowe pozostają na dysku.",
        )
        result = result if isinstance(result, dict) else {"deleted": [], "error": error}
        error = error or result.get("error")
        if error is not None:
            messagebox.showerror(title, str(error), parent=self.view)
        self._invalidate_task_workspace_cache()
        return [int(image_id) for image_id in result.get("deleted") or []]

    def _delete_duplicate_images(self, task_id: int, image_ids: list[int], title: str, question: str, page: int) -> None:
        if not image_ids:
            messagebox.showinfo(title, "Nie ma obrazów do usunięcia.", parent=self.view)
            return
        if not messagebox.askyesno(title, question, parent=self.view):
            return
        deleted_ids = self._delete_images_with_loading(title, image_ids)
        if deleted_ids:
            self.view.forget_duplicate_selection(task_id, deleted_ids)
            self.view.show_toast(f"Usunięto z taska obrazy: {len(deleted_ids)}.", kind="success")
        self.show_duplicate_results(task_id, page)

    def delete_checked_image(
        self,
        task_id: int,
        image_id: int,
        image_path: str,
        similarity_threshold: float,
        current_page: int = 0,
    ) -> None:
        self._delete_duplicate_images(
            task_id,
            [int(image_id)],
            "Usuwanie obrazu z taska",
            f"Usunąć '{Path(image_path).name}' z taska i jego adnotacji?\n\nPlik źródłowy pozostanie na dysku.",
            current_page,
        )

    def delete_selected_duplicate_images(self, task_id: int, image_ids: list[int], current_page: int = 0) -> None:
        self._delete_duplicate_images(
            task_id,
            list(image_ids),
            "Usuwanie zaznaczonych obrazów",
            f"Usunąć zaznaczone obrazy ({len(image_ids)}) z taska wraz z ich adnotacjami?\n\n"
            "Pliki źródłowe pozostaną na dysku.",
            current_page,
        )

    def delete_duplicates_in_group(
        self,
        task_id: int,
        groups: list[list[dict[str, object]]],
        group_index: int,
        similarity_threshold: float,
        current_page: int = 0,
    ) -> None:
        if not 0 <= group_index < len(groups):
            return
        group = groups[group_index]
        image_ids = [int(item["image_id"]) for item in group if "image_id" in item]
        if len(image_ids) < 2:
            messagebox.showinfo("Usuwanie duplikatów", "Ta grupa nie zawiera duplikatów do usunięcia.", parent=self.view)
            return
        retained_image_name = Path(str(group[0].get("path", "obrazu"))).name
        self._delete_duplicate_images(
            task_id,
            image_ids[1:],
            "Usuwanie duplikatów z grupy",
            f"Pozostawić '{retained_image_name}' i usunąć pozostałe obrazy z taska wraz z ich adnotacjami?\n\n"
            f"Do usunięcia: {len(image_ids) - 1}. Pliki źródłowe pozostaną na dysku.",
            current_page,
        )

    def delete_similarity_group(
        self,
        task_id: int,
        groups: list[list[dict[str, object]]],
        group_index: int,
        similarity_threshold: float,
        current_page: int = 0,
    ) -> None:
        if not 0 <= group_index < len(groups):
            return
        image_ids = [int(item["image_id"]) for item in groups[group_index] if "image_id" in item]
        self._delete_duplicate_images(
            task_id,
            image_ids,
            "Usuwanie całej grupy podobieństwa",
            f"Usunąć wszystkie obrazy z grupy ({len(image_ids)}) z taska wraz z ich adnotacjami?\n\n"
            "Pliki źródłowe pozostaną na dysku.",
            current_page,
        )

    def delete_duplicates_in_all_groups(
        self,
        task_id: int,
        groups: list[list[dict[str, object]]],
        similarity_threshold: float,
    ) -> None:
        """Keep the first image of every given group (the groups shown after filtering) and delete the rest."""
        image_ids = [
            int(item["image_id"])
            for group in groups
            for item in group[1:]
            if "image_id" in item
        ]
        if not image_ids:
            messagebox.showinfo("Usuwanie duplikatów", "Nie ma duplikatów do usunięcia.", parent=self.view)
            return
        self._delete_duplicate_images(
            task_id,
            image_ids,
            "Usuwanie duplikatów z wielu grup",
            f"Pozostawić po jednym obrazie w każdej z {len(groups)} grup i usunąć pozostałe obrazy z taska wraz z ich adnotacjami?\n\n"
            f"Do usunięcia: {len(image_ids)}. Pliki źródłowe pozostaną na dysku.",
            0,
        )

    def run_task_model_loop(self, task_id: int) -> None:
        cuda_available, cuda_name = self.labels_checks_service.get_compute_device_info()
        dialog = ModelLoopDialog(self.view, cuda_available, cuda_name)
        payload = dialog.show()
        if not payload:
            return

        workspace = self.service.get_task_workspace(task_id)
        progress_dialog = TrainingProgressDialog(self.view, "Model in the loop - podgląd treningu")
        progress_dialog.append_log("Przygotowanie zbioru YOLO i modelu nano.")
        progress_dialog.append_log(
            f"Wybrane urządzenie: {self.labels_checks_service.describe_compute_device(str(payload['device']))}."
        )
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "results": None, "error": None}

        def on_progress(phase: str, completed: int, total: int, text: str) -> None:
            event_queue.put(("progress", phase, completed, total, text))

        def worker() -> None:
            try:
                results = self.labels_checks_service.run_model_in_loop(
                    task_id=task_id,
                    stage_one_epochs=int(payload["stage_one_epochs"]),
                    discard_percent=float(payload["discard_percent"]),
                    stage_two_epochs=int(payload["stage_two_epochs"]),
                    device=str(payload["device"]),
                    progress_callback=on_progress,
                )
                event_queue.put(("done", results))
            except Exception as error:
                event_queue.put(("error", error))

        phase_labels = {
            "stage1": "Etap 1: trening całego zbioru",
            "score1": "Etap 1: obliczanie błędów",
            "stage2": "Etap 2: dotrenowanie po odrzuceniu próbek",
            "score2": "Etap 2: końcowa weryfikacja całego zbioru",
        }

        def poll_queue() -> None:
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break
                if event[0] == "progress":
                    _, phase, completed, total, text = event
                    progress_dialog.update_training(
                        phase_labels.get(str(phase), str(phase)),
                        float(completed),
                        int(total),
                        None if text is None else str(text),
                    )
                elif event[0] == "done":
                    state["done"] = True
                    state["results"] = event[1]
                elif event[0] == "error":
                    state["done"] = True
                    state["error"] = event[1]

            if bool(state["done"]):
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return
            if progress_dialog.winfo_exists():
                self.view.after(100, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        progress_dialog.wait_window(progress_dialog)
        if state["error"] is not None:
            messagebox.showerror("Model in the loop", str(state["error"]), parent=self.view)
            return
        results = state["results"] if isinstance(state["results"], list) else []
        self._model_loop_results_task_id = task_id
        self._model_loop_results = list(results)
        self._model_loop_results_page = 0
        self.view.show_model_loop_results(workspace, results)

    def run_task_keypoint_validation(self, task_id: int) -> None:
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Walidacja keypointów", str(error), parent=self.view)
            return
        labels = self.keypoint_validation_service.list_supported_labels(workspace["project"].id)
        if not labels:
            messagebox.showinfo(
                "Walidacja keypointów",
                "Projekt nie ma etykiet typu Skeleton - nie ma czego walidować.",
                parent=self.view,
            )
            return

        status_holder: dict[str, object] = {}
        if self.keypoint_validation_service.package_status_cached:
            status_holder["status"] = self.keypoint_validation_service.get_package_status()
        else:
            # First import of pose_data_validation loads torch/CLIP/faiss/sklearn; keep the UI responsive.
            error = self._run_background_action_with_progress(
                "Walidacja keypointów",
                "Sprawdzanie pakietu pose_data_validation...",
                lambda: status_holder.__setitem__("status", self.keypoint_validation_service.get_package_status()),
            )
            if error is not None:
                status_holder["status"] = {"available": False, "message": str(error), "distance_models": []}
        cuda_available, cuda_name = self.labels_checks_service.get_compute_device_info()
        payload = KeypointValidationDialog(
            self.view,
            [(int(label.id), label.name) for label in labels],
            dict(status_holder.get("status") or {}),
            list(self.keypoint_validation_service.SEGMENTATION_MODEL_OPTIONS),
            cuda_available,
            cuda_name,
            initial_options=self._keypoint_validation_options,
        ).show()
        if not payload:
            return
        self._keypoint_validation_options = dict(payload)

        cancel_event = threading.Event()
        progress_dialog = self.view.show_loading_overlay("Walidacja keypointów", max(1, len(workspace["images"])))
        progress_dialog.enable_cancel(cancel_event.set)
        progress_dialog.status_var.set("Przygotowanie walidacji...")
        progress_dialog.details_var.set("Reguły strukturalne i eksport zbioru.")
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "result": None, "error": None, "cancelled": False}

        def on_progress(phase: str, completed: int, total: int, text: str) -> None:
            event_queue.put(("progress", phase, completed, total, text))

        def worker() -> None:
            try:
                result = self.keypoint_validation_service.validate_task(
                    task_id,
                    payload,
                    progress_callback=on_progress,
                    cancel_event=cancel_event,
                )
                event_queue.put(("done", result))
            except ValidationCancelled:
                event_queue.put(("cancelled",))
            except Exception as error:  # noqa: BLE001 - reported to the user below
                event_queue.put(("error", error))

        def poll_queue() -> None:
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break
                if event[0] == "progress":
                    _, phase, completed, total, text = event
                    progress_dialog.set_indeterminate(int(total) <= 1)
                    progress_dialog.status_var.set(str(phase))
                    progress_dialog.details_var.set(str(text))
                    if int(total) > 1:
                        safe_total = max(1, int(total))
                        progress_dialog.progress.configure(maximum=safe_total, value=min(int(completed), safe_total))
                        progress_dialog.counter_var.set(f"{int(completed)} / {int(total)}")
                    progress_dialog._refresh()
                elif event[0] == "done":
                    state["done"] = True
                    state["result"] = event[1]
                elif event[0] == "error":
                    state["done"] = True
                    state["error"] = event[1]
                elif event[0] == "cancelled":
                    state["done"] = True
                    state["cancelled"] = True
            if bool(state["done"]):
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return
            if progress_dialog.winfo_exists():
                self.view.after(100, poll_queue)

        self._start_worker(worker)
        self.view.after(0, poll_queue)
        progress_dialog.wait_window(progress_dialog)
        if bool(state["cancelled"]):
            return
        if state["error"] is not None:
            messagebox.showerror("Walidacja keypointów", str(state["error"]), parent=self.view)
            return
        if not isinstance(state["result"], dict):
            return
        self._keypoint_validation_result = state["result"]
        self._keypoint_validation_page = 0
        self.show_keypoint_validation_results(task_id)

    def show_keypoint_validation_results(self, task_id: int) -> None:
        result = self._keypoint_validation_result
        if not isinstance(result, dict) or int(result.get("task_id", -1)) != task_id:
            self.open_labels_checks_task(task_id)
            return
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Walidacja keypointów", str(error), parent=self.view)
            return
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self.current_image_index = 0
        self._task_image_order = None
        self._task_image_order_label = None
        self._task_workspace_cache = workspace
        self.view.show_keypoint_validation_results(workspace, result, initial_page=self._keypoint_validation_page)

    def run_task_label_position_analysis(self, task_id: int) -> None:
        def action(report, cancel_event):
            def on_progress(phase: str, completed: int, total: int, text: str) -> None:
                # Reading the image sizes fills the first half of the bar, the analysis the second.
                start, end = (0.0, 0.5) if phase == "Odczyt rozmiarów obrazów" else (0.5, 1.0)
                with progress.span(start, end):
                    report(completed, total, phase, text)

            return self.label_position_service.analyze_task(task_id, progress_callback=on_progress, cancel_event=cancel_event)

        result, error, cancelled = self._run_with_loading(
            "Analiza położenia etykiet",
            "Przygotowanie analizy...",
            action,
            cancellable=True,
            details_text="Położenie, rozmiar i proporcje etykiet w obrębie każdej klasy.",
        )
        if cancelled:
            return
        if error is not None:
            messagebox.showerror("Analiza położenia etykiet", str(error), parent=self.view)
            return
        if not isinstance(result, dict):
            return
        self._position_result = result
        self._position_page = 0
        self.view.reset_label_position_view_state()
        self.show_label_position_results(task_id)

    def show_label_position_results(self, task_id: int) -> None:
        result = self._position_result
        if not isinstance(result, dict) or int(result.get("task_id", -1)) != task_id:
            self.open_labels_checks_task(task_id)
            return
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Analiza położenia etykiet", str(error), parent=self.view)
            return
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self.current_image_index = 0
        self._task_image_order = None
        self._task_image_order_label = None
        self._task_workspace_cache = workspace
        self.view.show_label_position_results(workspace, result, initial_page=self._position_page)

    def open_yolo_training_dialog(self) -> None:
        if self._yolo_training_busy("Trenowanie YOLO"):
            return
        project_id = self.current_project_id or self.view.get_selected_project_id()
        if project_id is None:
            messagebox.showinfo("Trenowanie YOLO", "Najpierw wybierz projekt.", parent=self.view)
            return
        try:
            project = self.service.get_project(project_id)
            tasks = self.service.list_tasks(project_id)
        except ValueError as error:
            messagebox.showerror("Trenowanie YOLO", str(error), parent=self.view)
            return
        if not tasks:
            messagebox.showinfo("Trenowanie YOLO", "Wybrany projekt nie ma tasków.", parent=self.view)
            return
        default_model = self._resolve_default_yolo_model(project_id)
        if default_model is None:
            messagebox.showinfo(
                "Trenowanie YOLO",
                "Trening YOLO obsługuje projekty z bboxami, segmentacją albo keypointami.",
                parent=self.view,
            )
            return
        cuda_available, cuda_name = self.labels_checks_service.get_compute_device_info()
        payload = YoloTrainingDialog(self.view, project.name, tasks, default_model, cuda_available, cuda_name).show()
        if not payload:
            return

        segment_epochs = int(payload.get("segment_epochs") or 0)
        log_lines = [
            f"Projekt: {project.name}. Taski: {len(payload['task_ids'])}.",
            *self._yolo_training_log_lines(payload),
        ]
        self._run_yolo_training(
            "Trenowanie YOLO",
            "Trening modelu",
            log_lines,
            lambda progress_callback: self.labels_checks_service.train_yolo(
                project_id,
                [int(task_id) for task_id in payload["task_ids"]],
                str(payload["model_path"]),
                int(payload["epochs"]),
                int(payload["image_size"]),
                int(payload["batch_size"]),
                int(payload["validation_percent"]),
                str(payload["device"]),
                output_model_path=str(payload["output_model_path"]) if payload.get("output_model_path") else None,
                progress_callback=progress_callback,
                segment_epochs=segment_epochs,
            ),
            lambda weights: f"Trening zakończony. Zapisany model:\n{weights}",
        )

    def _yolo_training_log_lines(self, payload: dict[str, object]) -> list[str]:
        lines = [
            f"Podział danych: trening {100 - int(payload['validation_percent'])}% | "
            f"walidacja {int(payload['validation_percent'])}%.",
            f"Wybrane urządzenie: {self.labels_checks_service.describe_compute_device(str(payload['device']))}.",
            f"Batch size: {int(payload['batch_size'])}.",
        ]
        segment_epochs = int(payload.get("segment_epochs") or 0)
        if 0 < segment_epochs < int(payload["epochs"]):
            lines.append(f"Trening etapami: {segment_epochs} epok w etapie (łącznie {int(payload['epochs'])}).")
        return lines

    def _yolo_training_busy(self, title: str) -> bool:
        """The training progress window does not block the main window: allow one training at a time."""
        if self._yolo_training_active:
            messagebox.showinfo(title, "Trening YOLO jest już w toku. Poczekaj na jego zakończenie.", parent=self.view)
            return True
        return False

    def _run_yolo_training(self, title: str, phase_label: str, log_lines: list[str], run, finished_message) -> None:
        """Run a YOLO training (``run(progress_callback) -> YoloTrainingResult``) and its next segments.

        After a segment the training is paused on disk and its memory is freed; the user goes on
        right away or later with "Wznów trening"."""
        while True:
            result, error, resumable = self._run_yolo_training_segment(title, phase_label, log_lines, run)
            if error is not None:
                message = str(error)
                if resumable:
                    message += (
                        "\n\nTrening można wznowić od ostatniej ukończonej epoki przyciskiem „Wznów trening” "
                        "(np. z mniejszym batch size, jeśli zabrakło pamięci)."
                    )
                messagebox.showerror(title, message, parent=self.view)
                return
            if result.finished:
                messagebox.showinfo(title, finished_message(result.weights), parent=self.view)
                return
            next_end = result.next_segment_end
            if not messagebox.askyesno(
                title,
                f"Etap zakończony: wykonano {result.completed_epochs} z {result.total_epochs} epok.\n\n"
                f"Model pośredni (można go już używać):\n{result.weights}\n\n"
                f"Uruchomić teraz kolejny etap (epoki {result.completed_epochs + 1}-{next_end})?\n\n"
                "Po wybraniu „Nie” trening czeka zapisany na dysku, a pamięć RAM i VRAM jest zwolniona. "
                "Wrócisz do niego przyciskiem „Wznów trening”, także po ponownym uruchomieniu aplikacji.",
                parent=self.view,
            ):
                return
            session_dir = result.session_dir
            log_lines = [
                f"Wznowienie treningu: {session_dir}",
                f"Etap: epoki {result.completed_epochs + 1}-{next_end} z {result.total_epochs}.",
            ]

            def resume_next_segment(progress_callback, session_dir=session_dir):
                return self.labels_checks_service.resume_yolo_training(session_dir, progress_callback=progress_callback)

            run = resume_next_segment

    def _run_yolo_training_segment(self, title: str, phase_label: str, log_lines: list[str], run):
        """Run ``run`` in a worker thread with the training progress window.

        Returns (result, error, resumable); ``resumable``: the training got past its first epoch
        (or was resumed), so an error leaves a checkpoint to resume from."""
        progress_dialog = TrainingProgressDialog(self.view, title)
        for line in log_lines:
            progress_dialog.append_log(line)
        event_queue: Queue = Queue()
        state: dict[str, object] = {"done": False, "result": None, "error": None, "resumable": False}

        def on_progress(phase: str, completed: float, total: int, text: str | None) -> None:
            event_queue.put(("progress", phase, completed, total, text))

        def worker() -> None:
            try:
                event_queue.put(("done", run(on_progress)))
            except Exception as error:
                # The traceback keeps the trainer's frames (model, optimizer, CUDA tensors) alive.
                event_queue.put(("error", error.with_traceback(None)))

        phase_labels = {"dataset": "Przygotowanie datasetu", "training": phase_label}

        def poll_queue() -> None:
            while True:
                try:
                    event = event_queue.get_nowait()
                except Empty:
                    break
                if event[0] == "progress":
                    _, phase, completed, total, text = event
                    # Reports with text come at epoch ends (batch reports have none), after last.pt is saved.
                    if str(phase) == "training" and text is not None and float(completed) >= 1:
                        state["resumable"] = True
                    progress_dialog.update_training(
                        phase_labels.get(str(phase), str(phase)),
                        float(completed),
                        int(total),
                        None if text is None else str(text),
                    )
                elif event[0] == "done":
                    state["done"] = True
                    state["result"] = event[1]
                elif event[0] == "error":
                    state["done"] = True
                    state["error"] = event[1]
            if bool(state["done"]):
                if progress_dialog.winfo_exists():
                    progress_dialog.close()
                return
            if progress_dialog.winfo_exists():
                self.view.after(100, poll_queue)

        self._yolo_training_active = True
        try:
            self._start_worker(worker)
            self.view.after(0, poll_queue)
            progress_dialog.wait_window(progress_dialog)
        finally:
            self._yolo_training_active = False
        self.labels_checks_service.release_training_memory()
        return state["result"], state["error"], bool(state["resumable"])

    def open_resume_yolo_training_dialog(self) -> None:
        title = "Wznów trening YOLO"
        if self._yolo_training_busy(title):
            return
        sessions = self.labels_checks_service.list_resumable_yolo_trainings()
        if not sessions:
            messagebox.showinfo(
                title,
                "Brak wstrzymanych treningów YOLO.\n\n"
                "Trening etapami włączysz opcją „Trenuj etapami” w oknie „Trenuj YOLO” albo „Dotrenuj YOLO”.",
                parent=self.view,
            )
            return
        cuda_available, cuda_name = self.labels_checks_service.get_compute_device_info()

        def discard(session_dir: str) -> list[dict[str, object]]:
            self.labels_checks_service.discard_yolo_training(session_dir)
            return self.labels_checks_service.list_resumable_yolo_trainings()

        payload = ResumeYoloTrainingDialog(self.view, sessions, cuda_available, cuda_name, discard).show()
        if not payload:
            return
        session = payload["session"]
        session_dir = str(session["session_dir"])
        completed = int(session.get("completed_epochs") or 0)
        total = int(session.get("total_epochs") or 0)
        segment_epochs = int(payload["segment_epochs"])
        segment_end = total if segment_epochs <= 0 else min(total, completed + segment_epochs)
        log_lines = [
            f"Projekt: {session.get('project_name') or '-'}.",
            f"Wznowienie treningu: {session_dir}",
            f"Etap: epoki {completed + 1}-{segment_end} z {total}.",
            f"Wybrane urządzenie: {self.labels_checks_service.describe_compute_device(str(payload['device']))}.",
            f"Batch size: {int(payload['batch_size'])}.",
        ]
        self._run_yolo_training(
            "Trenowanie YOLO",
            "Trening modelu",
            log_lines,
            lambda progress_callback: self.labels_checks_service.resume_yolo_training(
                session_dir,
                segment_epochs=segment_epochs,
                batch_size=int(payload["batch_size"]),
                device=str(payload["device"]),
                progress_callback=progress_callback,
            ),
            lambda weights: f"Trening zakończony. Zapisany model:\n{weights}",
        )

    def _resolve_default_yolo_model(self, project_id: int) -> str | None:
        labels = self.repository.list_label_templates(project_id)
        label_types = {label.label_type for label in labels}
        if label_types <= {"Bounding box"}:
            return "yolo26n.pt"
        if label_types <= {"Polygon", "Segmentacja (maska)"}:
            return "yolo11n-seg.pt"
        if label_types <= {"Skeleton", "Point"}:
            return "yolo11n-pose.pt"
        return None

    def open_yolo_finetune_dialog(self) -> None:
        if self._yolo_training_busy("Dotrenowanie YOLO"):
            return
        projects = self.service.list_projects()
        project_options: list[dict[str, object]] = []
        for project in projects:
            default_model = self._resolve_default_yolo_model(project.id)
            if default_model is None:
                continue
            tasks = self.service.list_tasks(project.id)
            if not tasks:
                continue
            project_options.append(
                {
                    "project_id": project.id,
                    "project_name": project.name,
                    "tasks": list(tasks),
                    "default_model": default_model,
                }
            )
        if not project_options:
            messagebox.showinfo(
                "Dotrenowanie YOLO",
                "Brak projektów z taskami, które obsługują trening YOLO (bbox, segmentacja lub keypointy).",
                parent=self.view,
            )
            return

        preferred_project_id = self.current_project_id or self.view.get_selected_project_id()
        if preferred_project_id is None:
            preferred_project_id = int(project_options[0]["project_id"])

        initial_task_ids: list[int] = []
        if self.current_task_id is not None:
            for option in project_options:
                if int(option["project_id"]) != preferred_project_id:
                    continue
                option_task_ids = {task.id for task in option["tasks"]}
                if self.current_task_id in option_task_ids:
                    initial_task_ids = [self.current_task_id]
                break

        cuda_available, cuda_name = self.labels_checks_service.get_compute_device_info()
        payload = FineTuneYoloDialog(
            self.view,
            project_options,
            cuda_available,
            cuda_name,
            initial_project_id=preferred_project_id,
            initial_task_ids=initial_task_ids,
        ).show()
        if not payload:
            return

        selected_project_id = int(payload["project_id"])
        try:
            selected_project = self.service.get_project(selected_project_id)
        except ValueError as error:
            messagebox.showerror("Dotrenowanie YOLO", str(error), parent=self.view)
            return

        log_lines = [
            f"Projekt: {selected_project.name}. Taski: {len(payload['task_ids'])}.",
            f"Wagi startowe: {payload['model_path']}",
            *self._yolo_training_log_lines(payload),
        ]
        self._run_yolo_training(
            "Dotrenowanie YOLO",
            "Dotrenowanie modelu",
            log_lines,
            lambda progress_callback: self.labels_checks_service.train_yolo(
                selected_project_id,
                [int(task_id) for task_id in payload["task_ids"]],
                str(payload["model_path"]),
                int(payload["epochs"]),
                int(payload["image_size"]),
                int(payload["batch_size"]),
                int(payload["validation_percent"]),
                str(payload["device"]),
                output_model_path=str(payload["output_model_path"]) if payload.get("output_model_path") else None,
                progress_callback=progress_callback,
                segment_epochs=int(payload.get("segment_epochs") or 0),
            ),
            lambda weights: f"Dotrenowanie zakończone. Zapisany model:\n{weights}",
        )

    def open_checked_image(
        self,
        task_id: int,
        image_id: int,
        image_order: list[int] | None = None,
        result_page: int = 0,
        image_order_label: str | None = None,
    ) -> None:
        if image_order:
            if image_order_label == KEYPOINT_VALIDATION_ORDER_LABEL:
                self._keypoint_validation_page = max(0, int(result_page))
            elif image_order_label == POSITION_ORDER_LABEL:
                self._position_page = max(0, int(result_page))
            elif image_order_label == DUPLICATES_ORDER_LABEL:
                if isinstance(self._duplicate_results, dict):
                    self._duplicate_results["page"] = max(0, int(result_page))
            elif image_order_label != OVERLAP_ORDER_LABEL:
                self._model_loop_results_page = max(0, int(result_page))
        self._task_image_order = list(image_order) if image_order else None
        self._task_image_order_label = image_order_label if image_order else None
        self.current_task_id = task_id
        self._task_workspace_cache = self.service.get_task_workspace(task_id)
        workspace = self._apply_task_image_order(self._task_workspace_cache)
        image_index = next((index for index, image in enumerate(workspace["images"]) if image.id == image_id), None)
        if image_index is None:
            messagebox.showerror("Weryfikacja", "Nie znaleziono wybranego obrazu.", parent=self.view)
            return
        self.current_page = "task"
        self.current_task_id = task_id
        self.current_project_id = workspace["project"].id
        self.current_image_index = image_index
        self._last_image_id_by_task[task_id] = image_id
        self.view.show_task_page(workspace, self.current_image_index)

    def return_to_model_loop_results(self, task_id: int) -> None:
        if self._task_image_order_label == OVERLAP_ORDER_LABEL:
            self._task_image_order = None
            self._task_image_order_label = None
            self.find_task_annotation_overlaps(task_id)
            return
        if self._task_image_order_label == KEYPOINT_VALIDATION_ORDER_LABEL:
            self.show_keypoint_validation_results(task_id)
            return
        if self._task_image_order_label == DUPLICATES_ORDER_LABEL:
            self.show_duplicate_results(task_id)
            return
        if self._task_image_order_label == POSITION_ORDER_LABEL:
            self.show_label_position_results(task_id)
            return
        if self._model_loop_results_task_id != task_id:
            self.open_labels_checks_task(task_id)
            return
        try:
            workspace = self.service.get_task_workspace(task_id)
        except ValueError as error:
            messagebox.showerror("Weryfikacja", str(error), parent=self.view)
            return
        self.current_page = "labels-checks"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        self.current_image_index = 0
        self._task_image_order = None
        self._task_image_order_label = None
        self._task_workspace_cache = workspace
        active_image_ids = {image.id for image in workspace["images"]}
        self._model_loop_results = [
            item
            for item in self._model_loop_results
            if int(item["image_id"]) in active_image_ids
        ]
        self.view.show_model_loop_results(
            workspace,
            self._model_loop_results,
            initial_page=self._model_loop_results_page,
        )

    def show_info_page(self) -> None:
        self.current_page = "info"
        self.view.show_info_page(self.service.get_info_description())

    def show_documentation_page(self) -> None:
        self.current_page = "docs"
        self.view.show_info_page(self.service.get_documentation_description(), title="Dokumentacja")

    def open_create_project_dialog(self) -> None:
        dialog = CreateProjectDialog(
            self.view,
            default_storage_folder=self.service.get_default_projects_root(),
        )
        payload = dialog.show()
        if not payload:
            return

        labels = [
            LabelTemplate(
                id=None,
                name=item["name"],
                label_type=item["label_type"],
                preview_image_path=item["preview_image_path"],
                preview_definition=item["preview_definition"],
            )
            for item in payload["labels"]
        ]

        try:
            project_id = self.service.create_project(
                payload["name"],
                payload["project_type"],
                labels,
                payload["storage_folder"],
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("Blad walidacji", str(error), parent=self.view)
            return

        self.open_project(project_id)

    def open_edit_project_dialog(self, project_id: int) -> None:
        try:
            project, existing_labels = self.service.get_project_edit_data(project_id)
        except ValueError as error:
            messagebox.showerror("Edycja projektu", str(error), parent=self.view)
            return

        dialog = CreateProjectDialog(
            self.view,
            initial_project={
                "name": project.name,
                "project_type": project.project_type,
                "storage_folder": project.storage_path or "",
                "labels": [
                    {
                        "id": label.id,
                        "name": label.name,
                        "label_type": label.label_type,
                        "preview_image_path": label.preview_image_path,
                        "preview_definition": label.preview_definition,
                    }
                    for label in existing_labels
                ],
            },
        )
        payload = dialog.show()
        if not payload:
            return

        labels = [
            LabelTemplate(
                id=int(item["id"]) if item.get("id") is not None else None,
                name=str(item["name"]),
                label_type=str(item["label_type"]),
                preview_image_path=str(item["preview_image_path"]) if item.get("preview_image_path") else None,
                preview_definition=item.get("preview_definition") if isinstance(item.get("preview_definition"), dict) else None,
            )
            for item in payload["labels"]
        ]
        annotation_impact = self.service.get_project_edit_annotation_impact(project_id, labels)
        if annotation_impact and not messagebox.askyesno(
            "Usuwanie powiązanych adnotacji",
            f"Usunięcie etykiet lub zmiana ich typu usunie {annotation_impact} powiązanych adnotacji. Kontynuować?",
            parent=self.view,
        ):
            return

        error = self._run_background_action_with_progress(
            "Edycja projektu",
            "Zapisywanie zmian projektu...",
            lambda: self.service.update_project(project_id, str(payload["name"]), labels),
        )
        if error is not None:
            messagebox.showerror("Edycja projektu", str(error), parent=self.view)
            return

        self._invalidate_task_workspace_cache()
        if self.current_page == "project" and self.current_project_id == project_id:
            self.open_project(project_id)
        else:
            self.show_projects_page()

    def open_export_dialog(self) -> None:
        project_id = self.current_project_id
        if project_id is None:
            project_id = self.view.get_selected_project_id()

        if project_id is None:
            messagebox.showinfo("Eksport", "Najpierw wybierz projekt.", parent=self.view)
            return

        try:
            export_formats = self.service.get_available_export_formats(project_id)
        except ValueError as error:
            messagebox.showerror("Eksport", str(error), parent=self.view)
            return
        dialog = ExportDialog(self.view, export_formats)
        payload = dialog.show()
        if not payload:
            return

        result: dict[str, object] = {}
        error = self._run_background_action_with_progress(
            "Eksport",
            "Eksportowanie datasetu...",
            lambda: result.__setitem__(
                "export_dir",
                self.service.export_project(
                    project_id=project_id,
                    export_format=payload["export_format"],
                    split=payload["split"],
                    include_images=payload["include_images"],
                    destination_folder=payload["destination_folder"],
                ),
            ),
        )
        if error is not None:
            # OSError (permissions, disk full, unreadable image) used to escape as an unhandled Tk error.
            messagebox.showerror("Eksport", str(error), parent=self.view)
            return

        report = self.service.pop_last_export_report() or {}
        message = f"Dane zostaly zapisane do:\n{result.get('export_dir')}"
        skipped = int(report.get("skipped_missing_images", 0) or 0)
        if skipped:
            examples = "\n".join(str(path) for path in list(report.get("missing_image_examples") or [])[:3])
            message += f"\n\nPominieto {skipped} obrazow, ktorych plikow nie ma na dysku, np.:\n{examples}"
        messagebox.showinfo("Eksport zakonczony", message, parent=self.view)

    def open_import_dataset_dialog(self) -> None:
        project_id = self.current_project_id
        if project_id is None:
            project_id = self.view.get_selected_project_id()

        dialog = ImportDatasetDialog(self.view, self.service.DATASET_IMPORT_FORMATS)
        payload = dialog.show()
        if not payload:
            return

        dataset_folder = payload["dataset_folder"]
        dataset_format = payload["dataset_format"]
        default_task_name = Path(dataset_folder).name or "imported_task"
        task_name = str(payload.get("task_name") or "").strip() or default_task_name

        try:
            allowed_label_types = self._resolve_allowed_label_types(dataset_folder, dataset_format)
        except ValueError as error:
            messagebox.showerror("Import datasetu", str(error), parent=self.view)
            return
        if allowed_label_types == []:
            return

        if project_id is None:
            try:
                created_project_id, _task_id = self._run_dataset_import_with_progress(
                    lambda progress_callback: self.service.import_dataset_with_auto_project(
                        dataset_folder=dataset_folder,
                        dataset_format=dataset_format,
                        task_name=task_name,
                        project_name=Path(dataset_folder).name,
                        storage_folder=self.service.get_default_projects_root(),
                        allowed_label_types=allowed_label_types,
                        progress_callback=progress_callback,
                    )
                )
            except ValueError as error:
                messagebox.showerror("Import datasetu", str(error), parent=self.view)
                return

            report = self.service.pop_last_dataset_import_report() or {}
            skipped = int(report.get("skipped_missing_images", 0))
            self.open_project(created_project_id)
            message = "Dataset zostal zaimportowany. Utworzono nowy projekt i task automatycznie."
            if skipped > 0:
                message += f"\n\nPominieto {skipped} obrazow, bo nie znaleziono ich plikow dla annotacji."
            messagebox.showinfo(
                "Import datasetu",
                message,
                parent=self.view,
            )
            return

        try:
            self._run_dataset_import_with_progress(
                lambda progress_callback: self.service.create_task(
                    project_id=project_id,
                    task_name=task_name,
                    dataset_folder=dataset_folder,
                    image_paths=[],
                    video_path="",
                    frame_stride=30,
                    import_mode="dataset",
                    dataset_format=dataset_format,
                    allowed_label_types=allowed_label_types,
                    progress_callback=progress_callback,
                )
            )
        except ValueError as error:
            messagebox.showerror("Import datasetu", str(error), parent=self.view)
            return

        report = self.service.pop_last_dataset_import_report() or {}
        skipped = int(report.get("skipped_missing_images", 0))
        if skipped > 0:
            messagebox.showinfo(
                "Import datasetu",
                f"Pominieto {skipped} obrazow, bo nie znaleziono ich plikow dla annotacji.",
                parent=self.view,
            )

        if self.current_project_id == project_id:
            self.open_project(project_id)
            return
        self.show_projects_page()

    def open_project(self, project_id: int) -> None:
        try:
            project = self.service.get_project(project_id)
        except ValueError as error:
            messagebox.showerror("Projekt", str(error), parent=self.view)
            self.show_projects_page()
            return

        self.current_page = "project"
        self.current_project_id = project_id
        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        self.view.show_project_page(project, self.service.list_tasks(project_id))

    def open_create_task_dialog(self) -> None:
        if self.current_project_id is None:
            return

        initial_task_dialog_config = (
            dict(self.session_state.last_task_dialog_config)
            if isinstance(self.session_state.last_task_dialog_config, dict)
            else None
        )
        dialog = CreateTaskDialog(self.view, initial_config=initial_task_dialog_config)
        payload = dialog.show()
        if not payload:
            return

        dialog_state = payload.get("dialog_state")
        if isinstance(dialog_state, dict):
            self.session_state.last_task_dialog_config = dict(dialog_state)
            self._save_session_state()

        try:
            if payload["import_mode"] == "dataset":
                allowed_label_types = self._resolve_allowed_label_types(payload["dataset_folder"], payload.get("dataset_format", ""))
                if allowed_label_types == []:
                    return
                self._run_dataset_import_with_progress(
                    lambda progress_callback: self.service.create_task(
                        project_id=self.current_project_id,
                        task_name=payload["task_name"],
                        dataset_folder=payload["dataset_folder"],
                        dataset_folders=payload.get("dataset_folders", []),
                        image_paths=payload["image_paths"],
                        video_path=payload["video_path"],
                        video_paths=payload.get("video_paths", []),
                        frame_stride=payload["frame_stride"],
                        import_mode=payload["import_mode"],
                        dataset_format=payload.get("dataset_format", ""),
                        allowed_label_types=allowed_label_types,
                        progress_callback=progress_callback,
                    )
                )
            elif payload["import_mode"] == "video":
                self._run_video_import_with_progress(
                    lambda progress_callback: self.service.create_task(
                        project_id=self.current_project_id,
                        task_name=payload["task_name"],
                        dataset_folder=payload["dataset_folder"],
                        dataset_folders=payload.get("dataset_folders", []),
                        image_paths=payload["image_paths"],
                        video_path=payload["video_path"],
                        video_paths=payload.get("video_paths", []),
                        frame_stride=payload["frame_stride"],
                        import_mode=payload["import_mode"],
                        dataset_format=payload.get("dataset_format", ""),
                        progress_callback=progress_callback,
                    )
                )
            else:
                project_id = self.current_project_id
                error = self._run_background_action_with_progress(
                    "Task",
                    "Tworzenie taska i dodawanie obrazów...",
                    lambda: self.service.create_task(
                        project_id=project_id,
                        task_name=payload["task_name"],
                        dataset_folder=payload["dataset_folder"],
                        dataset_folders=payload.get("dataset_folders", []),
                        image_paths=payload["image_paths"],
                        video_path=payload["video_path"],
                        video_paths=payload.get("video_paths", []),
                        frame_stride=payload["frame_stride"],
                        import_mode=payload["import_mode"],
                        dataset_format=payload.get("dataset_format", ""),
                    ),
                )
                if error is not None:
                    raise error
        except (OSError, ValueError) as error:
            messagebox.showerror("Task", str(error), parent=self.view)
            return

        if payload.get("import_mode") == "dataset":
            report = self.service.pop_last_dataset_import_report() or {}
            skipped = int(report.get("skipped_missing_images", 0))
            if skipped > 0:
                messagebox.showinfo(
                    "Task",
                    f"Pominieto {skipped} obrazow, bo nie znaleziono ich plikow dla annotacji.",
                    parent=self.view,
                )

        self.open_project(self.current_project_id)

    def open_merge_projects_dialog(self) -> None:
        projects = self.service.list_projects()
        if len(projects) < 2:
            messagebox.showinfo(
                "Scalanie projektow",
                "Potrzebujesz co najmniej dwoch projektow.",
                parent=self.view,
            )
            return

        dialog = MergeProjectsDialog(self.view, options=[(item.id, item.name) for item in projects])
        payload = dialog.show()
        if not payload:
            return

        source_ids = [int(source_id) for source_id in payload.get("source_ids", [])]
        target_id = int(payload["target_id"])
        delete_sources = bool(payload.get("delete_sources", False))
        selected_project_ids = set(source_ids) | {target_id}
        label_origins: dict[tuple[str, str], list[str]] = {}
        for project in projects:
            if project.id not in selected_project_ids:
                continue
            for label in self.repository.list_label_templates(project.id):
                key = (label.name, label.label_type)
                label_origins.setdefault(key, []).append(project.name)

        matching_labels = {
            key: origins
            for key, origins in label_origins.items()
            if len(origins) > 1
        }
        merge_matching_labels = True
        if matching_labels:
            conflict_lines = [
                f"- {name} ({label_type}): {', '.join(origins)}"
                for (name, label_type), origins in sorted(matching_labels.items())
            ]
            preview = "\n".join(conflict_lines[:10])
            if len(conflict_lines) > 10:
                preview += f"\n... i jeszcze {len(conflict_lines) - 10}"
            merge_choice = messagebox.askyesnocancel(
                "Sposob scalania etykiet",
                "Wybrane projekty zawieraja etykiety o tej samej nazwie i typie:\n\n"
                f"{preview}\n\n"
                "Tak - polacz je w jedna wspolna etykiete.\n"
                "Nie - zachowaj osobne etykiety (nazwa etykiety z projektu zrodlowego otrzyma dopisek).\n"
                "Anuluj - przerwij scalanie.",
                parent=self.view,
            )
            if merge_choice is None:
                return
            merge_matching_labels = bool(merge_choice)

        source_names = {item.id: item.name for item in projects}

        def merge_action(report, _cancel_event) -> dict[str, object]:
            merged = 0
            deleted = 0
            total = len(source_ids)
            # Each source project is one step (two with deleting it); the images it copies fill its step.
            steps = total * (2 if delete_sources else 1)
            try:
                for index, source_id in enumerate(source_ids, start=1):
                    project_name = source_names.get(source_id, f"ID {source_id}")
                    report(index - 1, steps, f"Scalanie projektu {index}/{total}: {project_name}", f"Scalone projekty: {merged} / {total}")
                    with progress.stage(index - 1, steps):
                        self.service.merge_projects(source_id, target_id, merge_matching_labels)
                    merged += 1
                if delete_sources:
                    for index, source_id in enumerate(source_ids, start=1):
                        report(total + index - 1, steps, f"Usuwanie projektu źródłowego {index}/{total}", f"Scalone projekty: {merged} / {total}")
                        try:
                            with progress.stage(total + index - 1, steps):
                                self.service.delete_project(source_id)
                            deleted += 1
                        except ValueError:
                            continue
                report(steps, steps)
            except Exception as error:  # noqa: BLE001 - reported together with the number of merged projects
                return {"merged": merged, "deleted": deleted, "error": error}
            return {"merged": merged, "deleted": deleted, "error": None}

        result, error, _cancelled = self._run_with_loading(
            "Scalanie projektow",
            "Rozpoczynanie scalania projektow...",
            merge_action,
            details_text=f"Scalone projekty: 0 / {len(source_ids)}",
        )
        result = result if isinstance(result, dict) else {"merged": 0, "deleted": 0, "error": error}
        error = error or result.get("error")
        merged_count = int(result.get("merged") or 0)
        self._invalidate_task_workspace_cache()
        if error is not None:
            messagebox.showerror(
                "Scalanie projektow",
                f"Scalanie przerwane. Scalone projekty: {merged_count}/{len(source_ids)}.\n\n{error}",
                parent=self.view,
            )
            self.show_projects_page()
            return

        summary = f"Scalono {merged_count} projektow do wybranego projektu."
        if delete_sources:
            summary += f"\nUsunieto projekty zrodlowe: {int(result.get('deleted') or 0)}."
        messagebox.showinfo("Scalanie projektow", summary, parent=self.view)
        self.show_projects_page()

    def delete_project(self) -> None:
        project_id = self.current_project_id
        if project_id is None:
            project_id = self.view.get_selected_project_id()
        if project_id is None:
            messagebox.showinfo("Usuwanie projektu", "Najpierw wybierz projekt.", parent=self.view)
            return

        try:
            project = self.service.get_project(project_id)
        except ValueError as error:
            messagebox.showerror("Usuwanie projektu", str(error), parent=self.view)
            self.show_projects_page()
            return

        if not messagebox.askyesno(
            "Usuwanie projektu",
            f"Czy na pewno usunac projekt '{project.name}' wraz z jego taskami?",
            parent=self.view,
        ):
            return

        error = self._run_background_action_with_progress(
            "Usuwanie projektu",
            f"Usuwanie projektu '{project.name}'...",
            lambda: self.service.delete_project(project_id),
        )
        if error is not None:
            messagebox.showerror("Usuwanie projektu", str(error), parent=self.view)
            return

        self.current_project_id = None
        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        self.show_projects_page()

    def open_merge_tasks_dialog(self) -> None:
        if self.current_project_id is None:
            return

        tasks = self.service.list_tasks(self.current_project_id)
        if len(tasks) < 2:
            messagebox.showinfo(
                "Scalanie taskow",
                "Potrzebujesz co najmniej dwoch taskow w projekcie.",
                parent=self.view,
            )
            return

        dialog = MergeTasksDialog(self.view, options=[(item.id, item.name) for item in tasks])
        payload = dialog.show()
        if not payload:
            return

        source_ids = [int(source_id) for source_id in payload.get("source_ids", [])]
        target_id = int(payload["target_id"])
        delete_sources = bool(payload.get("delete_sources", False))

        task_names = {item.id: item.name for item in tasks}

        def merge_action(report, _cancel_event) -> dict[str, object]:
            merged = 0
            deleted = 0
            total = len(source_ids)
            # Each source task is one step (two with deleting it); the images it copies fill its step.
            steps = total * (2 if delete_sources else 1)
            try:
                for index, source_id in enumerate(source_ids, start=1):
                    task_name = task_names.get(source_id, f"ID {source_id}")
                    report(index - 1, steps, f"Scalanie taska {index}/{total}: {task_name}", f"Scalone taski: {merged} / {total}")
                    with progress.stage(index - 1, steps):
                        self.service.merge_tasks(source_id, target_id)
                    merged += 1
                if delete_sources:
                    for index, source_id in enumerate(source_ids, start=1):
                        report(total + index - 1, steps, f"Usuwanie taska źródłowego {index}/{total}", f"Scalone taski: {merged} / {total}")
                        try:
                            with progress.stage(total + index - 1, steps):
                                self.service.delete_task(source_id)
                            deleted += 1
                        except ValueError:
                            continue
                report(steps, steps)
            except Exception as error:  # noqa: BLE001 - reported together with the number of merged tasks
                return {"merged": merged, "deleted": deleted, "error": error}
            return {"merged": merged, "deleted": deleted, "error": None}

        result, error, _cancelled = self._run_with_loading(
            "Scalanie taskow",
            "Rozpoczynanie scalania taskow...",
            merge_action,
            details_text=f"Scalone taski: 0 / {len(source_ids)}",
        )
        result = result if isinstance(result, dict) else {"merged": 0, "deleted": 0, "error": error}
        error = error or result.get("error")
        merged_count = int(result.get("merged") or 0)
        deleted_count = int(result.get("deleted") or 0)
        self._invalidate_task_workspace_cache()
        if error is not None:
            messagebox.showerror(
                "Scalanie taskow",
                f"Scalanie przerwane. Scalone taski: {merged_count}/{len(source_ids)}.\n\n{error}",
                parent=self.view,
            )
            self.open_project(self.current_project_id)
            return

        summary = f"Scalono {merged_count} taskow do wybranego taska."
        if delete_sources:
            summary += f"\nUsunieto taski zrodlowe: {deleted_count}."

        messagebox.showinfo("Scalanie taskow", summary, parent=self.view)

        self.open_project(self.current_project_id)

    def open_split_task_dialog(self) -> None:
        if self.current_project_id is None:
            return
        tasks = [task for task in self.service.list_tasks(self.current_project_id) if task.image_count >= 2]
        if not tasks:
            messagebox.showinfo(
                "Podział taska",
                "Projekt nie zawiera taska z co najmniej dwoma obrazami.",
                parent=self.view,
            )
            return
        selected_task_id = self.view.get_selected_task_id()
        payload = SplitTaskDialog(self.view, tasks, selected_task_id).show()
        if not payload:
            return
        task_id = int(payload["task_id"])
        part_count = int(payload["part_count"])
        delete_source = bool(payload["delete_source"])
        created_task_ids, error, _cancelled = self._run_with_loading(
            "Podział taska",
            f"Dzielenie taska na {part_count} części...",
            lambda _report, _cancel_event: self.service.split_task(task_id, part_count, delete_source),
        )
        if error is not None:
            messagebox.showerror("Podział taska", str(error), parent=self.view)
            return
        created_task_ids = list(created_task_ids or [])
        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        messagebox.showinfo(
            "Podział taska",
            f"Utworzono {len(created_task_ids)} nowych tasków."
            + ("\nOryginalny task został usunięty." if delete_source else "\nOryginalny task pozostał bez zmian."),
            parent=self.view,
        )
        self.open_project(self.current_project_id)

    def open_label_manager_dialog(self, project_id: int | None = None, task_id: int | None = None) -> None:
        """Rename or delete labels in the whole project or in one task (task_id preselects the scope)."""
        project_id = project_id or self.current_project_id
        if project_id is None:
            messagebox.showinfo("Etykiety w zbiorze", "Najpierw otwórz projekt.", parent=self.view)
            return
        try:
            project = self.service.get_project(project_id)
            tasks = sorted(self.service.list_tasks(project_id), key=lambda item: item.name.casefold())
        except ValueError as error:
            messagebox.showerror("Etykiety w zbiorze", str(error), parent=self.view)
            return

        payload = LabelManagerDialog(
            self.view,
            project.name,
            tasks,
            load_usage=lambda scope_task_id: self.service.get_label_usage(project_id, scope_task_id),
            rename_label=lambda label_id, new_name, scope_task_id: self.service.rename_label(
                project_id, label_id, new_name, scope_task_id
            ),
            delete_label=lambda label_id, scope_task_id: self.service.delete_label(project_id, label_id, scope_task_id),
            initial_task_id=task_id,
        ).show()
        if not payload or not payload.get("changed"):
            return

        self._invalidate_task_workspace_cache()
        if self.current_page == "task" and self.current_task_id is not None:
            # The label list of the page changed as well: build the page anew on the same image.
            self.view.invalidate_task_page()
            self.open_task(self.current_task_id, preserve_image_order=True)
        elif self.current_page == "project" and self.current_project_id == project_id:
            self.open_project(project_id)

    def open_move_task_dialog(self) -> None:
        if self.current_project_id is None:
            return
        source_project = self.service.get_project(self.current_project_id)
        tasks = self.service.list_tasks(source_project.id)
        if not tasks:
            messagebox.showinfo("Przenoszenie taska", "Projekt nie zawiera tasków.", parent=self.view)
            return
        target_projects = [
            project
            for project in self.service.list_projects()
            if project.id != source_project.id and project.project_type == source_project.project_type
        ]
        if not target_projects:
            messagebox.showinfo(
                "Przenoszenie taska",
                "Brak innego projektu tego samego typu, do którego można przenieść task.",
                parent=self.view,
            )
            return

        payload = MoveTaskDialog(
            self.view,
            [(task.id, task.name) for task in tasks],
            [(project.id, project.name) for project in target_projects],
            self.view.get_selected_task_id(),
        ).show()
        if not payload:
            return
        task_id = int(payload["task_id"])
        target_project_id = int(payload["target_project_id"])
        task = next(item for item in tasks if item.id == task_id)
        target_project = next(item for item in target_projects if item.id == target_project_id)
        if not messagebox.askyesno(
            "Przenoszenie taska",
            f"Przenieść task '{task.name}' z projektu '{source_project.name}' do '{target_project.name}'?\n\n"
            "Brakujące etykiety zostaną dodane do projektu docelowego.",
            parent=self.view,
        ):
            return

        error = self._run_background_action_with_progress(
            "Przenoszenie taska",
            f"Przenoszenie taska '{task.name}'...",
            lambda: self.service.move_task(task_id, target_project_id),
        )
        if error is not None:
            messagebox.showerror("Przenoszenie taska", str(error), parent=self.view)
            self.open_project(source_project.id)
            return

        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        messagebox.showinfo(
            "Przenoszenie taska",
            f"Task '{task.name}' został przeniesiony do projektu '{target_project.name}'.",
            parent=self.view,
        )
        self.open_project(source_project.id)

    def delete_task(self) -> None:
        if self.current_project_id is None:
            messagebox.showinfo("Usuwanie taska", "Najpierw otworz projekt.", parent=self.view)
            return

        task_id = self.current_task_id or self.view.get_selected_task_id()
        if task_id is None:
            messagebox.showinfo("Usuwanie taska", "Najpierw wybierz task.", parent=self.view)
            return

        task = next((item for item in self.service.list_tasks(self.current_project_id) if item.id == task_id), None)
        if task is None:
            messagebox.showerror("Usuwanie taska", "Nie znaleziono wybranego taska.", parent=self.view)
            self.open_project(self.current_project_id)
            return

        if not messagebox.askyesno(
            "Usuwanie taska",
            f"Czy na pewno usunac task '{task.name}'?",
            parent=self.view,
        ):
            return

        error = self._run_background_action_with_progress(
            "Usuwanie taska",
            f"Usuwanie taska '{task.name}'...",
            lambda: self.service.delete_task(task_id),
        )
        if error is not None:
            messagebox.showerror("Usuwanie taska", str(error), parent=self.view)
            return

        self.current_task_id = None
        self.current_image_index = 0
        self._invalidate_task_workspace_cache()
        self.open_project(self.current_project_id)

    def open_task(
        self,
        task_id: int,
        preserve_image_order: bool = False,
        preferred_image_id: int | None = None,
    ) -> None:
        if not preserve_image_order:
            self._task_image_order = None
            self._task_image_order_label = None
        try:
            workspace = self._get_task_workspace(task_id, force_reload=self.current_task_id != task_id)
        except ValueError as error:
            messagebox.showerror("Task", str(error), parent=self.view)
            if self.current_project_id:
                self.open_project(self.current_project_id)
            return

        self.current_page = "task"
        self.current_project_id = workspace["project"].id
        self.current_task_id = task_id
        images = workspace["images"]
        if images:
            preferred_image_id = preferred_image_id or self._last_image_id_by_task.get(task_id)
            preferred_index = next(
                (index for index, image in enumerate(images) if image.id == preferred_image_id),
                None,
            )
            if preferred_index is not None:
                self.current_image_index = preferred_index
            else:
                self.current_image_index = max(0, min(self.current_image_index, len(images) - 1))
            self._last_image_id_by_task[task_id] = images[self.current_image_index].id
        else:
            self.current_image_index = 0
            self._last_image_id_by_task.pop(task_id, None)

        self.view.set_move_image_target_text(
            self._format_move_image_target(self._get_move_image_target(workspace["project"].id))
        )
        self.view.show_task_page(workspace, self.current_image_index)

    def change_image(
        self,
        step: int,
        combo_value: str = "",
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        if self.current_task_id is None:
            return

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if images and combo_value and annotation_definition is not None:
            image_id = images[self.current_image_index].id
            label_id = int(combo_value.split("|", maxsplit=1)[0])
            try:
                self.service.add_annotation(image_id, label_id, "", annotation_definition)
            except ValueError as error:
                messagebox.showerror("Adnotacje", str(error), parent=self.view)
                return
            workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
            images = workspace["images"]

        if not images:
            self.current_image_index = 0
        else:
            self.current_image_index = (self.current_image_index + step) % len(images)
            self._last_image_id_by_task[self.current_task_id] = images[self.current_image_index].id
        self.view.show_task_page(workspace, self.current_image_index)

    def change_to_next_unlabeled_image(
        self,
        combo_value: str = "",
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        self._change_to_unlabeled_image(1, combo_value, annotation_definition)

    def change_to_previous_unlabeled_image(
        self,
        combo_value: str = "",
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        self._change_to_unlabeled_image(-1, combo_value, annotation_definition)

    def _change_to_unlabeled_image(
        self,
        direction: int,
        combo_value: str = "",
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        """Go to the nearest image without annotations in ``direction`` (1 forward, -1 back), wrapping around."""
        if self.current_task_id is None:
            return

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if images and combo_value and annotation_definition is not None:
            image_id = images[self.current_image_index].id
            label_id = int(combo_value.split("|", maxsplit=1)[0])
            try:
                self.service.add_annotation(image_id, label_id, "", annotation_definition)
            except ValueError as error:
                messagebox.showerror("Adnotacje", str(error), parent=self.view)
                return
            workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
            images = workspace["images"]

        annotations = workspace["annotations"]
        step = -1 if direction < 0 else 1
        target_index = next(
            (
                (self.current_image_index + step * offset) % len(images)
                for offset in range(1, len(images))
                if not annotations.get(images[(self.current_image_index + step * offset) % len(images)].id)
            ),
            None,
        ) if images else None
        if target_index is None:
            message = "Brak poprzedniego obrazu bez etykiety." if step < 0 else "Brak kolejnego obrazu bez etykiety."
            messagebox.showinfo("Nawigacja", message, parent=self.view)
            return

        self.current_image_index = target_index
        self._last_image_id_by_task[self.current_task_id] = images[target_index].id
        self.view.show_task_page(workspace, self.current_image_index)

    def add_annotation(
        self,
        label_template_id: int,
        note: str,
        annotation_definition: dict[str, object] | None = None,
    ) -> None:
        if self.current_task_id is None:
            return

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            messagebox.showinfo("Adnotacje", "Ten task nie ma obrazow.", parent=self.view)
            return

        image_id = images[self.current_image_index].id
        try:
            self.service.add_annotation(image_id, label_template_id, note, annotation_definition)
        except ValueError as error:
            messagebox.showerror("Adnotacje", str(error), parent=self.view)
            return

        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def copy_annotation_from_previous_image(self, combo_value: str) -> None:
        if self.current_task_id is None:
            return
        if not combo_value:
            messagebox.showinfo("Adnotacje", "Najpierw wybierz etykiete do skopiowania.", parent=self.view)
            return

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            messagebox.showinfo("Adnotacje", "Ten task nie ma obrazow.", parent=self.view)
            return
        if self.current_image_index <= 0:
            messagebox.showinfo("Adnotacje", "To jest pierwsze zdjecie, nie ma skad skopiowac etykiety.", parent=self.view)
            return

        label_id = int(combo_value.split("|", maxsplit=1)[0])
        current_image = images[self.current_image_index]
        source_annotations = []
        for previous_index in range(self.current_image_index - 1, -1, -1):
            previous_image = images[previous_index]
            source_annotations = [
                annotation
                for annotation in workspace["annotations"].get(previous_image.id, [])
                if annotation.label_template_id == label_id
            ]
            if source_annotations:
                break

        if not source_annotations:
            messagebox.showinfo(
                "Adnotacje",
                "Na wczesniejszych zdjeciach nie ma annotacji dla wybranej etykiety.",
                parent=self.view,
            )
            return

        try:
            for source_annotation in source_annotations:
                self.service.add_annotation(
                    current_image.id,
                    label_id,
                    source_annotation.note or "",
                    source_annotation.annotation_definition,
                )
        except ValueError as error:
            messagebox.showerror("Adnotacje", str(error), parent=self.view)
            return

        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def toggle_annotation_visibility(self, annotation_id: int) -> None:
        if self.current_task_id is None:
            return
        self.service.toggle_annotation_visibility(annotation_id)
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def update_annotation(self, annotation_id: int, annotation_definition: dict[str, object]) -> None:
        try:
            self.service.update_annotation(annotation_id, annotation_definition)
        except ValueError as error:
            messagebox.showerror("Adnotacje", str(error), parent=self.view)
            return
        if self.current_task_id is None:
            return
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def update_annotations(self, updates: list[tuple[int, dict[str, object]]]) -> None:
        if self.current_task_id is None:
            return
        try:
            self.service.update_annotations(updates)
        except ValueError as error:
            messagebox.showerror("Adnotacje", str(error), parent=self.view)
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def delete_annotation(self, annotation_id: int) -> None:
        if self.current_task_id is None:
            return
        self.service.delete_annotation(annotation_id)
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def clear_current_image_annotations(self) -> None:
        if self.current_task_id is None:
            return
        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            return

        image = images[self.current_image_index]
        annotations = workspace["annotations"].get(image.id, [])
        if not annotations:
            return
        if not messagebox.askyesno(
            "Usuwanie etykiet",
            f"Usunac wszystkie etykiety z aktualnego zdjecia ({len(annotations)})?",
            parent=self.view,
        ):
            return

        self.service.delete_image_annotations(image.id)
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def delete_current_image(self) -> None:
        if self.current_task_id is None:
            return

        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            return

        image = images[self.current_image_index]
        annotation_count = len(workspace["annotations"].get(image.id, []))
        if not messagebox.askyesno(
            "Usuwanie zdjęcia",
            f"Usunąć '{Path(image.file_path).name}' z taska"
            + (f" razem z {annotation_count} etykietami" if annotation_count else "")
            + "?\n\nPlik źródłowy pozostanie na dysku.",
            parent=self.view,
        ):
            return
        self.service.delete_image(image.id)
        self.current_image_index = max(0, self.current_image_index - 1)
        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        self.view.refresh_task_page(workspace, self.current_image_index)

    def _get_move_image_target(self, source_project_id: int) -> dict[str, object] | None:
        """Remembered "move image" destination for a source project, or None when unset or no longer valid."""
        stored = (self.session_state.move_image_targets or {}).get(str(source_project_id))
        if not isinstance(stored, dict):
            return None
        try:
            target_project_id = int(stored["project_id"])
        except (KeyError, TypeError, ValueError):
            return None
        source_project = self.repository.get_project(source_project_id)
        target_project = self.repository.get_project(target_project_id)
        if (
            source_project is None
            or target_project is None
            or target_project.id == source_project.id
            or target_project.project_type != source_project.project_type
        ):
            return None

        task_id = stored.get("task_id")
        if task_id is not None:
            task = self.repository.get_task(int(task_id))
            if task is None or task.project_id != target_project.id:
                return None
            task_name = task.name
        else:
            # A new task chosen in the dialog is created on the first move.
            task_name = str(stored.get("task_name") or "").strip()
            if not task_name:
                return None
        return {
            "project_id": target_project.id,
            "project_name": target_project.name,
            "task_id": int(task_id) if task_id is not None else None,
            "task_name": task_name,
        }

    @staticmethod
    def _format_move_image_target(target: dict[str, object] | None) -> str | None:
        if target is None:
            return None
        suffix = " (nowy task)" if target["task_id"] is None else ""
        return f"{target['project_name']} / {target['task_name']}{suffix}"

    def _remember_move_image_target(
        self,
        source_project_id: int,
        target_project_id: int,
        target_task_id: int | None,
        task_name: str,
    ) -> None:
        targets = dict(self.session_state.move_image_targets or {})
        targets[str(source_project_id)] = {
            "project_id": int(target_project_id),
            "task_id": int(target_task_id) if target_task_id is not None else None,
            "task_name": task_name,
        }
        self.session_state.move_image_targets = targets
        try:
            self._save_session_state()
        except Exception:  # noqa: BLE001 - the target stays in memory and is saved again on close
            pass

    def _choose_move_image_target(self, source_project, confirm_text: str) -> dict[str, object] | None:
        targets = self.service.list_move_image_targets(source_project.id)
        if not targets:
            messagebox.showinfo(
                "Przenoszenie zdjęć",
                f"Brak innego projektu typu '{source_project.project_type}', do którego można przenieść zdjęcie.",
                parent=self.view,
            )
            return None
        current = self._get_move_image_target(source_project.id)
        payload = MoveImageTargetDialog(
            self.view,
            source_project.name,
            [
                (project.id, project.name, [(task.id, task.name, task.image_count) for task in tasks])
                for project, tasks in targets
            ],
            current["project_id"] if current else None,
            current["task_id"] if current else None,
            confirm_text=confirm_text,
        ).show()
        if not payload:
            return None

        target_project_id = int(payload["project_id"])
        if payload["task_id"] is None:
            target_task_id = None
            task_name = str(payload["new_task_name"])
        else:
            target_task_id = int(payload["task_id"])
            target_tasks = next(tasks for project, tasks in targets if project.id == target_project_id)
            task_name = next(task.name for task in target_tasks if task.id == target_task_id)
        self._remember_move_image_target(source_project.id, target_project_id, target_task_id, task_name)
        target = self._get_move_image_target(source_project.id)
        self.view.set_move_image_target_text(self._format_move_image_target(target))
        return target

    def change_move_image_target(self) -> None:
        if self.current_project_id is None:
            return
        try:
            source_project = self.service.get_project(self.current_project_id)
        except ValueError as error:
            messagebox.showerror("Przenoszenie zdjęć", str(error), parent=self.view)
            return
        target = self._choose_move_image_target(source_project, confirm_text="Zapisz cel")
        if target is not None:
            self.view.show_toast(f"Zdjęcia będą przenoszone do: {self._format_move_image_target(target)}", kind="info")

    def move_current_image_to_project(self) -> None:
        if self.current_task_id is None:
            return
        workspace = self._get_task_workspace(self.current_task_id)
        images = workspace["images"]
        if not images:
            messagebox.showinfo("Przenoszenie zdjęć", "Ten task nie ma zdjęć.", parent=self.view)
            return

        source_project = workspace["project"]
        target = self._get_move_image_target(source_project.id)
        if target is None:
            target = self._choose_move_image_target(source_project, confirm_text="Przenieś zdjęcie")
            if target is None:
                return

        image = images[max(0, min(self.current_image_index, len(images) - 1))]
        try:
            target_task_id = target["task_id"]
            if target_task_id is None:
                target_task_id = self.service.create_empty_task(int(target["project_id"]), str(target["task_name"]))
                self._remember_move_image_target(
                    source_project.id,
                    int(target["project_id"]),
                    target_task_id,
                    str(target["task_name"]),
                )
            self.service.move_image(image.id, int(target_task_id))
        except Exception as error:  # noqa: BLE001 - report any failure instead of leaving a half-updated page
            messagebox.showerror("Przenoszenie zdjęć", str(error), parent=self.view)
            return

        workspace = self._get_task_workspace(self.current_task_id, force_reload=True)
        images = workspace["images"]
        if images:
            self.current_image_index = max(0, min(self.current_image_index, len(images) - 1))
            self._last_image_id_by_task[self.current_task_id] = images[self.current_image_index].id
        else:
            self.current_image_index = 0
            self._last_image_id_by_task.pop(self.current_task_id, None)
        self.view.set_move_image_target_text(self._format_move_image_target(self._get_move_image_target(source_project.id)))
        self.view.refresh_task_page(workspace, self.current_image_index)
        self.view.show_toast(
            f"Przeniesiono '{Path(image.file_path).name}' do: {target['project_name']} / {target['task_name']}",
            kind="success",
        )

    def auto_label_current_image(self) -> None:
        context = self._get_auto_label_context()
        if context is None:
            return

        workspace, images, available_modes = context

        dialog = ModelInferenceDialog(self.view, available_modes, initial_config=self._get_last_model_config_for_modes(available_modes))
        payload = dialog.show()
        if not payload:
            return
        self._run_auto_label_payload(workspace, images, payload)

    def auto_label_task_images(self) -> None:
        context = self._get_auto_label_context()
        if context is None:
            return

        workspace, images, available_modes = context
        dialog = ModelInferenceDialog(self.view, available_modes, initial_config=self._get_last_model_config_for_modes(available_modes))
        payload = dialog.show()
        if not payload:
            return
        # Images in the order shown in the task view, so "from the current image" means what the user sees.
        annotations_by_image = workspace["annotations"]
        scope = AutoLabelScopeDialog(
            self.view,
            annotated=[bool(annotations_by_image.get(image.id)) for image in images],
            current_index=self.current_image_index,
        ).show()
        if not scope:
            return
        self._run_auto_label_payload(workspace, images, payload, target_image_indexes=list(scope["indexes"]))

    def run_last_model_for_current_image(self) -> None:
        context = self._get_auto_label_context()
        if context is None:
            return

        workspace, images, available_modes = context
        saved_config = self.session_state.last_model_config
        if not isinstance(saved_config, dict):
            messagebox.showinfo(
                "Model",
                "Brak zapisanej konfiguracji ostatniego modelu. Najpierw uruchom autoadnotacje i zatwierdz ustawienia modelu.",
                parent=self.view,
            )
            return

        saved_mode = str(saved_config.get("mode") or "").strip()
        if saved_mode not in available_modes:
            messagebox.showinfo(
                "Model",
                "Ostatnio zapisany model nie pasuje do aktualnego projektu lub etykiet. Otworz zwykle okno autoadnotacji i wybierz konfiguracje ponownie.",
                parent=self.view,
            )
            return

        self._run_auto_label_payload(workspace, images, dict(saved_config), save_as_last_used=False)

    def on_close(self) -> None:
        try:
            self._save_session_state()
        except Exception:  # noqa: BLE001 - never block closing the window (e.g. locked database)
            pass
        finally:
            self.view.destroy()