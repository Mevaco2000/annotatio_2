"""Validation of keypoint (Skeleton) annotations.

Two layers:

1. Structural rules that need no extra packages: wrong keypoint count, invalid or
   out-of-image coordinates, hidden/duplicated/collapsed keypoints, duplicated
   annotations and statistically unusual segment lengths.
2. An unsupervised anomaly ranking from the ``pose_data_validation`` package
   (SKELETON-DATA-VALIDATION-TOOL): inter-keypoint distance regression, LBP texture
   around keypoints within CLIP similarity groups and, optionally, keypoints outside
   a segmentation mask, merged by ``MergedRankingEvaluator``.

The task is exported to a temporary YOLO Pose dataset (hard links to the original
images when possible) so the package works on the same format it was built for.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from database.repositories import AppRepository
from model.entities import AnnotationRecord, ImageRecord, LabelTemplate


class ValidationCancelled(BaseException):
    """Raised from progress hooks when the user cancels.

    Derives from BaseException on purpose: the package wraps per-sample work in
    ``except Exception`` blocks, which would otherwise swallow the cancellation.
    """


_MISSING_MODULE_PACKAGES = {
    "faiss": "faiss-cpu",
    "sklearn": "scikit-learn",
    "open_clip": "open-clip-torch",
    "cv2": "opencv-python",
    "yaml": "PyYAML",
    "torch": "torch",
    "torchvision": "torchvision",
    "ultralytics": "ultralytics",
    "tqdm": "tqdm",
    "PIL": "Pillow",
}


class _ProgressReporter:
    PHASE_LABELS = {
        "rules": "Reguły strukturalne",
        "export": "Eksport zbioru YOLO Pose",
        "load": "Wczytywanie zbioru do walidacji",
        "prepare": "Przygotowanie próbek",
        "distance_train": "Odległości: trening modeli regresji",
        "distance_predict": "Odległości: wykrywanie anomalii",
        "lbp_embeddings": "LBP: embeddingi CLIP",
        "lbp_texture": "LBP: anomalie tekstury wokół keypointów",
        "segmentation": "Segmentacja: maski obiektów",
        "mask_eval": "Segmentacja: keypointy względem masek",
        "mask_models": "Segmentacja: modele odległości od krawędzi",
        "report": "Zapisywanie raportu",
    }

    def __init__(self, callback, cancel_event, sample_total: int) -> None:
        self.callback = callback
        self.cancel_event = cancel_event
        self.sample_total = max(1, int(sample_total))
        self.phase = ""
        self.total = self.sample_total
        self.completed = 0
        self._last_emit = 0.0

    def check_cancel(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise ValidationCancelled()

    def set_phase(self, phase: str, total: int | None = None, text: str = "") -> None:
        self.check_cancel()
        self.phase = phase
        self.total = max(1, int(total if total is not None else self.sample_total))
        self.completed = 0
        self._emit(force=True, text=text)

    def tick(self, amount: int = 1, text: str = "") -> None:
        self.check_cancel()
        self.completed += amount
        self._emit(text=text)

    def _emit(self, force: bool = False, text: str = "") -> None:
        if self.callback is None:
            return
        now = time.monotonic()
        if not force and now - self._last_emit < 0.15 and self.completed < self.total:
            return
        self._last_emit = now
        label = self.PHASE_LABELS.get(self.phase, self.phase)
        completed = min(self.completed, self.total)
        self.callback(label, completed, self.total, text or f"{completed} / {self.total}")


def _to_python(value):
    """Convert numpy scalars/arrays and other values to JSON-friendly Python types."""
    if isinstance(value, dict):
        return {str(key): _to_python(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_python(item) for item in value]
    if hasattr(value, "tolist"):
        return _to_python(value.tolist())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def _finite_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class KeypointValidationService:
    SUPPORTED_LABEL_TYPES = ("Skeleton",)
    DISTANCE_MODEL_OPTIONS = (
        "random_forest",
        "hist_gradient_boosting",
        "gradient_boosting",
        "ridge",
        "bayesian_ridge",
        "huber",
        "knn",
        "linear",
    )
    SEGMENTATION_MODEL_OPTIONS = (
        "yolo26n-seg",
        "yolo26s-seg",
        "yolo26m-seg",
        "yolo26l-seg",
        "yolo26x-seg",
        "maskrcnn_resnet50_fpn",
        "deeplabv3_resnet50",
    )
    PACKAGE_ENV_VAR = "POSE_DATA_VALIDATION_PATH"

    # Rule thresholds, in normalized (0-1) image coordinates.
    BOUNDS_TOLERANCE = 1e-6
    DUPLICATE_POINT_DISTANCE = 0.002
    COLLAPSED_EXTENT = 0.003
    DUPLICATE_ANNOTATION_DISTANCE = 0.002
    # Tuned on a clean 9-keypoint spine dataset: no false alarms at 5 MAD, while a
    # misplaced keypoint typically produces deviations well above 10.
    SEGMENT_OUTLIER_Z = 5.0
    MIN_SAMPLES_FOR_SEGMENT_STATS = 8
    MIN_ANNOTATIONS_FOR_ML = 3

    def __init__(
        self,
        repository: AppRepository,
        runs_root: Path,
        package_search_paths: list[Path] | None = None,
    ) -> None:
        self.repository = repository
        self.runs_root = Path(runs_root)
        self.package_search_paths = [Path(path) for path in (package_search_paths or [])]
        self._package: dict[str, object] | None = None
        self._package_error: str | None = None
        self._package_location: str | None = None

    # ------------------------------------------------------------------ package

    def _candidate_package_paths(self) -> list[Path]:
        paths: list[Path] = []
        for raw_value in os.environ.get(self.PACKAGE_ENV_VAR, "").split(os.pathsep):
            if raw_value.strip():
                paths.append(Path(raw_value.strip()))
        paths.extend(self.package_search_paths)
        return paths

    def _import_package(self) -> dict[str, object]:
        if self._package is not None:
            return self._package
        if self._package_error is not None:
            raise ValueError(self._package_error)

        def import_modules() -> dict[str, object]:
            from pose_data_validation.datasets.yolo_pose_dataset import YOLOPoseDataset
            from pose_data_validation.validation.merged_ranking_evaluator import MergedRankingEvaluator
            from pose_data_validation.validation.set_validation import DEFAULT_REGRESSORS, YPSetValidation

            return {
                "YOLOPoseDataset": YOLOPoseDataset,
                "YPSetValidation": YPSetValidation,
                "MergedRankingEvaluator": MergedRankingEvaluator,
                "DEFAULT_REGRESSORS": DEFAULT_REGRESSORS,
            }

        def describe_missing(error: ModuleNotFoundError) -> str:
            module_name = (error.name or "").split(".")[0]
            package_name = _MISSING_MODULE_PACKAGES.get(module_name, module_name)
            return (
                f"Pakiet pose_data_validation wymaga modułu '{module_name}'. "
                f"Zainstaluj go w środowisku aplikacji: pip install {package_name}"
            )

        try:
            modules = import_modules()
        except ModuleNotFoundError as error:
            if (error.name or "").split(".")[0] != "pose_data_validation":
                self._package_error = describe_missing(error)
                raise ValueError(self._package_error) from error
            modules = None
            for candidate in self._candidate_package_paths():
                if not (candidate / "pose_data_validation" / "__init__.py").is_file():
                    continue
                sys.path.insert(0, str(candidate))
                try:
                    modules = import_modules()
                    break
                except ModuleNotFoundError as nested_error:
                    if (nested_error.name or "").split(".")[0] != "pose_data_validation":
                        self._package_error = describe_missing(nested_error)
                        raise ValueError(self._package_error) from nested_error
                    sys.path.remove(str(candidate))
            if modules is None:
                searched = ", ".join(str(path) for path in self._candidate_package_paths()) or "brak"
                self._package_error = (
                    "Nie znaleziono pakietu pose_data_validation. Zainstaluj go "
                    "(pip install -e <repozytorium SKELETON-DATA-VALIDATION-TOOL>) albo ustaw zmienną "
                    f"środowiskową {self.PACKAGE_ENV_VAR} na folder zawierający katalog pose_data_validation. "
                    f"Sprawdzone ścieżki: {searched}."
                )
                raise ValueError(self._package_error) from error
        except Exception as error:  # noqa: BLE001 - any import failure disables only the ML ranking
            self._package_error = f"Nie udało się zaimportować pakietu pose_data_validation: {error}"
            raise ValueError(self._package_error) from error

        import pose_data_validation

        self._package_location = str(Path(pose_data_validation.__file__).resolve().parent)
        self._package = modules
        return modules

    @property
    def package_status_cached(self) -> bool:
        """True once the (slow, first-time) package import has been attempted."""
        return self._package is not None or self._package_error is not None

    def get_package_status(self) -> dict[str, object]:
        """Return whether the ML ranking can run, with a message for the dialog."""
        try:
            modules = self._import_package()
        except ValueError as error:
            return {"available": False, "message": str(error), "location": None, "distance_models": []}
        available_regressors = set(modules["DEFAULT_REGRESSORS"])
        distance_models = [name for name in self.DISTANCE_MODEL_OPTIONS if name in available_regressors]
        return {
            "available": True,
            "message": f"pose_data_validation: {self._package_location}",
            "location": self._package_location,
            "distance_models": distance_models,
        }

    # ------------------------------------------------------------------- public

    def list_supported_labels(self, project_id: int) -> list[LabelTemplate]:
        return [
            label
            for label in self.repository.list_label_templates(project_id)
            if label.label_type in self.SUPPORTED_LABEL_TYPES and label.id is not None
        ]

    def validate_task(
        self,
        task_id: int,
        options: dict[str, object],
        progress_callback=None,
        cancel_event=None,
    ) -> dict[str, object]:
        """Validate Skeleton annotations of one label in a task.

        ``options``: label_id, run_ml, distance_weight, lbp_weight, segmentation_weight,
        distance_model, segmentation_model (None = off), segmentation_class, device
        (auto/cpu/cuda). Raises ``ValidationCancelled`` when cancelled.
        """
        task = self.repository.get_task(task_id)
        if task is None:
            raise ValueError("Nie znaleziono taska.")
        label_id = int(options.get("label_id") or 0)
        label = self.repository.get_label_template(label_id)
        project_label_ids = {item.id for item in self.repository.list_label_templates(task.project_id)}
        if label is None or label.id not in project_label_ids:
            raise ValueError("Wybrana etykieta nie należy do projektu tego taska.")
        if label.label_type not in self.SUPPORTED_LABEL_TYPES:
            raise ValueError("Walidacja keypointów obsługuje etykiety typu Skeleton.")

        images = self.repository.list_images(task_id)
        annotations_by_image = self.repository.list_annotations_for_task(task_id)
        reporter = _ProgressReporter(progress_callback, cancel_event, max(1, len(images)))

        run_root = self._create_run_root(task.name)
        log_buffer = io.StringIO()
        log_buffer.write(f"Walidacja keypointów | task={task.name} (id={task.id}) | etykieta={label.name}\n")
        log_buffer.write(f"Opcje: {json.dumps(_to_python(options), ensure_ascii=False)}\n")

        reporter.set_phase("rules", total=max(1, len(images)))
        entries, expected_count, images_without_label = self._collect_entries(
            images, annotations_by_image, label, reporter
        )
        self._apply_rule_checks(entries, expected_count)

        ml_result: dict[str, object] = {"status": "skipped", "message": "Ranking ML wyłączony w opcjach.", "by_annotation": {}}
        if bool(options.get("run_ml", True)):
            ml_entries = [entry for entry in entries if entry["ml_eligible"]]
            if len(ml_entries) < self.MIN_ANNOTATIONS_FOR_ML:
                ml_result = {
                    "status": "skipped",
                    "message": (
                        f"Za mało poprawnych adnotacji do rankingu ML ({len(ml_entries)}; "
                        f"potrzeba co najmniej {self.MIN_ANNOTATIONS_FOR_ML})."
                    ),
                    "by_annotation": {},
                }
            else:
                try:
                    ml_result = self._run_ml_ranking(run_root, ml_entries, options, reporter, log_buffer)
                except ValidationCancelled:
                    shutil.rmtree(run_root, ignore_errors=True)
                    raise
                except Exception as error:  # noqa: BLE001 - structural results are still useful
                    log_buffer.write(f"Ranking ML przerwany: {type(error).__name__}: {error}\n")
                    ml_result = {
                        "status": "failed",
                        "message": f"Ranking ML nie powiódł się: {error}",
                        "by_annotation": {},
                    }

        reporter.set_phase("report", total=1)
        items = self._build_items(
            entries,
            ml_result.get("by_annotation", {}),
            flag_top_percent=float(options.get("flag_top_percent", 5.0) or 0.0),
        )
        summary = self._build_summary(images, entries, items, images_without_label, expected_count, ml_result)
        result = {
            "task_id": task.id,
            "task_name": task.name,
            "label_id": label.id,
            "label_name": label.name,
            "expected_keypoints": expected_count,
            "options": _to_python(options),
            "run_path": str(run_root),
            "summary": summary,
            "items": items,
        }
        result["report_path"] = self._write_reports(run_root, result)
        self._write_log(run_root, log_buffer)
        reporter.tick()
        return result

    # ----------------------------------------------------------- data + rules

    def _create_run_root(self, task_name: str) -> Path:
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(task_name)).strip(" ._")[:60] or "task"
        base = self.runs_root / f"keypoints_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_root = base
        suffix = 2
        while run_root.exists():
            run_root = base.with_name(f"{base.name}_{suffix}")
            suffix += 1
        run_root.mkdir(parents=True, exist_ok=False)
        return run_root

    @staticmethod
    def _parse_points(definition) -> tuple[list[tuple[float, float, int]] | None, list[int]]:
        """Return ``[(x, y, visibility)]`` (visibility 0 or 2) and indices with invalid coordinates."""
        if not isinstance(definition, dict) or not isinstance(definition.get("points"), list):
            return None, []
        points: list[tuple[float, float, int]] = []
        invalid: list[int] = []
        for index, raw_point in enumerate(definition["points"]):
            if not isinstance(raw_point, dict):
                invalid.append(index)
                points.append((math.nan, math.nan, 0))
                continue
            x_value = _finite_float(raw_point.get("x"))
            y_value = _finite_float(raw_point.get("y"))
            try:
                visibility = 0 if int(raw_point.get("visibility", 2)) <= 0 else 2
            except (TypeError, ValueError):
                visibility = 2
            if x_value is None or y_value is None:
                invalid.append(index)
                points.append((math.nan, math.nan, visibility))
                continue
            points.append((x_value, y_value, visibility))
        return points, invalid

    @staticmethod
    def _declared_point_count(label: LabelTemplate) -> int | None:
        definition = label.preview_definition if isinstance(label.preview_definition, dict) else None
        if definition is None:
            return None
        points = definition.get("points")
        if isinstance(points, list) and points:
            return len(points)
        raw_count = definition.get("point_count")
        return raw_count if isinstance(raw_count, int) and raw_count > 0 else None

    def _collect_entries(
        self,
        images: list[ImageRecord],
        annotations_by_image: dict[int, list[AnnotationRecord]],
        label: LabelTemplate,
        reporter: _ProgressReporter,
    ) -> tuple[list[dict[str, object]], int, int]:
        entries: list[dict[str, object]] = []
        images_without_label = 0
        for image_order, image in enumerate(images):
            annotations = sorted(
                (item for item in annotations_by_image.get(image.id, []) if item.label_template_id == label.id),
                key=lambda item: item.id,
            )
            if not annotations:
                images_without_label += 1
            image_exists = Path(image.file_path).is_file()
            for annotation in annotations:
                points, invalid = self._parse_points(annotation.annotation_definition)
                entries.append(
                    {
                        "image_id": image.id,
                        "image_order": image_order,
                        "path": image.file_path,
                        "image_exists": image_exists,
                        "annotation_id": annotation.id,
                        "points": points,
                        "invalid_indices": invalid,
                        "issues": [],
                        "ml_eligible": False,
                    }
                )
            reporter.tick()

        expected_count = self._declared_point_count(label)
        if expected_count is None:
            counts = Counter(len(entry["points"]) for entry in entries if entry["points"])
            expected_count = counts.most_common(1)[0][0] if counts else 0
        return entries, int(expected_count), images_without_label

    @staticmethod
    def _issue(severity: str, code: str, message: str, keypoints: list[int] | None = None) -> dict[str, object]:
        return {"severity": severity, "code": code, "message": message, "keypoints": sorted(set(keypoints or []))}

    def _apply_rule_checks(self, entries: list[dict[str, object]], expected_count: int) -> None:
        for entry in entries:
            issues: list[dict[str, object]] = entry["issues"]
            points = entry["points"]
            if not entry["image_exists"]:
                issues.append(self._issue("error", "missing_image", "Brak pliku obrazu na dysku."))
            if points is None:
                issues.append(self._issue("error", "invalid_definition", "Adnotacja nie zawiera listy punktów."))
                continue
            if expected_count and len(points) != expected_count:
                issues.append(
                    self._issue(
                        "error",
                        "keypoint_count",
                        f"Liczba keypointów: {len(points)}, oczekiwano {expected_count}.",
                    )
                )
            if entry["invalid_indices"]:
                issues.append(
                    self._issue(
                        "error",
                        "invalid_coordinates",
                        "Nieprawidłowe współrzędne (brak / NaN) keypointów: "
                        + ", ".join(str(index + 1) for index in entry["invalid_indices"]),
                        entry["invalid_indices"],
                    )
                )

            visible = [
                (index, x_pos, y_pos)
                for index, (x_pos, y_pos, visibility) in enumerate(points)
                if visibility > 0 and index not in entry["invalid_indices"]
            ]
            outside = [
                index
                for index, x_pos, y_pos in visible
                if not (-self.BOUNDS_TOLERANCE <= x_pos <= 1 + self.BOUNDS_TOLERANCE)
                or not (-self.BOUNDS_TOLERANCE <= y_pos <= 1 + self.BOUNDS_TOLERANCE)
            ]
            if outside:
                issues.append(
                    self._issue(
                        "error",
                        "out_of_bounds",
                        "Keypointy poza obrazem: " + ", ".join(str(index + 1) for index in outside),
                        outside,
                    )
                )

            if points and not visible:
                issues.append(self._issue("warning", "no_visible", "Wszystkie keypointy są oznaczone jako ukryte."))
            elif len(visible) == 1:
                issues.append(
                    self._issue(
                        "warning",
                        "few_visible",
                        "Tylko jeden widoczny keypoint - za mało do analizy odległości.",
                        [visible[0][0]],
                    )
                )

            duplicates: list[tuple[int, int]] = []
            for position, (first_index, first_x, first_y) in enumerate(visible):
                for second_index, second_x, second_y in visible[position + 1 :]:
                    if math.hypot(first_x - second_x, first_y - second_y) < self.DUPLICATE_POINT_DISTANCE:
                        duplicates.append((first_index, second_index))
            if duplicates:
                issues.append(
                    self._issue(
                        "warning",
                        "duplicate_points",
                        "Keypointy w tym samym miejscu: "
                        + ", ".join(f"{first + 1}={second + 1}" for first, second in duplicates[:6]),
                        [index for pair in duplicates for index in pair],
                    )
                )

            if len(visible) >= 3:
                x_values = [x_pos for _index, x_pos, _y_pos in visible]
                y_values = [y_pos for _index, _x_pos, y_pos in visible]
                if max(x_values) - min(x_values) < self.COLLAPSED_EXTENT and max(y_values) - min(y_values) < self.COLLAPSED_EXTENT:
                    issues.append(
                        self._issue(
                            "warning",
                            "collapsed",
                            "Wszystkie widoczne keypointy są skupione w jednym miejscu.",
                            [index for index, _x_pos, _y_pos in visible],
                        )
                    )

            has_blocking_error = any(
                issue["code"] in {"missing_image", "invalid_definition", "keypoint_count", "invalid_coordinates"}
                for issue in issues
            )
            entry["ml_eligible"] = not has_blocking_error and len(visible) >= 2

        self._check_duplicate_annotations(entries)
        self._check_segment_outliers(entries, expected_count)

    def _check_duplicate_annotations(self, entries: list[dict[str, object]]) -> None:
        by_image: dict[int, list[dict[str, object]]] = {}
        for entry in entries:
            if entry["points"]:
                by_image.setdefault(int(entry["image_id"]), []).append(entry)
        for image_entries in by_image.values():
            for position, first in enumerate(image_entries):
                for second in image_entries[position + 1 :]:
                    if len(first["points"]) != len(second["points"]):
                        continue
                    distances = [
                        math.hypot(first_point[0] - second_point[0], first_point[1] - second_point[1])
                        for first_point, second_point in zip(first["points"], second["points"])
                        if first_point[2] > 0 and second_point[2] > 0
                    ]
                    distances = [value for value in distances if math.isfinite(value)]
                    if distances and max(distances) < self.DUPLICATE_ANNOTATION_DISTANCE:
                        second["issues"].append(
                            self._issue(
                                "warning",
                                "duplicate_annotation",
                                f"Zdublowana adnotacja - pokrywa się z adnotacją #{first['annotation_id']} na tym obrazie.",
                            )
                        )

    def _check_segment_outliers(self, entries: list[dict[str, object]], expected_count: int) -> None:
        """Flag consecutive segments whose relative length is far from the dataset median.

        Each segment length is divided by the median visible segment length of the
        same skeleton (scale invariance) and compared on a log scale with a robust
        z-score (median / MAD) per segment index.
        """
        if expected_count < 3:
            return
        # With few visible segments the per-skeleton median scale is unstable
        # (e.g. close-ups where half of the keypoints are hidden).
        min_segments = max(3, (expected_count - 1) // 2)
        ratios_by_entry: dict[int, dict[int, float]] = {}
        for entry_index, entry in enumerate(entries):
            points = entry["points"]
            if not entry["ml_eligible"] or not points or len(points) != expected_count:
                continue
            lengths: dict[int, float] = {}
            for segment_index in range(expected_count - 1):
                first, second = points[segment_index], points[segment_index + 1]
                if first[2] > 0 and second[2] > 0:
                    lengths[segment_index] = math.hypot(first[0] - second[0], first[1] - second[1])
            if len(lengths) < min_segments:
                continue
            scale = median(lengths.values())
            if scale <= 1e-9:
                continue
            ratios_by_entry[entry_index] = {
                segment_index: math.log(max(length, 1e-9) / scale) for segment_index, length in lengths.items()
            }

        for segment_index in range(expected_count - 1):
            values = [ratios[segment_index] for ratios in ratios_by_entry.values() if segment_index in ratios]
            if len(values) < self.MIN_SAMPLES_FOR_SEGMENT_STATS:
                continue
            center = median(values)
            mad = median(abs(value - center) for value in values)
            if mad <= 1e-9:
                continue
            for entry_index, ratios in ratios_by_entry.items():
                if segment_index not in ratios:
                    continue
                z_score = 0.6745 * (ratios[segment_index] - center) / mad
                if abs(z_score) <= self.SEGMENT_OUTLIER_Z:
                    continue
                direction = "długi" if z_score > 0 else "krótki"
                entries[entry_index]["issues"].append(
                    self._issue(
                        "warning",
                        "segment_outlier",
                        f"Nietypowo {direction} odcinek {segment_index + 1}-{segment_index + 2} "
                        f"(odchylenie {abs(z_score):.1f} MAD).",
                        [segment_index, segment_index + 1],
                    )
                )

    # -------------------------------------------------------------- ML ranking

    @staticmethod
    def _link_or_copy(source: Path, target: Path) -> None:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)

    def _export_yolo_pose_dataset(
        self,
        dataset_root: Path,
        entries: list[dict[str, object]],
        reporter: _ProgressReporter,
    ) -> tuple[Path, dict[tuple[int, int], int], dict[int, int]]:
        """Write images (hard links) + YOLO Pose labels; return train.txt and person/annotation maps."""
        images_dir = dataset_root / "images"
        labels_dir = dataset_root / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        by_image: dict[int, list[dict[str, object]]] = {}
        for entry in entries:
            by_image.setdefault(int(entry["image_id"]), []).append(entry)

        reporter.set_phase("export", total=max(1, len(by_image)))
        person_to_annotation: dict[tuple[int, int], int] = {}
        persons_per_image: dict[int, int] = {}
        split_lines: list[str] = []
        for image_id, image_entries in by_image.items():
            source = Path(str(image_entries[0]["path"]))
            image_name = f"{image_id}{source.suffix.lower() or '.png'}"
            self._link_or_copy(source, images_dir / image_name)
            lines: list[str] = []
            for person_index, entry in enumerate(image_entries):
                points = entry["points"]
                visible = [(x_pos, y_pos) for x_pos, y_pos, visibility in points if visibility > 0]
                left = max(0.0, min(x_pos for x_pos, _y in visible))
                right = min(1.0, max(x_pos for x_pos, _y in visible))
                top = max(0.0, min(y_pos for _x, y_pos in visible))
                bottom = min(1.0, max(y_pos for _x, y_pos in visible))
                values = [
                    "0",
                    f"{(left + right) / 2:.6f}",
                    f"{(top + bottom) / 2:.6f}",
                    f"{max(right - left, 1e-6):.6f}",
                    f"{max(bottom - top, 1e-6):.6f}",
                ]
                for x_pos, y_pos, visibility in points:
                    if visibility > 0:
                        values.extend([f"{x_pos:.6f}", f"{y_pos:.6f}", "2"])
                    else:
                        # Unlabelled/hidden keypoints follow the YOLO convention 0 0 0.
                        values.extend(["0.000000", "0.000000", "0"])
                lines.append(" ".join(values))
                person_to_annotation[(image_id, person_index)] = int(entry["annotation_id"])
            persons_per_image[image_id] = len(image_entries)
            (labels_dir / f"{image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            split_lines.append(f"images/{image_name}")
            reporter.tick()

        train_txt = dataset_root / "train.txt"
        train_txt.write_text("\n".join(split_lines) + "\n", encoding="utf-8")
        (dataset_root / "data.yaml").write_text(
            "path: .\ntrain: train.txt\nval: train.txt\nnc: 1\nnames:\n  0: keypoints\n"
            f"kpt_shape: [{len(entries[0]['points'])}, 3]\n",
            encoding="utf-8",
        )
        return train_txt, person_to_annotation, persons_per_image

    @staticmethod
    def _build_runtime_classes(modules: dict[str, object], reporter: _ProgressReporter, device: str | None):
        dataset_base = modules["YOLOPoseDataset"]
        validator_base = modules["YPSetValidation"]

        class ProgressYOLOPoseDataset(dataset_base):  # type: ignore[misc, valid-type]
            def __iter__(self):
                for sample in super().__iter__():
                    reporter.tick()
                    yield sample

            def __getitem__(self, idx):
                sample = super().__getitem__(idx)
                reporter.tick()
                return sample

        class AppSetValidation(validator_base):  # type: ignore[misc, valid-type]
            """Adds phase reporting and turns off tqdm/print output of the package."""

            def train_distance_models(self, *args, **kwargs):
                reporter.set_phase("distance_train", total=len(self.dataset))
                kwargs["verbose"] = False
                return super().train_distance_models(*args, **kwargs)

            def predict_distance_anomalies(self, *args, **kwargs):
                reporter.set_phase("distance_predict", total=len(self.dataset))
                kwargs["verbose"] = False
                return super().predict_distance_anomalies(*args, **kwargs)

            def predict_lbp_anomalies_by_embedding_groups(self, *args, **kwargs):
                kwargs["verbose"] = False
                if device is not None:
                    kwargs.setdefault("device", device)
                return super().predict_lbp_anomalies_by_embedding_groups(*args, **kwargs)

            def _get_embeddings_with_image_paths(self, device=None, image_folder=None, verbose=True):
                reporter.set_phase("lbp_embeddings", total=len(self.dataset))
                result = super()._get_embeddings_with_image_paths(
                    device=device,
                    image_folder=image_folder,
                    verbose=False,
                )
                reporter.set_phase("lbp_texture", total=len(self.dataset))
                return result

            def segment_dataset_with_model(self, *args, **kwargs):
                reporter.set_phase("segmentation", total=len(self.dataset))
                kwargs["verbose"] = False
                if device is not None:
                    kwargs.setdefault("device", device)
                return super().segment_dataset_with_model(*args, **kwargs)

            def evaluate_dataset_keypoints_against_masks(self, *args, **kwargs):
                reporter.set_phase("mask_eval", total=len(self.dataset))
                kwargs["verbose"] = False
                return super().evaluate_dataset_keypoints_against_masks(*args, **kwargs)

            def build_keypoint_mask_distance_datasets(self, *args, **kwargs):
                reporter.set_phase("mask_models", total=1)
                return super().build_keypoint_mask_distance_datasets(*args, **kwargs)

        return ProgressYOLOPoseDataset, AppSetValidation

    def _run_ml_ranking(
        self,
        run_root: Path,
        entries: list[dict[str, object]],
        options: dict[str, object],
        reporter: _ProgressReporter,
        log_buffer: io.StringIO,
    ) -> dict[str, object]:
        modules = self._import_package()
        distance_weight = max(0.0, float(options.get("distance_weight", 1.0)))
        lbp_weight = max(0.0, float(options.get("lbp_weight", 1.0)))
        segmentation_weight = max(0.0, float(options.get("segmentation_weight", 0.0)))
        segmentation_model = options.get("segmentation_model") or None
        if segmentation_model is None:
            segmentation_weight = 0.0
        if distance_weight + lbp_weight + segmentation_weight <= 0:
            raise ValueError("Suma wag rankingu musi być dodatnia.")
        raw_device = str(options.get("device") or "auto").casefold()
        device = None if raw_device == "auto" else ("cuda" if raw_device.startswith("cuda") or raw_device == "0" else "cpu")

        dataset_root = run_root / "dataset"
        dataset_class, validator_class = self._build_runtime_classes(modules, reporter, device)
        evaluator_class = modules["MergedRankingEvaluator"]
        try:
            train_txt, person_to_annotation, persons_per_image = self._export_yolo_pose_dataset(
                dataset_root, entries, reporter
            )
            reporter.set_phase("load", total=1, text="Odczyt obrazów i etykiet...")
            # The package reports through print()/tqdm; keep that output in the run log
            # (it would also fail when the app runs without a console, e.g. pythonw).
            with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(log_buffer):
                dataset = dataset_class(str(train_txt), keypoint_format="xyv")
                validator = validator_class(dataset)
                evaluator = evaluator_class(
                    validator=validator,
                    report_paths={},
                    top_k=max(1, len(entries)),
                    output_path=str(run_root / "merged_ranking.txt"),
                    distance_model_name=str(options.get("distance_model") or "random_forest"),
                    segmentation_model_name=segmentation_model,
                    segmentation_target_class=str(options.get("segmentation_class") or "person"),
                )
                reporter.set_phase("prepare", total=len(dataset))
                # Some package regressors (e.g. RandomForestRegressor) have no random_state
                # and draw from the global NumPy generator; seed it so repeated runs agree.
                import numpy as np

                np.random.seed(42)
                results = evaluator.run(distance_weight, lbp_weight, segmentation_weight)
        finally:
            # Only labels and train.txt are kept; images are hard links or copies of the originals.
            shutil.rmtree(dataset_root / "images", ignore_errors=True)

        if not results or not results.get("combined_ranking"):
            return {"status": "failed", "message": "Pakiet nie zwrócił rankingu dla tego zbioru.", "by_annotation": {}}

        def annotation_for(image_path, person_index) -> int | None:
            try:
                image_id = int(Path(str(image_path)).stem)
            except ValueError:
                return None
            if person_index is None:
                # Distance records carry no person index; like the package, map them
                # only when the image has exactly one person.
                if persons_per_image.get(image_id) != 1:
                    return None
                person_index = 0
            return person_to_annotation.get((image_id, int(person_index)))

        by_annotation: dict[int, dict[str, object]] = {}
        combined = results["combined_ranking"]
        max_score = max((float(record.get("weighted_score", 0.0)) for record in combined), default=0.0)
        for record in combined:
            annotation_id = annotation_for(record.get("image_path"), record.get("person_id"))
            if annotation_id is None:
                continue
            weighted = float(record.get("weighted_score", 0.0))
            by_annotation[annotation_id] = {
                "rank": int(record.get("rank", 0)),
                "weighted_score": weighted,
                "normalized_score": weighted / max_score if max_score > 0 else 0.0,
                "outside_mask": bool(record.get("outside_mask_detected", False)),
                "outside_keypoint_count": int(record.get("outside_keypoint_count", 0)),
                "outside_keypoints": [],
                "distance_rank": None,
                "distance_error": None,
                "distance_anomaly": False,
                "distance_segment": None,
                "lbp_rank": None,
                "lbp_score": None,
                "lbp_anomaly": False,
                "lbp_keypoint": None,
            }

        distance_anomalies = 0
        distance_results = getattr(evaluator, "results_distance", None)
        distance_records = distance_results.get("images", []) if isinstance(distance_results, dict) else []
        connections = distance_results.get("distance_connections") if isinstance(distance_results, dict) else None
        for record in distance_records:
            info = by_annotation.get(annotation_for(record.get("image_path"), record.get("person_id")) or -1)
            if info is None:
                continue
            info["distance_rank"] = int(record.get("rank", 0))
            info["distance_error"] = _finite_float(record.get("sort_score", record.get("mean_error")))
            info["distance_anomaly"] = bool(record.get("is_anomaly", False))
            distance_anomalies += int(info["distance_anomaly"])
            errors = [_finite_float(value) for value in list(record.get("per_distance_errors", []))]
            indices = list(record.get("distance_indices", []))
            finite_errors = [(value, position) for position, value in enumerate(errors) if value is not None]
            if finite_errors and indices:
                _worst_error, worst_position = max(finite_errors)
                distance_index = int(indices[worst_position])
                if connections:
                    first, second = connections[distance_index]
                else:
                    first, second = distance_index, distance_index + 1
                info["distance_segment"] = [int(first), int(second)]

        lbp_anomalies = 0
        lbp_results = getattr(evaluator, "results_lbp", None)
        lbp_records = lbp_results.get("records", []) if isinstance(lbp_results, dict) else []
        for record in lbp_records:
            info = by_annotation.get(annotation_for(record.get("image_path"), record.get("person_index")) or -1)
            if info is None:
                continue
            info["lbp_rank"] = int(record.get("rank", 0))
            info["lbp_score"] = _finite_float(record.get("max_anomaly_score"))
            info["lbp_anomaly"] = bool(record.get("is_anomaly", False))
            lbp_anomalies += int(info["lbp_anomaly"])
            scores = [_finite_float(value) for value in list(record.get("keypoint_anomaly_scores", []))]
            finite_scores = [(value, position) for position, value in enumerate(scores) if value is not None]
            if finite_scores:
                info["lbp_keypoint"] = int(max(finite_scores)[1])

        outside_results = getattr(evaluator, "outside_keypoints", None)
        outside_records = outside_results.get("outside_masks", []) if isinstance(outside_results, dict) else []
        for record in outside_records:
            info = by_annotation.get(annotation_for(record.get("image_path"), record.get("person_index")) or -1)
            if info is not None and record.get("keypoint_index") is not None:
                info["outside_keypoints"].append(int(record["keypoint_index"]))

        meta = _to_python(results.get("ranking_meta", {}))
        lbp_message = ""
        if lbp_weight > 0 and not lbp_records:
            lbp_message = (
                " LBP: brak grup podobnych obrazów większych niż 10 (CLIP, próg 0.95) - "
                "ten sygnał nie wpłynął na ranking."
            )
        return {
            "status": "ok",
            "message": (
                f"Ranking ML: {len(by_annotation)} adnotacji | anomalie odległości (>95. percentyl): {distance_anomalies} | "
                f"poza maską: {sum(1 for info in by_annotation.values() if info['outside_mask'])}."
                + lbp_message
            ),
            "by_annotation": by_annotation,
            "distance_anomalies": distance_anomalies,
            "lbp_anomalies": lbp_anomalies,
            "lbp_records": len(lbp_records),
            "ranking_meta": meta,
            "weights": [distance_weight, lbp_weight, segmentation_weight],
        }

    # ------------------------------------------------------------- reporting

    @staticmethod
    def _build_items(
        entries: list[dict[str, object]],
        ml_by_annotation: dict[int, dict[str, object]],
        flag_top_percent: float = 5.0,
    ) -> list[dict[str, object]]:
        """Merge rule issues with the ML ranking into one list of result rows.

        The package marks a person as an LBP anomaly when *any* keypoint is an
        Isolation Forest outlier (contamination 0.1 per keypoint), which flags most
        people of a 9-keypoint skeleton. So a row is flagged only for rule issues,
        a distance anomaly (95th percentile), keypoints outside the mask, or a place
        in the top ``flag_top_percent`` % of the merged (or LBP) ranking.
        """

        def top_limit(total: int) -> int:
            if total <= 0 or flag_top_percent <= 0:
                return 0
            return max(1, math.ceil(total * float(flag_top_percent) / 100.0))

        merged_top = top_limit(len(ml_by_annotation))
        lbp_top = top_limit(sum(1 for info in ml_by_annotation.values() if info.get("lbp_rank")))
        items: list[dict[str, object]] = []
        for entry in entries:
            ml = ml_by_annotation.get(int(entry["annotation_id"]))
            issues = list(entry["issues"])
            highlight: set[int] = set()
            for issue in issues:
                highlight.update(int(index) for index in issue.get("keypoints", []))
            ml_flags: list[str] = []
            if ml is not None:
                in_top = bool(merged_top) and int(ml.get("rank") or 0) <= merged_top
                lbp_in_top = bool(lbp_top) and ml.get("lbp_rank") is not None and int(ml["lbp_rank"]) <= lbp_top
                ml["in_top"] = in_top
                ml["lbp_in_top"] = lbp_in_top
                if ml.get("outside_mask"):
                    highlight.update(ml.get("outside_keypoints", []))
                    ml_flags.append("keypointy poza maską")
                if ml.get("distance_anomaly"):
                    if ml.get("distance_segment"):
                        highlight.update(ml["distance_segment"])
                    ml_flags.append("anomalia odległości")
                if lbp_in_top:
                    if ml.get("lbp_keypoint") is not None:
                        highlight.add(int(ml["lbp_keypoint"]))
                    ml_flags.append("tekstura LBP")
                if in_top:
                    ml_flags.append(f"top {float(flag_top_percent):g}% rankingu")
                    if not highlight and ml.get("distance_segment"):
                        highlight.update(ml["distance_segment"])
            severity = (
                "error"
                if any(issue["severity"] == "error" for issue in issues)
                else ("warning" if issues or ml_flags else "ok")
            )
            items.append(
                {
                    "image_id": int(entry["image_id"]),
                    "annotation_id": int(entry["annotation_id"]),
                    "path": str(entry["path"]),
                    "image_order": int(entry["image_order"]),
                    "severity": severity,
                    "issues": issues,
                    "ml": ml,
                    "ml_flags": ml_flags,
                    "highlight_keypoints": sorted(highlight),
                    "is_flagged": severity != "ok",
                }
            )

        # Structural errors first (definite problems), then the package ranking
        # (which already promotes keypoints outside the segmentation mask).
        items.sort(
            key=lambda item: (
                0 if item["severity"] == "error" else 1,
                item["ml"]["rank"] if item["ml"] is not None else math.inf,
                0 if item["is_flagged"] else 1,
                item["image_order"],
                item["annotation_id"],
            )
        )
        for position, item in enumerate(items, start=1):
            item["position"] = position
        return items

    @staticmethod
    def _build_summary(
        images: list[ImageRecord],
        entries: list[dict[str, object]],
        items: list[dict[str, object]],
        images_without_label: int,
        expected_count: int,
        ml_result: dict[str, object],
    ) -> dict[str, object]:
        issue_counts = Counter(issue["code"] for entry in entries for issue in entry["issues"])
        return {
            "images_total": len(images),
            "images_without_label": images_without_label,
            "annotations_total": len(entries),
            "expected_keypoints": expected_count,
            "error_annotations": sum(1 for item in items if item["severity"] == "error"),
            "warning_annotations": sum(1 for item in items if item["severity"] == "warning"),
            "flagged_annotations": sum(1 for item in items if item["is_flagged"]),
            "issue_counts": dict(issue_counts),
            "ml_status": ml_result.get("status"),
            "ml_message": ml_result.get("message"),
            "ml_ranked": len(ml_result.get("by_annotation", {}) or {}),
            "ml_weights": ml_result.get("weights"),
        }

    def _write_reports(self, run_root: Path, result: dict[str, object]) -> str:
        report_path = run_root / "keypoint_validation_report.csv"
        with report_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(
                [
                    "pozycja",
                    "poziom",
                    "image_id",
                    "annotation_id",
                    "obraz",
                    "ranking_ml",
                    "wynik_ml",
                    "odleglosci_rank",
                    "odleglosci_blad",
                    "odleglosci_anomalia",
                    "lbp_rank",
                    "lbp_wynik",
                    "lbp_anomalia_pakiet",
                    "poza_maska_keypointy",
                    "flagi",
                    "podejrzane_keypointy",
                    "problemy",
                ]
            )
            for item in result["items"]:
                ml = item["ml"] or {}
                writer.writerow(
                    [
                        item["position"],
                        item["severity"],
                        item["image_id"],
                        item["annotation_id"],
                        item["path"],
                        ml.get("rank", ""),
                        f"{ml['normalized_score']:.4f}" if ml.get("normalized_score") is not None else "",
                        ml.get("distance_rank") or "",
                        f"{ml['distance_error']:.6f}" if ml.get("distance_error") is not None else "",
                        "tak" if ml.get("distance_anomaly") else "",
                        ml.get("lbp_rank") or "",
                        f"{ml['lbp_score']:.4f}" if ml.get("lbp_score") is not None else "",
                        "tak" if ml.get("lbp_anomaly") else "",
                        " ".join(str(index + 1) for index in ml.get("outside_keypoints", [])),
                        ", ".join(item["ml_flags"]),
                        " ".join(str(index + 1) for index in item["highlight_keypoints"]),
                        " | ".join(issue["message"] for issue in item["issues"]),
                    ]
                )
        summary_payload = {key: value for key, value in result.items() if key != "items"}
        (run_root / "summary.json").write_text(
            json.dumps(_to_python(summary_payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return str(report_path)

    @staticmethod
    def _write_log(run_root: Path, log_buffer: io.StringIO) -> None:
        try:
            (run_root / "validation_log.txt").write_text(log_buffer.getvalue(), encoding="utf-8")
        except OSError:
            pass
