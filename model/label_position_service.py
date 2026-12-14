"""Analysis of where labels lie in the images of a task.

For every label class (label template) of a task the service collects the geometry of its
annotations (bounding box of the visible points, area, proportions) and reports:

- errors: annotations reaching outside the image, degenerate annotations (almost no width
  or height), annotations without any valid point;
- warnings: duplicated annotations of the same class on one image (IoU >= 0.9) and
  statistical outliers within the class - unusual position, size or proportions measured
  with a robust z-score (median / MAD), so a few bad labels do not shift the reference;
- per class and for all classes together: number of annotations, typical region (median and
  inter-quartile range of the centres), median size, a density map of the centres (Gaussian
  kernel density estimate), a coverage map of the image area and the label points the map
  draws (with their annotation and image ids, so a point can be opened in the editor).

Coordinates in annotation definitions are normalised to 0-1. Image sizes (read from the file
headers) turn them into pixels, so proportions and minimal sizes are measured correctly for
non-square images.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
from statistics import median

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is a hard requirement of the app
    Image = None


class PositionAnalysisCancelled(Exception):
    pass


GEOMETRY_TYPES = {"Bounding box", "Segmentacja (maska)", "Skeleton", "Polygon", "Point", "Polyline"}
AREA_TYPES = {"Bounding box", "Segmentacja (maska)", "Polygon"}
POINT_TYPES = {"Point"}


class LabelPositionService:
    ROBUST_Z_THRESHOLD = 3.5
    POSITION_Z_THRESHOLD = 4.0
    MIN_CLASS_SAMPLES = 8
    MIN_SIZE_PX = 2.0
    OUTSIDE_TOLERANCE = 0.002
    DUPLICATE_IOU = 0.9
    DUPLICATE_POINT_DISTANCE = 0.004
    EDGE_MARGIN = 0.005
    HEATMAP_SIZE = 32
    DENSITY_SIZE = 64
    # Bandwidth of the density estimate (fraction of the image side): Scott's rule within these
    # bounds, so a handful of labels does not turn into needles and a large class into one blob.
    MIN_DENSITY_BANDWIDTH = 0.012
    MAX_DENSITY_BANDWIDTH = 0.1
    # Points drawn on the map per class; larger classes are thinned evenly (the density map
    # still uses all of them).
    MAP_POINTS_LIMIT = 6000
    DEFAULT_IMAGE_ASPECT = 4 / 3
    # Lower bounds of the MAD: without them a class whose objects almost always sit in the same
    # place (fixed camera) would flag every pixel of jitter.
    MIN_POSITION_MAD = 0.02
    MIN_LOG_MAD = 0.1
    SIZE_READ_WORKERS = 8
    SIZE_READ_CHUNK = 128
    PROGRESS_EVERY_SAMPLES = 500

    def __init__(self, repository) -> None:
        self.repository = repository
        # file path -> (modification time, size); repeated analyses do not touch unchanged files.
        self._size_cache: dict[str, tuple[float, tuple[int, int] | None]] = {}

    # ------------------------------------------------------------------ public API

    def analyze_task(self, task_id: int, progress_callback=None, cancel_event=None) -> dict[str, object]:
        def check_cancel() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise PositionAnalysisCancelled()

        images = self.repository.list_images(task_id)
        annotations_by_image = self.repository.list_annotations_for_task(task_id)
        images_by_id = {image.id: image for image in images}
        annotated_images = [image for image in images if annotations_by_image.get(image.id)]

        self._report(progress_callback, "Odczyt rozmiarów obrazów", 0, len(annotated_images))
        image_sizes: dict[int, tuple[int, int] | None] = {}
        # Only the file headers are read; doing it in parallel hides the disk latency.
        with ThreadPoolExecutor(max_workers=self.SIZE_READ_WORKERS) as pool:
            for chunk_start in range(0, len(annotated_images), self.SIZE_READ_CHUNK):
                check_cancel()
                chunk = annotated_images[chunk_start : chunk_start + self.SIZE_READ_CHUNK]
                for image, size in zip(chunk, pool.map(self._cached_image_size, [image.file_path for image in chunk])):
                    image_sizes[image.id] = size
                self._report(progress_callback, "Odczyt rozmiarów obrazów", chunk_start + len(chunk), len(annotated_images))

        samples: list[dict[str, object]] = []
        skipped_without_geometry = 0
        total_annotations = 0
        for image in annotated_images:
            check_cancel()
            size = image_sizes.get(image.id)
            for annotation in annotations_by_image.get(image.id, []):
                total_annotations += 1
                label_type = self._annotation_type(annotation)
                if label_type not in GEOMETRY_TYPES:
                    skipped_without_geometry += 1
                    continue
                sample = self._build_sample(annotation, label_type, image, size)
                samples.append(sample)

        classes: dict[tuple[object, str], list[dict[str, object]]] = {}
        for sample in samples:
            classes.setdefault((sample["class_key"], str(sample["label_type"])), []).append(sample)
        # One step per label (single checks), one for the duplicate search and one per class.
        analysis_total = len(samples) + 1 + len(classes)
        self._report(progress_callback, "Analiza położenia etykiet", 0, max(1, analysis_total))
        issues_by_annotation: dict[int, list[dict[str, object]]] = {}
        scores: dict[int, float] = {}

        def add_issue(sample: dict[str, object], code: str, severity: str, message: str, score: float) -> None:
            annotation_id = int(sample["annotation_id"])
            issues_by_annotation.setdefault(annotation_id, []).append(
                {"code": code, "severity": severity, "message": message}
            )
            scores[annotation_id] = max(scores.get(annotation_id, 0.0), float(score))

        for sample_index, sample in enumerate(samples, start=1):
            self._check_single(sample, add_issue)
            if sample_index % self.PROGRESS_EVERY_SAMPLES == 0:
                check_cancel()
                self._report(progress_callback, "Analiza położenia etykiet", sample_index, analysis_total)

        check_cancel()
        self._report(progress_callback, "Wyszukiwanie zdublowanych etykiet", len(samples), analysis_total)
        self._check_duplicates(samples, add_issue)

        class_summaries: list[dict[str, object]] = []
        for class_index, ((_class_key, label_type), class_samples) in enumerate(sorted(classes.items(), key=lambda item: str(item[1][0]["label_name"]).lower()), start=1):
            check_cancel()
            self._report(
                progress_callback,
                "Statystyki klas etykiet",
                len(samples) + class_index,
                analysis_total,
                str(class_samples[0]["label_name"]),
            )
            valid = [sample for sample in class_samples if sample["bbox"] is not None]
            if len(valid) >= self.MIN_CLASS_SAMPLES:
                self._check_class_statistics(valid, label_type, add_issue)
            class_summaries.append(self._class_summary(class_samples, label_type, issues_by_annotation))
        self._report(progress_callback, "Statystyki klas etykiet", analysis_total, analysis_total)

        items: list[dict[str, object]] = []
        for sample in samples:
            annotation_id = int(sample["annotation_id"])
            issues = issues_by_annotation.get(annotation_id)
            if not issues:
                continue
            severity = "error" if any(issue["severity"] == "error" for issue in issues) else "warning"
            image = images_by_id.get(int(sample["image_id"]))
            items.append(
                {
                    "annotation_id": annotation_id,
                    "image_id": int(sample["image_id"]),
                    "path": image.file_path if image is not None else "",
                    "label_name": sample["label_name"],
                    "label_type": sample["label_type"],
                    "severity": severity,
                    "score": round(scores.get(annotation_id, 0.0), 3),
                    "issues": issues,
                    "bbox": sample["bbox"],
                    "issue_codes": sorted({str(issue["code"]) for issue in issues}),
                }
            )
        items.sort(key=lambda item: (0 if item["severity"] == "error" else 1, -float(item["score"])))
        for position, item in enumerate(items, start=1):
            item["position"] = position

        error_count = sum(1 for item in items if item["severity"] == "error")
        aspects = [width / height for width, height in (size for size in image_sizes.values() if size is not None)]
        return {
            "task_id": task_id,
            "overall": self._overall_summary(samples, issues_by_annotation),
            "summary": {
                # Median width / height of the annotated images: the map keeps their proportions.
                "image_aspect": round(median(aspects), 4) if aspects else self.DEFAULT_IMAGE_ASPECT,
                "images_total": len(images),
                "images_annotated": len(annotated_images),
                "annotations_total": total_annotations,
                "annotations_analyzed": len(samples),
                "skipped_without_geometry": skipped_without_geometry,
                "flagged_annotations": len(items),
                "error_annotations": error_count,
                "warning_annotations": len(items) - error_count,
                "classes": len(class_summaries),
                "min_class_samples": self.MIN_CLASS_SAMPLES,
            },
            "classes": class_summaries,
            "items": items,
        }

    # ------------------------------------------------------------------ geometry

    @staticmethod
    def _annotation_type(annotation) -> str:
        definition = annotation.annotation_definition
        if isinstance(definition, dict) and isinstance(definition.get("type"), str) and definition.get("type"):
            return str(definition["type"])
        return str(annotation.label_type)

    def _cached_image_size(self, file_path: str) -> tuple[int, int] | None:
        try:
            modified = Path(file_path).stat().st_mtime if file_path else -1.0
        except OSError:
            return None
        cached = self._size_cache.get(file_path)
        if cached is not None and cached[0] == modified:
            return cached[1]
        size = self._read_image_size(file_path)
        self._size_cache[file_path] = (modified, size)
        return size

    @staticmethod
    def _read_image_size(file_path: str) -> tuple[int, int] | None:
        if Image is None or not file_path:
            return None
        try:
            if not Path(file_path).is_file():
                return None
            with Image.open(file_path) as image:
                width, height = image.size
        except (OSError, ValueError):
            return None
        if width <= 0 or height <= 0:
            return None
        return int(width), int(height)

    @staticmethod
    def _visible_points(definition) -> tuple[list[tuple[float, float]], int]:
        """Visible, finite points of a definition and the number of invalid (NaN / malformed) ones."""
        points: list[tuple[float, float]] = []
        invalid = 0
        raw_points = definition.get("points", []) if isinstance(definition, dict) else []
        if not isinstance(raw_points, list):
            return points, 1
        for point in raw_points:
            if not isinstance(point, dict):
                invalid += 1
                continue
            try:
                if int(point.get("visibility", 2)) <= 0:
                    continue
                x_value = float(point["x"])
                y_value = float(point["y"])
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
            if not (math.isfinite(x_value) and math.isfinite(y_value)):
                invalid += 1
                continue
            points.append((x_value, y_value))
        return points, invalid

    @staticmethod
    def _polygon_area(points: list[tuple[float, float]], width: float, height: float) -> float:
        if len(points) < 3:
            return 0.0
        total = 0.0
        for index, (x_first, y_first) in enumerate(points):
            x_second, y_second = points[(index + 1) % len(points)]
            total += (x_first * width) * (y_second * height) - (x_second * width) * (y_first * height)
        return abs(total) / 2.0

    def _build_sample(self, annotation, label_type: str, image, size: tuple[int, int] | None) -> dict[str, object]:
        width, height = size if size is not None else (1000, 1000)
        points, invalid = self._visible_points(annotation.annotation_definition)
        sample: dict[str, object] = {
            "annotation_id": int(annotation.id),
            "image_id": int(image.id),
            "class_key": annotation.label_template_id if annotation.label_template_id is not None else annotation.label_name,
            "label_name": annotation.label_name,
            "label_type": label_type,
            "size_known": size is not None,
            "image_size": (width, height),
            "points": points,
            "invalid_points": invalid,
            "bbox": None,
        }
        if not points:
            return sample
        x_values = [point[0] for point in points]
        y_values = [point[1] for point in points]
        bbox = (min(x_values), min(y_values), max(x_values), max(y_values))
        box_width_px = (bbox[2] - bbox[0]) * width
        box_height_px = (bbox[3] - bbox[1]) * height
        if label_type in {"Polygon", "Segmentacja (maska)"}:
            area_px = self._polygon_area(points, width, height)
        else:
            area_px = box_width_px * box_height_px
        sample.update(
            {
                "bbox": bbox,
                "center": ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2),
                "width_px": box_width_px,
                "height_px": box_height_px,
                "area_px": area_px,
                "area_fraction": area_px / max(1.0, float(width * height)),
            }
        )
        return sample

    # ------------------------------------------------------------------ checks

    def _check_single(self, sample: dict[str, object], add_issue) -> None:
        label_type = str(sample["label_type"])
        points = list(sample["points"])
        if not points:
            add_issue(sample, "no_points", "error", "Etykieta nie ma żadnego poprawnego, widocznego punktu.", 100.0)
            return
        if int(sample["invalid_points"]):
            add_issue(sample, "invalid_points", "error", f"Nieprawidłowe współrzędne punktów: {int(sample['invalid_points'])}.", 90.0)

        tolerance = self.OUTSIDE_TOLERANCE
        outside = [point for point in points if not (-tolerance <= point[0] <= 1 + tolerance and -tolerance <= point[1] <= 1 + tolerance)]
        if outside:
            worst = max(max(-point[0], point[0] - 1, -point[1], point[1] - 1, 0.0) for point in outside)
            add_issue(
                sample,
                "outside",
                "error",
                f"Etykieta wychodzi poza obraz: {len(outside)} z {len(points)} punktów, do {worst * 100:.1f}% rozmiaru obrazu.",
                50.0 + min(40.0, worst * 100),
            )

        if label_type in POINT_TYPES:
            return
        width_px = float(sample["width_px"])
        height_px = float(sample["height_px"])
        if label_type == "Polyline":
            if math.hypot(width_px, height_px) < self.MIN_SIZE_PX:
                add_issue(sample, "degenerate", "error", "Polilinia o zerowej długości (wszystkie punkty w jednym miejscu).", 80.0)
            return
        if len(points) >= 2 and (width_px < self.MIN_SIZE_PX or height_px < self.MIN_SIZE_PX):
            add_issue(
                sample,
                "degenerate",
                "error",
                f"Zdegenerowana etykieta: {width_px:.1f} x {height_px:.1f} px (prawie zerowa szerokość lub wysokość).",
                80.0,
            )
        elif label_type in AREA_TYPES and len(points) == 1:
            add_issue(sample, "degenerate", "error", "Etykieta powierzchniowa ma tylko jeden punkt.", 80.0)

    def _check_duplicates(self, samples: list[dict[str, object]], add_issue) -> None:
        groups: dict[tuple[int, object, str], list[dict[str, object]]] = {}
        for sample in samples:
            if sample["bbox"] is None:
                continue
            groups.setdefault((int(sample["image_id"]), sample["class_key"], str(sample["label_type"])), []).append(sample)
        for (_image_id, _class_key, label_type), group in groups.items():
            if len(group) < 2:
                continue
            for first_index, first in enumerate(group):
                for second in group[first_index + 1 :]:
                    if label_type in POINT_TYPES:
                        first_center, second_center = first["center"], second["center"]
                        duplicated = math.dist(first_center, second_center) <= self.DUPLICATE_POINT_DISTANCE
                        similarity_text = "w tym samym miejscu"
                    else:
                        iou = self._box_iou(first["bbox"], second["bbox"])
                        duplicated = iou >= self.DUPLICATE_IOU
                        similarity_text = f"IoU {iou:.2f}"
                    if not duplicated:
                        continue
                    for sample, other in ((first, second), (second, first)):
                        add_issue(
                            sample,
                            "duplicate",
                            "warning",
                            f"Prawdopodobny duplikat: druga etykieta '{other['label_name']}' na tym obrazie ({similarity_text}).",
                            6.0,
                        )

    @staticmethod
    def _box_iou(first, second) -> float:
        left = max(first[0], second[0])
        top = max(first[1], second[1])
        right = min(first[2], second[2])
        bottom = min(first[3], second[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        union = first_area + second_area - intersection
        if union <= 0:
            # Two zero-area boxes (points) are duplicates when they coincide.
            return 1.0 if first == second else 0.0
        return intersection / union

    @staticmethod
    def _robust_stats(values: list[float], min_mad: float) -> tuple[float, float]:
        center = median(values)
        mad = median(abs(value - center) for value in values)
        # 1.4826 * MAD estimates the standard deviation of normally distributed data.
        return center, max(min_mad, 1.4826 * mad)

    def _check_class_statistics(self, samples: list[dict[str, object]], label_type: str, add_issue) -> None:
        label_name = str(samples[0]["label_name"])
        center_x, spread_x = self._robust_stats([float(sample["center"][0]) for sample in samples], self.MIN_POSITION_MAD)
        center_y, spread_y = self._robust_stats([float(sample["center"][1]) for sample in samples], self.MIN_POSITION_MAD)
        for sample in samples:
            z_x = (float(sample["center"][0]) - center_x) / spread_x
            z_y = (float(sample["center"][1]) - center_y) / spread_y
            distance = math.hypot(z_x, z_y)
            if distance > self.POSITION_Z_THRESHOLD:
                add_issue(
                    sample,
                    "position",
                    "warning",
                    f"Nietypowe położenie dla klasy '{label_name}': środek ({float(sample['center'][0]):.2f}, "
                    f"{float(sample['center'][1]):.2f}), typowo ({center_x:.2f}, {center_y:.2f}); odchylenie {distance:.1f}.",
                    distance,
                )

        if label_type in POINT_TYPES:
            return
        sized = [sample for sample in samples if float(sample["area_px"]) > 0]
        if len(sized) >= self.MIN_CLASS_SAMPLES:
            log_areas = [math.log(float(sample["area_px"])) for sample in sized]
            area_center, area_spread = self._robust_stats(log_areas, self.MIN_LOG_MAD)
            for sample, log_area in zip(sized, log_areas):
                z_value = (log_area - area_center) / area_spread
                if abs(z_value) > self.ROBUST_Z_THRESHOLD:
                    ratio = math.exp(log_area - area_center)
                    kind = "duża" if z_value > 0 else "mała"
                    ratio_text = f"{ratio:.1f}x" if ratio >= 1 else f"1/{1 / max(ratio, 1e-9):.1f}"
                    add_issue(
                        sample,
                        "size",
                        "warning",
                        f"Nietypowo {kind} etykieta dla klasy '{label_name}': {ratio_text} mediany pola "
                        f"({float(sample['width_px']):.0f} x {float(sample['height_px']):.0f} px); odchylenie {abs(z_value):.1f}.",
                        abs(z_value),
                    )

        if label_type not in AREA_TYPES:
            return
        proportional = [sample for sample in samples if float(sample["width_px"]) > 0 and float(sample["height_px"]) > 0]
        if len(proportional) < self.MIN_CLASS_SAMPLES:
            return
        log_ratios = [math.log(float(sample["width_px"]) / float(sample["height_px"])) for sample in proportional]
        ratio_center, ratio_spread = self._robust_stats(log_ratios, self.MIN_LOG_MAD)
        for sample, log_ratio in zip(proportional, log_ratios):
            z_value = (log_ratio - ratio_center) / ratio_spread
            if abs(z_value) > self.ROBUST_Z_THRESHOLD:
                add_issue(
                    sample,
                    "aspect",
                    "warning",
                    f"Nietypowe proporcje dla klasy '{label_name}': szer./wys. = {math.exp(log_ratio):.2f}, "
                    f"typowo {math.exp(ratio_center):.2f}; odchylenie {abs(z_value):.1f}.",
                    abs(z_value),
                )

    # ------------------------------------------------------------------ class summary

    @staticmethod
    def _quantile(values: list[float], fraction: float) -> float:
        ordered = sorted(values)
        if not ordered:
            return 0.0
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    def _class_summary(
        self,
        samples: list[dict[str, object]],
        label_type: str,
        issues_by_annotation: dict[int, list[dict[str, object]]],
    ) -> dict[str, object]:
        valid = [sample for sample in samples if sample["bbox"] is not None]
        centers = [sample["center"] for sample in valid]
        x_values = [float(center[0]) for center in centers]
        y_values = [float(center[1]) for center in centers]
        widths = [float(sample["width_px"]) for sample in valid]
        heights = [float(sample["height_px"]) for sample in valid]
        summary = self._map_summary(samples, valid, issues_by_annotation)
        summary.update(
            {
                "label_name": samples[0]["label_name"],
                "label_type": label_type,
                "statistics_enabled": len(valid) >= self.MIN_CLASS_SAMPLES,
                "center_median": (median(x_values), median(y_values)) if centers else None,
                "center_iqr": (
                    (self._quantile(x_values, 0.25), self._quantile(y_values, 0.25), self._quantile(x_values, 0.75), self._quantile(y_values, 0.75))
                    if centers
                    else None
                ),
                "size_median_px": (median(widths), median(heights)) if valid and label_type not in POINT_TYPES else None,
            }
        )
        return summary

    def _overall_summary(
        self,
        samples: list[dict[str, object]],
        issues_by_annotation: dict[int, list[dict[str, object]]],
    ) -> dict[str, object]:
        """Maps of all classes together; their points are the concatenated points of the classes."""
        valid = [sample for sample in samples if sample["bbox"] is not None]
        return self._map_summary(samples, valid, issues_by_annotation, with_points=False)

    def _map_summary(
        self,
        samples: list[dict[str, object]],
        valid: list[dict[str, object]],
        issues_by_annotation: dict[int, list[dict[str, object]]],
        with_points: bool = True,
    ) -> dict[str, object]:
        flagged_ids = {int(sample["annotation_id"]) for sample in samples if issues_by_annotation.get(int(sample["annotation_id"]))}
        edge_count = sum(
            1
            for sample in valid
            if sample["bbox"][0] <= self.EDGE_MARGIN
            or sample["bbox"][1] <= self.EDGE_MARGIN
            or sample["bbox"][2] >= 1 - self.EDGE_MARGIN
            or sample["bbox"][3] >= 1 - self.EDGE_MARGIN
        )
        shown = valid if with_points else []
        if len(shown) > self.MAP_POINTS_LIMIT:
            step = len(shown) / self.MAP_POINTS_LIMIT
            shown = [shown[int(index * step)] for index in range(self.MAP_POINTS_LIMIT)]
        return {
            "count": len(samples),
            "valid_count": len(valid),
            "flagged": len(flagged_ids),
            "edge_count": edge_count,
            "heatmap": self._coverage_grid(valid),
            "density": self._density_grid([sample["center"] for sample in valid]),
            # (x0, y0, x1, y1, annotation id, image id) of the labels drawn on the map.
            "points": [
                (*(round(float(value), 4) for value in sample["bbox"]), int(sample["annotation_id"]), int(sample["image_id"]))
                for sample in shown
            ],
        }

    def _coverage_grid(self, valid: list[dict[str, object]]) -> list[list[float]]:
        """How often each cell of the image is covered by a label (1 = the most covered cell)."""
        grid_size = self.HEATMAP_SIZE
        heatmap = [[0.0] * grid_size for _ in range(grid_size)]
        for sample in valid:
            x0, y0, x1, y1 = sample["bbox"]
            x0, x1 = min(1.0, max(0.0, x0)), min(1.0, max(0.0, x1))
            y0, y1 = min(1.0, max(0.0, y0)), min(1.0, max(0.0, y1))
            if sample["label_type"] in POINT_TYPES or sample["label_type"] == "Skeleton":
                # Keypoints: every visible point counts, so the map shows where the joints lie.
                cells = {
                    (min(grid_size - 1, int(min(1.0, max(0.0, y)) * grid_size)), min(grid_size - 1, int(min(1.0, max(0.0, x)) * grid_size)))
                    for x, y in sample["points"]
                }
            else:
                column_start = min(grid_size - 1, int(x0 * grid_size))
                column_end = min(grid_size - 1, int(x1 * grid_size))
                row_start = min(grid_size - 1, int(y0 * grid_size))
                row_end = min(grid_size - 1, int(y1 * grid_size))
                cells = {(row, column) for row in range(row_start, row_end + 1) for column in range(column_start, column_end + 1)}
            for row, column in cells:
                heatmap[row][column] += 1.0
        peak = max((value for row in heatmap for value in row), default=0.0)
        if peak > 0:
            heatmap = [[round(value / peak, 4) for value in row] for row in heatmap]
        return heatmap

    def _density_grid(self, centers: list[tuple[float, float]]) -> list[list[float]]:
        """Gaussian kernel density of the label centres on a grid (1 = the densest cell).

        The bandwidth follows Scott's rule (robust spread * n^(-1/6) in 2-D) separately for x
        and y; the image borders reflect the kernel, so labels at the edge are not diluted.
        """
        grid_size = self.DENSITY_SIZE
        if not centers:
            return [[0.0] * grid_size for _ in range(grid_size)]
        x_values = np.clip(np.array([float(center[0]) for center in centers]), 0.0, 1.0)
        y_values = np.clip(np.array([float(center[1]) for center in centers]), 0.0, 1.0)
        histogram, _y_edges, _x_edges = np.histogram2d(y_values, x_values, bins=grid_size, range=[[0.0, 1.0], [0.0, 1.0]])
        factor = len(centers) ** (-1.0 / 6.0)
        for axis, values in ((1, x_values), (0, y_values)):
            bandwidth = min(self.MAX_DENSITY_BANDWIDTH, max(self.MIN_DENSITY_BANDWIDTH, self._robust_spread(values) * factor))
            histogram = self._blur_axis(histogram, bandwidth * grid_size, axis)
        peak = float(histogram.max())
        if peak <= 0:
            return [[0.0] * grid_size for _ in range(grid_size)]
        return np.round(histogram / peak, 4).tolist()

    @staticmethod
    def _robust_spread(values: np.ndarray) -> float:
        if len(values) < 2:
            return 0.0
        deviation = float(np.std(values))
        quartile_low, quartile_high = np.percentile(values, [25, 75])
        iqr_sigma = float(quartile_high - quartile_low) / 1.349
        return min(deviation, iqr_sigma) if iqr_sigma > 0 else deviation

    @staticmethod
    def _blur_axis(grid: np.ndarray, sigma: float, axis: int) -> np.ndarray:
        radius = int(min(grid.shape[axis] - 1, max(1, math.ceil(3 * sigma))))
        offsets = np.arange(-radius, radius + 1, dtype=float)
        kernel = np.exp(-0.5 * (offsets / max(sigma, 1e-6)) ** 2)
        kernel /= kernel.sum()
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        padded = np.pad(grid, padding, mode="symmetric")
        return np.apply_along_axis(lambda line: np.convolve(line, kernel, mode="valid"), axis, padded)

    @staticmethod
    def _report(callback, phase: str, completed: int, total: int, details: str | None = None) -> None:
        if callback is None:
            return
        text = f"{phase}: {int(completed)} / {int(total)}"
        callback(phase, int(completed), int(total), f"{text} - {details}" if details else text)
