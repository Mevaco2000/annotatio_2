from __future__ import annotations

import math
import shutil
import time
from datetime import datetime
from pathlib import Path

from database.repositories import AppRepository

try:
    import open_clip
except ImportError:
    open_clip = None

try:
    import torch
except ImportError:
    torch = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.models.yolo.pose import PoseTrainer
except ImportError:
    YOLO = None
    DetectionTrainer = object
    PoseTrainer = object


class _NoValidationTrainerMixin:
    def validate(self):
        return {}, 0.0

    def final_eval(self) -> None:
        return None


class NoValidationDetectionTrainer(_NoValidationTrainerMixin, DetectionTrainer):
    pass


class NoValidationPoseTrainer(_NoValidationTrainerMixin, PoseTrainer):
    pass


class LabelsChecksService:
    def __init__(self, repository: AppRepository, runs_root: Path) -> None:
        self.repository = repository
        self.runs_root = Path(runs_root)
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_device: str | None = None

    def get_description(self) -> str:
        return (
            "Modul weryfikacji annotacji jest przygotowany jako osobny serwis.\n\n"
            "Docelowo w tym miejscu beda uruchamiane reguly sprawdzajace jakosc labeli, "
            "spojnosc typow annotacji, brakujace punkty, niepoprawne bounding boxy oraz inne problemy w danych."
        )

    def train_yolo(
        self,
        project_id: int,
        task_ids: list[int],
        model_path: str,
        epochs: int,
        image_size: int,
        device: str = "auto",
        progress_callback=None,
    ) -> Path:
        if YOLO is None:
            raise ValueError("Trenowanie YOLO wymaga pakietu ultralytics.")
        if not task_ids:
            raise ValueError("Wybierz przynajmniej jeden task do treningu.")
        if epochs < 1 or image_size < 32:
            raise ValueError("Liczba epok musi być dodatnia, a rozmiar obrazu co najmniej 32.")
        if device == "0" and (torch is None or not torch.cuda.is_available()):
            raise ValueError("CUDA nie jest dostępna w bieżącym interpreterze PyTorch.")

        project = self.repository.get_project(project_id)
        if project is None:
            raise ValueError("Nie znaleziono projektu.")
        tasks_by_id = {task.id: task for task in self.repository.list_tasks(project_id)}
        selected_tasks = [tasks_by_id[task_id] for task_id in task_ids if task_id in tasks_by_id]
        if len(selected_tasks) != len(set(task_ids)):
            raise ValueError("Wybrane taski muszą należeć do tego samego projektu.")

        labels = self.repository.list_label_templates(project_id)
        label_types = {label.label_type for label in labels}
        if label_types and label_types <= {"Bounding box"}:
            mode, eligible_types = "detection", {"Bounding box"}
        elif label_types and label_types <= {"Polygon", "Segmentacja (maska)"}:
            mode, eligible_types = "segment", {"Polygon", "Segmentacja (maska)"}
        elif label_types and label_types <= {"Skeleton", "Point"}:
            mode, eligible_types = "pose", {"Skeleton", "Point"}
        else:
            raise ValueError("Trening YOLO obsługuje projekty z bboxami, segmentacją albo keypointami.")

        source_images = [image for task in selected_tasks for image in self.repository.list_images(task.id)]
        images = []
        skipped_paths: list[str] = []
        for index, image in enumerate(source_images, start=1):
            source = Path(image.file_path)
            if source.is_file():
                images.append(image)
                continue
            skipped_paths.append(str(source))
            self._report(
                progress_callback,
                "dataset",
                index,
                len(source_images),
                f"Pominięto obraz: {source} (plik nie istnieje lub nie jest dostępny)",
            )
        if len(images) < 2:
            details = "\n".join(skipped_paths[:5]) or "brak dostępnych plików"
            raise ValueError(
                "Wybrane taski muszą zawierać co najmniej dwa dostępne obrazy. "
                f"Pominięte ścieżki ({len(skipped_paths)}):\n{details}"
            )
        resolved_device = "0" if device == "auto" and torch is not None and torch.cuda.is_available() else device
        if resolved_device == "auto":
            resolved_device = "cpu"
        run_root = self.runs_root / f"yolo_{project.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_root = run_root / "dataset"
        class_by_label_id = {label.id: index for index, label in enumerate(labels) if label.label_type in eligible_types}
        max_keypoints = self._max_keypoint_count(labels, images) if mode == "pose" else 0
        split_paths: dict[str, list[str]] = {"train": [], "valid": []}
        for index, image in enumerate(images, start=1):
            split_name = "valid" if index % 5 == 0 else "train"
            source = Path(image.file_path)
            image_target = dataset_root / "images" / split_name / f"{index:06d}_{source.name}"
            label_target = dataset_root / "labels" / split_name / f"{image_target.stem}.txt"
            try:
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, image_target)
                annotations = self.repository.list_annotations(image.id)
                label_target.write_text(
                    "\n".join(self._build_yolo_lines(annotations, class_by_label_id, mode, max_keypoints)),
                    encoding="utf-8",
                )
            except OSError as error:
                skipped_paths.append(str(source))
                self._report(
                    progress_callback,
                    "dataset",
                    index,
                    len(images),
                    f"Pominięto obraz: {source} ({error})",
                )
                continue
            split_paths[split_name].append(str(image_target))
            self._report(progress_callback, "dataset", index, len(images), source.name)

        prepared_count = len(split_paths["train"]) + len(split_paths["valid"])
        if prepared_count < 2:
            details = "\n".join(skipped_paths[:5]) or "brak dostępnych plików"
            raise ValueError(
                "Po pominięciu niedostępnych obrazów pozostało mniej niż dwa pliki do treningu. "
                f"Pominięte ścieżki ({len(skipped_paths)}):\n{details}"
            )
        if skipped_paths:
            self._report(
                progress_callback,
                "dataset",
                len(images),
                len(images),
                f"Przygotowano {prepared_count} obrazów. Pominięto niedostępne: {len(skipped_paths)}.",
            )
        if not split_paths["valid"]:
            split_paths["valid"] = list(split_paths["train"])
        train_list = dataset_root / "train.txt"
        valid_list = dataset_root / "valid.txt"
        train_list.write_text("\n".join(split_paths["train"]), encoding="utf-8")
        valid_list.write_text("\n".join(split_paths["valid"]), encoding="utf-8")
        data_path = dataset_root / "data.yaml"
        self._write_data_yaml(data_path, train_list, valid_list, labels, max_keypoints if mode == "pose" else 0)

        self._report(progress_callback, "training", 0, epochs, "Uruchamianie treningu YOLO.")
        model = YOLO(model_path)
        self._attach_training_progress(model, "training", progress_callback, resolved_device)
        model.train(
            data=str(data_path),
            epochs=epochs,
            imgsz=image_size,
            project=str(run_root),
            name="training",
            exist_ok=True,
            verbose=False,
            workers=0,
            device=resolved_device,
        )
        return self._resolve_training_weights(model, run_root / "training")

    def find_duplicate_images(
        self,
        task_id: int,
        similarity_threshold: float = 0.98,
        progress_callback=None,
        cancel_event=None,
    ) -> list[list[dict[str, object]]]:
        if open_clip is None or torch is None or Image is None:
            raise ValueError("Wyszukiwanie duplikatow CLIP wymaga pakietu open-clip-torch, PyTorch i Pillow.")
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("Prog podobienstwa CLIP musi byc w zakresie 0-1.")

        images = [
            image
            for image in self.repository.list_images(task_id)
            if Path(image.file_path).exists() and Path(image.file_path).is_file()
        ]
        if len(images) < 2:
            return []

        def raise_if_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Wyszukiwanie duplikatów zostało anulowane.")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        raise_if_cancelled()
        if progress_callback is not None:
            progress_callback("model", 0, len(images), f"Ładowanie CLIP ViT-B-32 na urządzeniu {device.upper()}...")
        if self._clip_model is None or self._clip_preprocess is None or self._clip_device != device:
            model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            self._clip_model = model.to(device)
            self._clip_model.eval()
            self._clip_preprocess = preprocess
            self._clip_device = device
        model = self._clip_model
        preprocess = self._clip_preprocess
        embedding_batches = []
        batch_size = 32 if device == "cuda" else 8
        started_at = time.perf_counter()
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch_records = images[start : start + batch_size]
                tensors = []
                for image in batch_records:
                    raise_if_cancelled()
                    with Image.open(image.file_path) as source:
                        tensors.append(preprocess(source.convert("RGB")))
                batch = torch.stack(tensors).to(device)
                embeddings = model.encode_image(batch)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                embedding_batches.append(embeddings.cpu())
                raise_if_cancelled()
                if progress_callback is not None:
                    completed = min(start + len(batch_records), len(images))
                    elapsed = max(1e-6, time.perf_counter() - started_at)
                    rate = completed / elapsed
                    eta = (len(images) - completed) / rate if rate > 0 else 0.0
                    progress_callback(
                        "embeddings",
                        completed,
                        len(images),
                        f"Batch {start // batch_size + 1}/{math.ceil(len(images) / batch_size)} | "
                        f"{rate:.2f} obrazu/s | ETA {eta:.0f} s | {Path(batch_records[-1].file_path).name}",
                    )

        all_embeddings = torch.cat(embedding_batches, dim=0)
        if progress_callback is not None:
            progress_callback("similarities", 0, len(images), "Obliczanie macierzy podobieństwa cosinusowego...")
        similarities = all_embeddings @ all_embeddings.T
        parents = list(range(len(images)))

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first: int, second: int) -> None:
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parents[second_root] = first_root

        for first in range(len(images)):
            raise_if_cancelled()
            for second in range(first + 1, len(images)):
                if float(similarities[first, second]) >= similarity_threshold:
                    union(first, second)
            if progress_callback is not None and (first % 25 == 0 or first == len(images) - 1):
                progress_callback(
                    "similarities",
                    first + 1,
                    len(images),
                    f"Porównano {first + 1}/{len(images)} wierszy macierzy podobieństwa.",
                )

        components: dict[int, list[int]] = {}
        for index in range(len(images)):
            raise_if_cancelled()
            components.setdefault(find(index), []).append(index)

        groups: list[list[dict[str, object]]] = []
        duplicate_components = [indexes for indexes in components.values() if len(indexes) >= 2]
        for component_index, indexes in enumerate(duplicate_components, start=1):
            raise_if_cancelled()
            if len(indexes) < 2:
                continue
            group: list[dict[str, object]] = []
            for index in indexes:
                other_indexes = [other for other in indexes if other != index]
                closest_similarity = max(float(similarities[index, other]) for other in other_indexes)
                group.append(
                    {
                        "image_id": images[index].id,
                        "path": images[index].file_path,
                        "similarity": closest_similarity,
                    }
                )
            groups.append(sorted(group, key=lambda item: float(item["similarity"]), reverse=True))
            if progress_callback is not None:
                progress_callback(
                    "groups",
                    component_index,
                    len(duplicate_components),
                    f"Przygotowano {component_index}/{len(duplicate_components)} grup duplikatów.",
                )
        return sorted(groups, key=lambda group: max(float(item["similarity"]) for item in group), reverse=True)

    def run_model_in_loop(
        self,
        task_id: int,
        stage_one_epochs: int,
        discard_percent: float,
        stage_two_epochs: int,
        device: str = "auto",
        progress_callback=None,
    ) -> list[dict[str, object]]:
        if YOLO is None:
            raise ValueError("Weryfikacja Model in the loop wymaga pakietu ultralytics.")
        if stage_one_epochs < 1 or stage_two_epochs < 1:
            raise ValueError("Liczba epok w obu etapach musi byc dodatnia.")
        if not 0 <= discard_percent < 100:
            raise ValueError("Procent odrzucanych probek musi byc w zakresie 0-99.")
        if device == "0" and (torch is None or not torch.cuda.is_available()):
            raise ValueError("CUDA nie jest dostępna w bieżącym interpreterze PyTorch.")
        resolved_device = "0" if device == "auto" and torch is not None and torch.cuda.is_available() else device
        if resolved_device == "auto":
            resolved_device = "cpu"

        task, project = self._find_task_and_project(task_id)
        images = self.repository.list_images(task_id)
        if not images:
            raise ValueError("Task nie zawiera obrazow.")
        labels = self.repository.list_label_templates(project.id)
        label_types = {label.label_type for label in labels}
        if label_types and label_types <= {"Bounding box"}:
            mode, base_model = "detection", "yolov8n.pt"
            eligible_types = {"Bounding box"}
        elif label_types and label_types <= {"Skeleton", "Point"}:
            mode, base_model = "pose", "yolov8n-pose.pt"
            eligible_types = {"Skeleton", "Point"}
        else:
            raise ValueError("Model in the loop obsluguje taski bbox-only albo Skeleton/Point-only.")

        run_root = self.runs_root / f"{task.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_root = run_root / "dataset"
        image_dir = dataset_root / "images"
        label_dir = dataset_root / "labels"
        image_dir.mkdir(parents=True, exist_ok=False)
        label_dir.mkdir(parents=True, exist_ok=True)
        eligible_labels = [label for label in labels if label.label_type in eligible_types]
        class_by_label_id = {label.id: index for index, label in enumerate(eligible_labels)}
        max_keypoints = self._max_keypoint_count(eligible_labels, images) if mode == "pose" else 0
        samples: list[dict[str, object]] = []

        for index, image in enumerate(images, start=1):
            source = Path(image.file_path)
            if not source.exists():
                continue
            target_name = f"{index:06d}_{source.name}"
            target = image_dir / target_name
            shutil.copy2(source, target)
            annotations = self.repository.list_annotations(image.id)
            lines = self._build_yolo_lines(annotations, class_by_label_id, mode, max_keypoints)
            (label_dir / f"{target.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
            samples.append({"image_id": image.id, "path": image.file_path, "training_path": str(target), "annotations": annotations})
        if not samples:
            raise ValueError("Nie znaleziono dostepnych plikow obrazow w tasku.")

        full_list = dataset_root / "all.txt"
        full_list.write_text("\n".join(str(item["training_path"]) for item in samples), encoding="utf-8")
        data_path = dataset_root / "data.yaml"
        self._write_data_yaml(data_path, full_list, full_list, eligible_labels, max_keypoints)

        self._report(progress_callback, "stage1", 0, len(samples), "Trening etapu 1")
        stage_one_model = YOLO(base_model)
        self._attach_training_progress(stage_one_model, "stage1", progress_callback, resolved_device)
        stage_one_model.train(
            data=str(data_path), epochs=stage_one_epochs, imgsz=640, val=False,
            project=str(run_root), name="stage1", exist_ok=True, verbose=False, workers=0,
            plots=False, device=resolved_device,
            trainer=NoValidationPoseTrainer if mode == "pose" else NoValidationDetectionTrainer,
        )
        stage_one_weights = self._resolve_training_weights(stage_one_model, run_root / "stage1")
        stage_one_model = YOLO(str(stage_one_weights))
        first_scores = self._score_samples(stage_one_model, samples, class_by_label_id, mode, progress_callback, "score1")

        discard_count = min(len(samples) - 1, int(math.ceil(len(samples) * discard_percent / 100.0)))
        rejected_ids = {int(item["image_id"]) for item in sorted(first_scores, key=lambda item: float(item["error"]), reverse=True)[:discard_count]}
        retained = [item for item in samples if int(item["image_id"]) not in rejected_ids]
        stage_two_list = dataset_root / "stage2_train.txt"
        stage_two_list.write_text("\n".join(str(item["training_path"]) for item in retained), encoding="utf-8")
        self._write_data_yaml(data_path, stage_two_list, full_list, eligible_labels, max_keypoints)

        self._report(progress_callback, "stage2", 0, len(retained), "Trening etapu 2")
        stage_two_model = YOLO(str(stage_one_weights))
        self._attach_training_progress(stage_two_model, "stage2", progress_callback, resolved_device)
        stage_two_model.train(
            data=str(data_path), epochs=stage_two_epochs, imgsz=640, val=False,
            project=str(run_root), name="stage2", exist_ok=True, verbose=False, workers=0,
            plots=False, device=resolved_device,
            trainer=NoValidationPoseTrainer if mode == "pose" else NoValidationDetectionTrainer,
        )
        final_weights = self._resolve_training_weights(stage_two_model, run_root / "stage2")
        final_model = YOLO(str(final_weights))
        final_scores = self._score_samples(final_model, samples, class_by_label_id, mode, progress_callback, "score2")
        mean_error = sum(float(item["error"]) for item in final_scores) / max(1, len(final_scores))
        for item in final_scores:
            item["relative_error"] = float(item["error"]) / mean_error if mean_error > 1e-12 else 0.0
            item["mean_error"] = mean_error
            item["excluded_from_stage_two"] = int(item["image_id"]) in rejected_ids
            item["run_path"] = str(run_root)
        return sorted(final_scores, key=lambda item: float(item["error"]), reverse=True)

    def get_compute_device_info(self) -> tuple[bool, str]:
        cuda_available = bool(torch is not None and torch.cuda.is_available())
        cuda_name = torch.cuda.get_device_name(0) if cuda_available else ""
        return cuda_available, cuda_name

    def _resolve_training_weights(self, model, expected_run_dir: Path) -> Path:
        trainer = getattr(model, "trainer", None)
        trainer_last = getattr(trainer, "last", None)
        candidates = [Path(trainer_last)] if trainer_last else []
        candidates.append(expected_run_dir / "weights" / "last.pt")
        for candidate in candidates:
            if candidate.exists() and candidate.is_file():
                return candidate
        raise RuntimeError(f"Trening zakonczyl sie bez pliku wag last.pt w: {expected_run_dir}")

    def _attach_training_progress(self, model, phase: str, progress_callback, device: str) -> None:
        if progress_callback is None:
            return

        def on_train_start(trainer) -> None:
            self._report(
                progress_callback,
                phase,
                0,
                int(trainer.epochs),
                f"Urządzenie: {device.upper()} | obrazy: {len(trainer.train_loader.dataset)}",
            )

        def on_train_epoch_end(trainer) -> None:
            losses: dict[str, float] = {}
            if trainer.tloss is not None:
                try:
                    losses = {
                        str(name): float(value)
                        for name, value in trainer.label_loss_items(trainer.tloss).items()
                    }
                except (AttributeError, TypeError, ValueError):
                    losses = {"loss": float(trainer.tloss.mean().item())}
            metrics_text = " | ".join(f"{name}: {value:.4f}" for name, value in losses.items())
            elapsed = float(getattr(trainer, "epoch_time", 0.0) or 0.0)
            text = f"{metrics_text} | czas epoki: {elapsed:.1f} s" if metrics_text else f"Czas epoki: {elapsed:.1f} s"
            self._report(progress_callback, phase, int(trainer.epoch) + 1, int(trainer.epochs), text)

        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_fit_epoch_end", on_train_epoch_end)

    def _find_task_and_project(self, task_id: int):
        for project in self.repository.list_projects():
            for task in self.repository.list_tasks(project.id):
                if task.id == task_id:
                    return task, project
        raise ValueError("Nie znaleziono taska.")

    def _max_keypoint_count(self, labels, images) -> int:
        maximum = 1
        for label in labels:
            definition = label.preview_definition or {}
            points = definition.get("points", []) if isinstance(definition, dict) else []
            maximum = max(maximum, len(points) if isinstance(points, list) else 0)
        for image in images:
            for annotation in self.repository.list_annotations(image.id):
                definition = annotation.annotation_definition or {}
                points = definition.get("points", []) if isinstance(definition, dict) else []
                maximum = max(maximum, len(points) if isinstance(points, list) else 0)
        return maximum

    def _build_yolo_lines(self, annotations, class_by_label_id, mode: str, max_keypoints: int) -> list[str]:
        lines: list[str] = []
        for annotation in annotations:
            class_id = class_by_label_id.get(annotation.label_template_id)
            definition = annotation.annotation_definition or {}
            points = definition.get("points", []) if isinstance(definition, dict) else []
            normalized = [(float(point["x"]), float(point["y"]), 0 if int(point.get("visibility", 2)) <= 0 else 2) for point in points if isinstance(point, dict) and "x" in point and "y" in point]
            if class_id is None or not normalized:
                continue
            if mode == "detection" and annotation.label_type == "Bounding box" and len(normalized) >= 2:
                x_values, y_values = [item[0] for item in normalized[:2]], [item[1] for item in normalized[:2]]
                left, right, top, bottom = min(x_values), max(x_values), min(y_values), max(y_values)
                lines.append(f"{class_id} {(left + right) / 2:.6f} {(top + bottom) / 2:.6f} {right - left:.6f} {bottom - top:.6f}")
            elif mode == "segment" and annotation.label_type in {"Polygon", "Segmentacja (maska)"} and len(normalized) >= 3:
                points = " ".join(f"{x_pos:.6f} {y_pos:.6f}" for x_pos, y_pos, _visibility in normalized)
                lines.append(f"{class_id} {points}")
            elif mode == "pose" and annotation.label_type in {"Skeleton", "Point"}:
                visible = [(x, y) for x, y, visibility in normalized if visibility > 0] or [(x, y) for x, y, _ in normalized]
                left, right = min(item[0] for item in visible), max(item[0] for item in visible)
                top, bottom = min(item[1] for item in visible), max(item[1] for item in visible)
                values = [str(class_id), f"{(left + right) / 2:.6f}", f"{(top + bottom) / 2:.6f}", f"{max(right - left, 1e-6):.6f}", f"{max(bottom - top, 1e-6):.6f}"]
                for point_index in range(max_keypoints):
                    x_pos, y_pos, visibility = normalized[point_index] if point_index < len(normalized) else (0.0, 0.0, 0)
                    values.extend([f"{x_pos if visibility > 0 else 0.0:.6f}", f"{y_pos if visibility > 0 else 0.0:.6f}", str(visibility)])
                lines.append(" ".join(values))
        return lines

    def _write_data_yaml(self, path: Path, train_list: Path, val_list: Path, labels, keypoints: int) -> None:
        names = "\n".join(f"  {index}: {label.name!r}" for index, label in enumerate(labels))
        content = f"train: {train_list.as_posix()}\nval: {val_list.as_posix()}\nnc: {len(labels)}\nnames:\n{names}\n"
        if keypoints:
            content += f"kpt_shape: [{keypoints}, 3]\n"
        path.write_text(content, encoding="utf-8")

    def _score_samples(self, model, samples, class_by_label_id, mode: str, callback, phase: str) -> list[dict[str, object]]:
        scores: list[dict[str, object]] = []
        for index, sample in enumerate(samples, start=1):
            result = model.predict(str(sample["training_path"]), imgsz=640, conf=0.001, verbose=False)[0]
            ground_truth = self._ground_truth_objects(sample["annotations"], class_by_label_id, mode)
            predictions = self._prediction_objects(result, mode)
            error = self._set_prediction_error(ground_truth, predictions, mode)
            scores.append(
                {
                    "image_id": sample["image_id"],
                    "path": sample["path"],
                    "error": error,
                    "ground_truth_count": len(ground_truth),
                    "prediction_count": len(predictions),
                }
            )
            self._report(callback, phase, index, len(samples), Path(str(sample["path"])).name)
        return scores

    def _ground_truth_objects(self, annotations, class_by_label_id, mode: str) -> list[dict[str, object]]:
        objects: list[dict[str, object]] = []
        for annotation in annotations:
            class_id = class_by_label_id.get(annotation.label_template_id)
            definition = annotation.annotation_definition or {}
            points = definition.get("points", []) if isinstance(definition, dict) else []
            coords = [(float(point["x"]), float(point["y"])) for point in points if isinstance(point, dict) and "x" in point and "y" in point and int(point.get("visibility", 2)) > 0]
            if class_id is None or not coords:
                continue
            box = (min(x for x, _ in coords), min(y for _, y in coords), max(x for x, _ in coords), max(y for _, y in coords))
            objects.append({"class_id": class_id, "box": box, "points": coords if mode == "pose" else []})
        return objects

    def _prediction_objects(self, result, mode: str) -> list[dict[str, object]]:
        if result.boxes is None:
            return []
        classes = result.boxes.cls.cpu().tolist()
        boxes = result.boxes.xyxyn.cpu().tolist()
        keypoints = result.keypoints.xyn.cpu().tolist() if mode == "pose" and result.keypoints is not None else []
        return [{"class_id": int(class_id), "box": tuple(box), "points": keypoints[index] if index < len(keypoints) else []} for index, (class_id, box) in enumerate(zip(classes, boxes))]

    def _set_prediction_error(self, truth: list[dict[str, object]], predictions: list[dict[str, object]], mode: str) -> float:
        if not truth and not predictions:
            return 0.0
        remaining = set(range(len(predictions)))
        total = 0.0
        for expected in truth:
            candidates = [index for index in remaining if predictions[index]["class_id"] == expected["class_id"]]
            if not candidates:
                total += 1.0
                continue
            costs = [(self._object_error(expected, predictions[index], mode), index) for index in candidates]
            cost, best_index = min(costs)
            total += cost
            remaining.remove(best_index)
        total += float(len(remaining))
        return total / max(1, len(truth), len(predictions))

    def _object_error(self, expected: dict[str, object], predicted: dict[str, object], mode: str) -> float:
        box_error = 1.0 - self._box_iou(expected["box"], predicted["box"])
        if mode != "pose":
            return box_error
        expected_points = expected["points"]
        predicted_points = predicted["points"]
        if not expected_points or not predicted_points:
            return 1.0
        count = max(len(expected_points), len(predicted_points))
        point_error = 0.0
        for index in range(count):
            if index >= len(expected_points) or index >= len(predicted_points):
                point_error += 1.0
            else:
                dx = float(expected_points[index][0]) - float(predicted_points[index][0])
                dy = float(expected_points[index][1]) - float(predicted_points[index][1])
                point_error += min(1.0, math.sqrt(dx * dx + dy * dy) / math.sqrt(2.0))
        return 0.5 * box_error + 0.5 * point_error / count

    def _box_iou(self, first, second) -> float:
        left, top = max(float(first[0]), float(second[0])), max(float(first[1]), float(second[1]))
        right, bottom = min(float(first[2]), float(second[2])), min(float(first[3]), float(second[3]))
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        first_area = max(0.0, float(first[2]) - float(first[0])) * max(0.0, float(first[3]) - float(first[1]))
        second_area = max(0.0, float(second[2]) - float(second[0])) * max(0.0, float(second[3]) - float(second[1]))
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    def _report(self, callback, phase: str, completed: int, total: int, text: str) -> None:
        if callback is not None:
            callback(phase, completed, total, text)