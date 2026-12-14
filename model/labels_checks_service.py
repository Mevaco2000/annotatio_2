from __future__ import annotations

import gc
import math
import os
import random
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

from database.repositories import AppRepository
from model import progress, training_sessions
from model.training_sessions import YoloTrainingResult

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
    def __init__(self, repository: AppRepository, runs_root: Path, model_trainings_root: Path | None = None) -> None:
        self.repository = repository
        self.runs_root = Path(runs_root)
        self.model_trainings_root = Path(model_trainings_root) if model_trainings_root is not None else self.runs_root / "model_trainings"
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_device: str | None = None
        self._clip_embedding_cache: dict[str, tuple[tuple[int, int], object]] = {}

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
        batch_size: int,
        validation_percent: int,
        device: str = "auto",
        output_model_path: str | None = None,
        progress_callback=None,
        segment_epochs: int = 0,
    ) -> YoloTrainingResult:
        """Train a YOLO model on the selected tasks.

        ``segment_epochs`` > 0 splits the training: it stops after that many epochs (the learning
        rate schedule still covers all ``epochs``) and ``resume_yolo_training`` runs the next
        segment. Without it the training runs to the end, but can still be resumed if cut off."""
        if YOLO is None:
            raise ValueError("Trenowanie YOLO wymaga pakietu ultralytics.")
        if not task_ids:
            raise ValueError("Wybierz przynajmniej jeden task do treningu.")
        if epochs < 1 or image_size < 32 or batch_size < 1:
            raise ValueError("Liczba epok i batch size muszą być dodatnie, a rozmiar obrazu co najmniej 32.")
        if segment_epochs < 0:
            raise ValueError("Liczba epok w etapie nie może być ujemna.")
        if not 1 <= validation_percent <= 99:
            raise ValueError("Udział danych walidacyjnych musi mieścić się w zakresie 1-99%.")
        self._check_training_device(device)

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
        resolved_device = self._resolve_training_device(device)
        run_root = self.model_trainings_root / f"yolo_{self._safe_name(project.name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_root = run_root / "dataset"
        class_by_label_id = {label.id: index for index, label in enumerate(labels) if label.label_type in eligible_types}
        class_by_label_key = {
            (label.name, label.label_type): index
            for index, label in enumerate(labels)
            if label.label_type in eligible_types
        }
        max_keypoints = self._max_keypoint_count(labels, images) if mode == "pose" else 0
        split_paths: dict[str, list[str]] = {"train": [], "valid": []}
        validation_count = max(1, min(len(images) - 1, round(len(images) * validation_percent / 100.0)))
        shuffled_image_ids = [image.id for image in images]
        random.Random(42).shuffle(shuffled_image_ids)
        validation_image_ids = set(shuffled_image_ids[:validation_count])
        for index, image in enumerate(images, start=1):
            split_name = "valid" if image.id in validation_image_ids else "train"
            source = Path(image.file_path)
            image_target = dataset_root / "images" / split_name / f"{index:06d}_{source.name}"
            label_target = dataset_root / "labels" / split_name / f"{image_target.stem}.txt"
            try:
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, image_target)
                annotations = self.repository.list_annotations(image.id)
                label_target.write_text(
                    "\n".join(
                        self._build_yolo_lines(
                            annotations,
                            class_by_label_id,
                            mode,
                            max_keypoints,
                            class_by_label_key,
                        )
                    ),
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

        timestamp = training_sessions.now_text()
        session: dict[str, object] = {
            "version": 1,
            "status": training_sessions.STATUS_RUNNING,
            "project_id": int(project_id),
            "project_name": project.name,
            "task_ids": [int(task_id) for task_id in task_ids],
            "mode": mode,
            "model_path": str(model_path),
            "output_model_path": str(output_model_path) if output_model_path else None,
            "total_epochs": int(epochs),
            "segment_epochs": int(segment_epochs),
            "completed_epochs": 0,
            "image_size": int(image_size),
            "batch_size": int(batch_size),
            "validation_percent": int(validation_percent),
            "device": str(device),
            "resume_checkpoint": None,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        training_sessions.write_session(run_root, session)
        self._report(progress_callback, "training", 0, epochs, "Uruchamianie treningu YOLO.")
        return self._run_training_segment(
            run_root,
            session,
            str(model_path),
            {
                "data": str(data_path),
                "epochs": epochs,
                "imgsz": image_size,
                "batch": batch_size,
                "project": str(run_root),
                "name": training_sessions.TRAINING_RUN_NAME,
                "exist_ok": True,
                "verbose": False,
                "workers": 0,
                "device": resolved_device,
            },
            progress_callback,
        )

    def resume_yolo_training(
        self,
        session_dir: str | Path,
        segment_epochs: int | None = None,
        batch_size: int | None = None,
        device: str | None = None,
        progress_callback=None,
    ) -> YoloTrainingResult:
        """Run the next segment of a paused (or cut off) training from its checkpoint.

        The training continues where it stopped (same dataset, epoch count, learning rate schedule,
        optimizer state). ``segment_epochs`` (0: to the end), ``batch_size`` and ``device`` may change;
        ``None`` keeps the saved value."""
        if YOLO is None:
            raise ValueError("Trenowanie YOLO wymaga pakietu ultralytics.")
        run_root = Path(session_dir)
        session = training_sessions.read_session(run_root)
        if session is None:
            raise ValueError(f"Nie znaleziono zapisanego treningu w: {run_root}")
        if session.get("status") not in training_sessions.RESUMABLE_STATUSES:
            raise ValueError("Ten trening jest zakończony albo porzucony - nie można go wznowić.")
        total = int(session.get("total_epochs") or 0)
        completed = int(session.get("completed_epochs") or 0)
        if completed >= total:
            raise ValueError("Ten trening ma już wykonane wszystkie epoki.")
        checkpoint = training_sessions.resume_checkpoint(run_root, session)
        if checkpoint is None:
            raise ValueError(f"Brak checkpointu do wznowienia treningu w: {training_sessions.weights_dir(run_root)}")
        if segment_epochs is not None:
            if segment_epochs < 0:
                raise ValueError("Liczba epok w etapie nie może być ujemna.")
            session["segment_epochs"] = int(segment_epochs)
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError("Batch size musi być dodatni.")
            session["batch_size"] = int(batch_size)
        if device:
            session["device"] = str(device)
        self._check_training_device(str(session.get("device") or "auto"))
        resolved_device = self._resolve_training_device(str(session.get("device") or "auto"))
        self._report(
            progress_callback,
            "training",
            completed,
            total,
            f"Wznawianie treningu YOLO od epoki {completed + 1} z {total}.",
        )
        # Ultralytics takes the run arguments from the checkpoint; batch and device may be overridden.
        return self._run_training_segment(
            run_root,
            session,
            str(checkpoint),
            {"resume": True, "batch": int(session.get("batch_size") or 16), "device": resolved_device},
            progress_callback,
        )

    def list_resumable_yolo_trainings(self) -> list[dict[str, object]]:
        return training_sessions.list_resumable_sessions(self.model_trainings_root)

    def discard_yolo_training(self, session_dir: str | Path) -> None:
        """Give up a paused training: the resume checkpoint is deleted (it holds the optimizer state,
        about 3x the model size); the models, the dataset and the results stay on disk."""
        run_root = Path(session_dir)
        session = training_sessions.read_session(run_root)
        if session is None:
            raise ValueError(f"Nie znaleziono zapisanego treningu w: {run_root}")
        training_sessions.remove_resume_checkpoint(run_root)
        session["status"] = training_sessions.STATUS_ABANDONED
        session["resume_checkpoint"] = None
        session["updated_at"] = training_sessions.now_text()
        training_sessions.write_session(run_root, session)

    @staticmethod
    def release_training_memory() -> None:
        """Return the memory of a finished training run: collect reference cycles left by the
        trainer and give the cached CUDA blocks back to the driver. Call it from the main thread
        (collecting in a worker could run Tk ``__del__`` methods there)."""
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run_training_segment(
        self,
        run_root: Path,
        session: dict[str, object],
        weights: str,
        train_arguments: dict[str, object],
        progress_callback,
    ) -> YoloTrainingResult:
        total = int(session["total_epochs"])
        segment = int(session.get("segment_epochs") or 0)
        pause_after = training_sessions.segment_end(int(session.get("completed_epochs") or 0), total, segment)
        state = {"paused": False}

        def on_model_save(trainer) -> None:
            # Runs after each epoch's last.pt is written (with optimizer), before the loop checks ``stop``.
            done = int(trainer.epoch) + 1
            session["completed_epochs"] = done
            # ``trainer.stop`` already set: early stopping ended the training here, nothing to resume.
            if pause_after <= done < total and not trainer.stop:
                # When the loop stops, final_eval() strips the optimizer from last.pt: keep a full copy.
                resume_path = training_sessions.save_resume_checkpoint(trainer.last, run_root)
                session["resume_checkpoint"] = training_sessions.relative_to_session(resume_path, run_root)
                trainer.stop = True
                state["paused"] = True
            else:
                session["resume_checkpoint"] = training_sessions.relative_to_session(trainer.last, run_root)
            session["updated_at"] = training_sessions.now_text()
            training_sessions.write_session(run_root, session)

        model = YOLO(weights)
        self._attach_training_progress(model, "training", progress_callback, str(train_arguments.get("device") or ""))
        model.add_callback("on_model_save", on_model_save)
        session["status"] = training_sessions.STATUS_RUNNING
        session["updated_at"] = training_sessions.now_text()
        training_sessions.write_session(run_root, session)
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        try:
            model.train(**train_arguments)
            trained_weights = self._resolve_training_weights(model, run_root / training_sessions.TRAINING_RUN_NAME)
        except BaseException:
            # last.pt of the last finished epoch still holds the full state: the training stays resumable.
            session["status"] = training_sessions.STATUS_INTERRUPTED
            session["updated_at"] = training_sessions.now_text()
            training_sessions.write_session(run_root, session)
            raise
        finally:
            # The YOLO object holds the trainer (model, optimizer, data loaders); drop it now so
            # release_training_memory() can free RAM/VRAM before the next segment.
            model = None
            # Ultralytics hides the GPUs from the whole process for a CPU training
            # (CUDA_VISIBLE_DEVICES=""): restore them for later segments and models.
            if visible_devices is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices

        completed = int(session.get("completed_epochs") or 0)
        session["updated_at"] = training_sessions.now_text()
        if state["paused"]:
            session["status"] = training_sessions.STATUS_PAUSED
            session["intermediate_weights"] = str(trained_weights)
            training_sessions.write_session(run_root, session)
            self._report(
                progress_callback,
                "training",
                completed,
                total,
                f"Etap zakończony: {completed}/{total} epok. Model pośredni: {trained_weights}",
            )
            return YoloTrainingResult(trained_weights, run_root, completed, total, segment, finished=False)

        output_path = trained_weights
        output_model_path = session.get("output_model_path")
        if output_model_path:
            output_path = Path(str(output_model_path)).expanduser()
            if output_path.suffix.lower() != ".pt":
                output_path = output_path.with_suffix(".pt")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.resolve() != trained_weights.resolve():
                shutil.copy2(trained_weights, output_path)
            self._report(progress_callback, "training", total, total, f"Zapisano wytrenowany model: {output_path}")
        training_sessions.remove_resume_checkpoint(run_root)
        session["status"] = training_sessions.STATUS_FINISHED
        session["resume_checkpoint"] = None
        session["final_weights"] = str(output_path)
        training_sessions.write_session(run_root, session)
        return YoloTrainingResult(output_path, run_root, completed, total, segment, finished=True)

    def _check_training_device(self, device: str) -> None:
        if device == "0" and self._cuda_device_name() is None:
            raise ValueError("CUDA nie jest dostępna w bieżącym interpreterze PyTorch.")

    def _resolve_training_device(self, device: str) -> str:
        if device == "auto":
            return "0" if self._cuda_device_name() is not None else "cpu"
        return device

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
        current_paths = {str(Path(image.file_path).resolve()) for image in images}
        self._clip_embedding_cache = {
            path: cached
            for path, cached in self._clip_embedding_cache.items()
            if path in current_paths
        }
        embeddings_by_index: list[object | None] = [None] * len(images)
        uncached_indexes: list[int] = []
        for index, image in enumerate(images):
            image_path = Path(image.file_path)
            cache_key = str(image_path.resolve())
            file_stat = image_path.stat()
            signature = (file_stat.st_size, file_stat.st_mtime_ns)
            cached = self._clip_embedding_cache.get(cache_key)
            if cached is not None and cached[0] == signature:
                embeddings_by_index[index] = cached[1]
            else:
                uncached_indexes.append(index)

        cached_count = len(images) - len(uncached_indexes)
        batch_size = 32 if device == "cuda" else 8
        started_at = time.perf_counter()
        if progress_callback is not None and cached_count:
            progress_callback(
                "embeddings",
                cached_count,
                len(images),
                f"Wczytano {cached_count}/{len(images)} embeddingów z cache.",
            )
        with torch.inference_mode():
            for start in range(0, len(uncached_indexes), batch_size):
                batch_indexes = uncached_indexes[start : start + batch_size]
                batch_records = [images[index] for index in batch_indexes]
                tensors = []
                for image in batch_records:
                    raise_if_cancelled()
                    with Image.open(image.file_path) as source:
                        tensors.append(preprocess(source.convert("RGB")))
                batch = torch.stack(tensors).to(device)
                embeddings = model.encode_image(batch)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                cpu_embeddings = embeddings.cpu()
                for image_index, embedding in zip(batch_indexes, cpu_embeddings):
                    image_path = Path(images[image_index].file_path)
                    cache_key = str(image_path.resolve())
                    file_stat = image_path.stat()
                    signature = (file_stat.st_size, file_stat.st_mtime_ns)
                    embeddings_by_index[image_index] = embedding
                    self._clip_embedding_cache[cache_key] = (signature, embedding)
                raise_if_cancelled()
                if progress_callback is not None:
                    generated = min(start + len(batch_records), len(uncached_indexes))
                    completed = cached_count + generated
                    elapsed = max(1e-6, time.perf_counter() - started_at)
                    rate = generated / elapsed
                    eta = (len(uncached_indexes) - generated) / rate if rate > 0 else 0.0
                    progress_callback(
                        "embeddings",
                        completed,
                        len(images),
                        f"Batch {start // batch_size + 1}/{math.ceil(len(uncached_indexes) / batch_size)} | "
                        f"{rate:.2f} obrazu/s | ETA {eta:.0f} s | {Path(batch_records[-1].file_path).name}",
                    )

        all_embeddings = torch.stack([embedding for embedding in embeddings_by_index if embedding is not None])
        comparison_embeddings = all_embeddings.to(device)
        matrix_memory_budget = 256 * 1024 * 1024 if device == "cuda" else 64 * 1024 * 1024
        bytes_per_similarity = comparison_embeddings.element_size()
        memory_limited_block_size = matrix_memory_budget // max(1, len(images) * bytes_per_similarity)
        comparison_block_size = max(32, min(2048 if device == "cuda" else 512, memory_limited_block_size))
        parents = list(range(len(images)))
        closest_similarities = [-1.0] * len(images)

        def find(index: int) -> int:
            while parents[index] != index:
                parents[index] = parents[parents[index]]
                index = parents[index]
            return index

        def union(first: int, second: int) -> None:
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parents[second_root] = first_root

        if progress_callback is not None:
            progress_callback("similarities", 0, len(images), "Wektorowe porównywanie embeddingów obrazów...")
        comparison_started_at = time.perf_counter()
        for start in range(0, len(images), comparison_block_size):
            raise_if_cancelled()
            stop = min(start + comparison_block_size, len(images))
            similarity_block = comparison_embeddings[start:stop] @ comparison_embeddings.T
            row_indexes = torch.arange(start, stop, device=similarity_block.device).unsqueeze(1)
            column_indexes = torch.arange(len(images), device=similarity_block.device).unsqueeze(0)
            matching_pairs = torch.nonzero(
                (similarity_block >= similarity_threshold) & (column_indexes > row_indexes),
                as_tuple=False,
            )
            if matching_pairs.numel():
                pair_similarities = similarity_block[matching_pairs[:, 0], matching_pairs[:, 1]]
                matching_pairs = matching_pairs.cpu()
                pair_similarities = pair_similarities.cpu()
                for pair, pair_similarity in zip(matching_pairs.tolist(), pair_similarities.tolist()):
                    first = start + int(pair[0])
                    second = int(pair[1])
                    similarity = float(pair_similarity)
                    union(first, second)
                    closest_similarities[first] = max(closest_similarities[first], similarity)
                    closest_similarities[second] = max(closest_similarities[second], similarity)
            del similarity_block, matching_pairs
            if progress_callback is not None:
                elapsed = max(1e-6, time.perf_counter() - comparison_started_at)
                rate = stop / elapsed
                eta = (len(images) - stop) / rate if rate > 0 else 0.0
                progress_callback(
                    "similarities",
                    stop,
                    len(images),
                    f"Porównano {stop}/{len(images)} embeddingów | "
                    f"{rate:.1f} obrazu/s | ETA {eta:.0f} s",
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
                group.append(
                    {
                        "image_id": images[index].id,
                        "path": images[index].file_path,
                        "similarity": closest_similarities[index],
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
        return sorted(groups, key=len, reverse=True)

    def find_overlapping_annotations(self, task_id: int) -> list[dict[str, object]]:
        results: list[dict[str, object]] = []
        images = self.repository.list_images(task_id)
        for image_index, image in enumerate(images, start=1):
            progress.report(image_index, len(images), details=Path(image.file_path).name)
            annotations = self.repository.list_annotations(image.id)
            conflicts: list[dict[str, object]] = []
            for first_index, first in enumerate(annotations):
                first_shape = self._annotation_shape(first.annotation_definition, first.label_type)
                if first_shape is None:
                    continue
                for second in annotations[first_index + 1 :]:
                    second_shape = self._annotation_shape(second.annotation_definition, second.label_type)
                    if second_shape is None or not self._shapes_overlap(first_shape, second_shape):
                        continue
                    conflicts.append(
                        {
                            "first_annotation_id": first.id,
                            "first_label": first.label_name,
                            "second_annotation_id": second.id,
                            "second_label": second.label_name,
                        }
                    )
            if conflicts:
                results.append(
                    {
                        "image_id": image.id,
                        "path": image.file_path,
                        "annotations": annotations,
                        "conflicts": conflicts,
                        "redundant_annotation_ids": self._redundant_overlapping_annotation_ids(annotations),
                    }
                )
        return results

    def remove_overlapping_annotations(self, task_id: int, image_ids: list[int] | None = None) -> dict[str, int]:
        """Delete overlapping labels so that of every group of overlapping labels one is left.

        The overlaps are checked again on the current annotations (not on an earlier search result).
        ``image_ids=None`` covers every image of the task. Returns the number of deleted labels
        and of images they were deleted from.
        """
        wanted = None if image_ids is None else {int(image_id) for image_id in image_ids}
        redundant_ids: list[int] = []
        image_count = 0
        images = [image for image in self.repository.list_images(task_id) if wanted is None or image.id in wanted]
        # Steps: checking the images again (most of the bar), deleting the labels.
        with progress.span(0.0, 0.8):
            for image_index, image in enumerate(images, start=1):
                progress.report(image_index, len(images), details=Path(image.file_path).name)
                image_redundant_ids = self._redundant_overlapping_annotation_ids(self.repository.list_annotations(image.id))
                if image_redundant_ids:
                    redundant_ids.extend(image_redundant_ids)
                    image_count += 1
        with progress.span(0.8, 1.0):
            deleted = self.repository.delete_annotations(redundant_ids)
        return {"deleted": deleted, "images": image_count}

    @classmethod
    def _redundant_overlapping_annotation_ids(cls, annotations) -> list[int]:
        """Labels to delete so that no two labels of an image overlap.

        Labels are taken from the oldest (first added) one: a label is kept when it overlaps none
        of the labels kept so far, otherwise it is redundant. Of every group of overlapping labels
        the oldest one stays; labels overlapping nothing are never touched.
        """
        kept_shapes = []
        redundant: list[int] = []
        for annotation in sorted(annotations, key=lambda item: int(item.id)):
            shape = cls._annotation_shape(annotation.annotation_definition, annotation.label_type)
            if shape is None:
                continue
            if any(cls._shapes_overlap(shape, kept_shape) for kept_shape in kept_shapes):
                redundant.append(int(annotation.id))
            else:
                kept_shapes.append(shape)
        return redundant

    @staticmethod
    def _annotation_shape(definition, fallback_label_type: str):
        if not isinstance(definition, dict):
            return None
        raw_points = definition.get("points", [])
        if not isinstance(raw_points, list):
            return None
        points: list[tuple[float, float]] = []
        for point in raw_points:
            if not isinstance(point, dict) or "x" not in point or "y" not in point:
                continue
            try:
                points.append((float(point["x"]), float(point["y"])))
            except (TypeError, ValueError):
                continue
        if not points:
            return None

        shape_type = str(definition.get("type") or fallback_label_type)
        if shape_type == "Bounding box" and len(points) >= 2:
            left, right = sorted((points[0][0], points[1][0]))
            top, bottom = sorted((points[0][1], points[1][1]))
            return "area", [(left, top), (right, top), (right, bottom), (left, bottom)]
        if shape_type in {"Polygon", "Segmentacja (maska)"} and len(points) >= 3:
            return "area", points
        if shape_type in {"Polyline", "Skeleton"} and len(points) >= 2:
            return "line", points
        return "point", points

    @classmethod
    def _shapes_overlap(cls, first, second) -> bool:
        first_kind, first_points = first
        second_kind, second_points = second
        if first_kind == "area" and second_kind == "area":
            return cls._areas_overlap(first_points, second_points)
        if first_kind == "area":
            return cls._area_intersects_geometry(first_points, second_kind, second_points)
        if second_kind == "area":
            return cls._area_intersects_geometry(second_points, first_kind, first_points)
        if first_kind == "point" and second_kind == "point":
            return any(cls._points_equal(a, b) for a in first_points for b in second_points)
        if first_kind == "point":
            return any(cls._point_on_polyline(point, second_points) for point in first_points)
        if second_kind == "point":
            return any(cls._point_on_polyline(point, first_points) for point in second_points)
        return cls._polylines_intersect(first_points, second_points)

    @classmethod
    def _areas_overlap(cls, first: list[tuple[float, float]], second: list[tuple[float, float]]) -> bool:
        if not cls._bounds_overlap(first, second):
            return False
        if any(cls._point_strictly_inside_polygon(point, second) for point in first):
            return True
        if any(cls._point_strictly_inside_polygon(point, first) for point in second):
            return True
        if any(
            cls._segments_properly_intersect(first_start, first_end, second_start, second_end)
            for first_start, first_end in cls._segments(first, closed=True)
            for second_start, second_end in cls._segments(second, closed=True)
        ):
            return True
        # Areas whose edges only touch or run along each other (identical boxes, boxes of the same
        # height shifted sideways) have no crossing edge and no corner strictly inside the other
        # area, so their common area is measured instead.
        return cls._intersection_area(first, second) > 1e-12

    @staticmethod
    def _bounds_overlap(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> bool:
        """Whether the bounding rectangles of two areas share a positive area."""
        epsilon = 1e-9
        overlap_width = min(max(x for x, _ in first), max(x for x, _ in second)) - max(
            min(x for x, _ in first), min(x for x, _ in second)
        )
        overlap_height = min(max(y for _, y in first), max(y for _, y in second)) - max(
            min(y for _, y in first), min(y for _, y in second)
        )
        return overlap_width > epsilon and overlap_height > epsilon

    @staticmethod
    def _signed_area(polygon: list[tuple[float, float]]) -> float:
        return 0.5 * sum(
            start[0] * end[1] - end[0] * start[1]
            for start, end in zip(polygon, polygon[1:] + polygon[:1])
        )

    @classmethod
    def _intersection_area(cls, first: list[tuple[float, float]], second: list[tuple[float, float]]) -> float:
        """Common area of two simple polygons: ``first`` clipped by convex pieces of ``second``."""
        pieces = [second] if cls._is_convex(second) else cls._triangulate(second)
        return sum(abs(cls._signed_area(cls._clip_polygon(first, piece))) for piece in pieces)

    @classmethod
    def _is_convex(cls, polygon: list[tuple[float, float]]) -> bool:
        turns = [
            cls._cross(previous, current, following)
            for previous, current, following in zip(polygon[-1:] + polygon[:-1], polygon, polygon[1:] + polygon[:1])
        ]
        return all(turn >= -1e-12 for turn in turns) or all(turn <= 1e-12 for turn in turns)

    @classmethod
    def _clip_polygon(cls, subject: list[tuple[float, float]], clip: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Sutherland-Hodgman clipping by a convex polygon (the area of the result is exact for any simple subject)."""
        orientation = 1.0 if cls._signed_area(clip) >= 0 else -1.0
        output = list(subject)
        for edge_start, edge_end in cls._segments(clip, closed=True):
            if not output:
                break
            input_points, output = output, []
            previous = input_points[-1]
            previous_side = cls._cross(edge_start, edge_end, previous) * orientation
            for current in input_points:
                current_side = cls._cross(edge_start, edge_end, current) * orientation
                if (current_side >= 0) != (previous_side >= 0):
                    ratio = previous_side / (previous_side - current_side)
                    output.append(
                        (
                            previous[0] + ratio * (current[0] - previous[0]),
                            previous[1] + ratio * (current[1] - previous[1]),
                        )
                    )
                if current_side >= 0:
                    output.append(current)
                previous, previous_side = current, current_side
        return output

    @classmethod
    def _triangulate(cls, polygon: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
        """Ear clipping of a simple polygon; a self-intersecting polygon gives the triangles found so far."""
        points = [point for index, point in enumerate(polygon) if not cls._points_equal(point, polygon[index - 1])]
        if len(points) < 3:
            return []
        orientation = 1.0 if cls._signed_area(points) >= 0 else -1.0
        remaining = list(points)
        triangles: list[list[tuple[float, float]]] = []
        while len(remaining) > 3:
            for index, current in enumerate(remaining):
                previous = remaining[index - 1]
                following = remaining[(index + 1) % len(remaining)]
                turn = cls._cross(previous, current, following) * orientation
                if abs(turn) <= 1e-15:
                    # A vertex on a straight edge (or a zero-width spike) adds no area.
                    remaining.pop(index)
                    break
                if turn < 0:
                    continue
                corners = (previous, current, following)
                if any(
                    not any(cls._points_equal(point, corner) for corner in corners)
                    and all(
                        cls._cross(start, end, point) * orientation >= 0
                        for start, end in ((previous, current), (current, following), (following, previous))
                    )
                    for point in remaining
                ):
                    continue
                triangles.append([previous, current, following])
                remaining.pop(index)
                break
            else:
                return triangles
        if abs(cls._signed_area(remaining)) > 1e-15:
            triangles.append(remaining)
        return triangles

    @classmethod
    def _area_intersects_geometry(cls, area, geometry_kind: str, geometry) -> bool:
        if any(cls._point_strictly_inside_polygon(point, area) for point in geometry):
            return True
        if geometry_kind == "point":
            return False
        return any(
            cls._segments_intersect(line_start, line_end, edge_start, edge_end)
            for line_start, line_end in cls._segments(geometry)
            for edge_start, edge_end in cls._segments(area, closed=True)
        )

    @staticmethod
    def _segments(points: list[tuple[float, float]], closed: bool = False):
        pairs = list(zip(points, points[1:]))
        if closed and len(points) >= 3:
            pairs.append((points[-1], points[0]))
        return pairs

    @staticmethod
    def _cross(start, end, point) -> float:
        return (end[0] - start[0]) * (point[1] - start[1]) - (end[1] - start[1]) * (point[0] - start[0])

    @classmethod
    def _segments_properly_intersect(cls, first_start, first_end, second_start, second_end) -> bool:
        epsilon = 1e-9
        first_a = cls._cross(first_start, first_end, second_start)
        first_b = cls._cross(first_start, first_end, second_end)
        second_a = cls._cross(second_start, second_end, first_start)
        second_b = cls._cross(second_start, second_end, first_end)
        return first_a * first_b < -epsilon and second_a * second_b < -epsilon

    @classmethod
    def _segments_intersect(cls, first_start, first_end, second_start, second_end) -> bool:
        if cls._segments_properly_intersect(first_start, first_end, second_start, second_end):
            return True
        return any(
            abs(cls._cross(segment_start, segment_end, point)) <= 1e-9
            and min(segment_start[0], segment_end[0]) - 1e-9 <= point[0] <= max(segment_start[0], segment_end[0]) + 1e-9
            and min(segment_start[1], segment_end[1]) - 1e-9 <= point[1] <= max(segment_start[1], segment_end[1]) + 1e-9
            for segment_start, segment_end, point in (
                (first_start, first_end, second_start),
                (first_start, first_end, second_end),
                (second_start, second_end, first_start),
                (second_start, second_end, first_end),
            )
        )

    @classmethod
    def _point_on_polyline(cls, point, polyline) -> bool:
        return any(cls._segments_intersect(point, point, start, end) for start, end in cls._segments(polyline))

    @staticmethod
    def _points_equal(first, second) -> bool:
        return abs(first[0] - second[0]) <= 1e-9 and abs(first[1] - second[1]) <= 1e-9

    @classmethod
    def _point_strictly_inside_polygon(cls, point, polygon) -> bool:
        if any(cls._segments_intersect(point, point, start, end) for start, end in cls._segments(polygon, closed=True)):
            return False
        inside = False
        previous = polygon[-1]
        for current in polygon:
            if (current[1] > point[1]) != (previous[1] > point[1]):
                cross_x = (previous[0] - current[0]) * (point[1] - current[1]) / (previous[1] - current[1]) + current[0]
                if point[0] < cross_x:
                    inside = not inside
            previous = current
        return inside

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

        run_root = self.runs_root / f"{self._safe_name(task.name)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        dataset_root = run_root / "dataset"
        image_dir = dataset_root / "images"
        label_dir = dataset_root / "labels"
        image_dir.mkdir(parents=True, exist_ok=False)
        label_dir.mkdir(parents=True, exist_ok=True)
        eligible_labels = [label for label in labels if label.label_type in eligible_types]
        class_by_label_id = {label.id: index for index, label in enumerate(eligible_labels)}
        class_by_label_key = {
            (label.name, label.label_type): index
            for index, label in enumerate(eligible_labels)
        }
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
            lines = self._build_yolo_lines(
                annotations,
                class_by_label_id,
                mode,
                max_keypoints,
                class_by_label_key,
            )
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
        ranked_scores = [item for item in final_scores if int(item.get("annotation_count", 0)) > 0]
        mean_error = sum(float(item["error"]) for item in ranked_scores) / max(1, len(ranked_scores))
        for item in ranked_scores:
            item["relative_error"] = float(item["error"]) / mean_error if mean_error > 1e-12 else 0.0
            item["mean_error"] = mean_error
            item["excluded_from_stage_two"] = int(item["image_id"]) in rejected_ids
            item["run_path"] = str(run_root)
        sorted_scores = sorted(ranked_scores, key=lambda item: float(item["error"]), reverse=True)
        del final_model, stage_two_model, stage_one_model
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return sorted_scores

    @staticmethod
    def _cuda_device_name() -> str | None:
        """Name of CUDA device 0, ``None`` when it cannot be used (also when an earlier CPU
        training hid the GPUs from this process before CUDA was initialized)."""
        if torch is None or not torch.cuda.is_available():
            return None
        try:
            return torch.cuda.get_device_name(0)
        except (AssertionError, RuntimeError):
            return None

    def get_compute_device_info(self) -> tuple[bool, str]:
        cuda_name = self._cuda_device_name()
        return cuda_name is not None, cuda_name or ""

    def describe_compute_device(self, device: str) -> str:
        cuda_name = self._cuda_device_name()
        if device == "0":
            return f"CUDA 0 - {cuda_name or 'nieznane GPU'}"
        if device == "cpu":
            return "CPU"
        if device == "auto":
            return f"Auto (CUDA 0 - {cuda_name})" if cuda_name else "Auto (CPU)"
        return device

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

        def collect_validation_metrics(trainer) -> dict[str, float]:
            selected: dict[str, float] = {}

            def collect_from_mapping(mapping) -> None:
                if not isinstance(mapping, dict):
                    return
                for raw_name, raw_value in mapping.items():
                    key = str(raw_name)
                    key_lower = key.lower()
                    if key_lower == "fitness" or key_lower.startswith("lr") or key_lower.startswith("speed"):
                        continue
                    if not (key_lower.startswith("metrics/") or key_lower.startswith("val/")):
                        continue
                    try:
                        value = float(raw_value)
                    except (TypeError, ValueError):
                        continue
                    selected.setdefault(key, value)

            collect_from_mapping(getattr(trainer, "metrics", None))
            validator = getattr(trainer, "validator", None)
            collect_from_mapping(getattr(getattr(validator, "metrics", None), "results_dict", None))
            return selected

        def format_validation_metrics(metrics: dict[str, float]) -> str:
            preferred_order = [
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
                "metrics/precision(P)",
                "metrics/recall(P)",
                "metrics/mAP50(P)",
                "metrics/mAP50-95(P)",
                "val/box_loss",
                "val/cls_loss",
                "val/dfl_loss",
                "val/seg_loss",
                "val/pose_loss",
                "val/kobj_loss",
            ]
            metric_items: list[tuple[str, float]] = []
            for key in preferred_order:
                if key in metrics:
                    metric_items.append((key, metrics[key]))
            for key in sorted(metrics):
                if key not in preferred_order:
                    metric_items.append((key, metrics[key]))
            if not metric_items:
                return ""
            formatted = " | ".join(f"{name}: {value:.4f}" for name, value in metric_items)
            return f"walidacja -> {formatted}"

        def on_train_start(trainer) -> None:
            self._report(
                progress_callback,
                phase,
                int(getattr(trainer, "start_epoch", 0) or 0),
                int(trainer.epochs),
                f"Urządzenie: {self.describe_compute_device(device)} | obrazy: {len(trainer.train_loader.dataset)}",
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
            validation_text = format_validation_metrics(collect_validation_metrics(trainer))
            elapsed = float(getattr(trainer, "epoch_time", 0.0) or 0.0)
            parts = [part for part in [metrics_text, validation_text] if part]
            if parts:
                text = f"{' | '.join(parts)} | czas epoki: {elapsed:.1f} s"
            else:
                text = f"Czas epoki: {elapsed:.1f} s"
            self._report(progress_callback, phase, int(trainer.epoch) + 1, int(trainer.epochs), text)

        # Within an epoch the bar follows the batches; these reports carry no text (``None``),
        # so the training log gets one line per epoch, not one per batch.
        batch_state = {"done": 0, "count": 1, "last_report": 0.0}

        def on_train_epoch_start(trainer) -> None:
            batch_state["done"] = 0
            try:
                batch_state["count"] = max(1, len(trainer.train_loader))
            except TypeError:
                batch_state["count"] = 1

        def on_train_batch_end(trainer) -> None:
            batch_state["done"] += 1
            now = time.monotonic()
            if now - float(batch_state["last_report"]) < 0.25:
                return
            batch_state["last_report"] = now
            epoch_fraction = min(1.0, batch_state["done"] / batch_state["count"])
            self._report(progress_callback, phase, int(trainer.epoch) + epoch_fraction, int(trainer.epochs), None)

        model.add_callback("on_train_start", on_train_start)
        model.add_callback("on_train_epoch_start", on_train_epoch_start)
        model.add_callback("on_train_batch_end", on_train_batch_end)
        model.add_callback("on_fit_epoch_end", on_train_epoch_end)

    def _find_task_and_project(self, task_id: int):
        task = self.repository.get_task(task_id)
        project = self.repository.get_project(task.project_id) if task is not None else None
        if task is None or project is None:
            raise ValueError("Nie znaleziono taska.")
        return task, project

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

    def _build_yolo_lines(
        self,
        annotations,
        class_by_label_id,
        mode: str,
        max_keypoints: int,
        class_by_label_key=None,
    ) -> list[str]:
        lines: list[str] = []
        for annotation in annotations:
            class_id = class_by_label_id.get(annotation.label_template_id)
            if class_id is None and class_by_label_key is not None:
                class_id = class_by_label_key.get((annotation.label_name, annotation.label_type))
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
                    "annotation_count": len(sample["annotations"]),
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

    @staticmethod
    def _safe_name(value: str) -> str:
        """Make a task/project name usable as a folder name (no path separators or reserved characters)."""
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value)).strip(" ._")
        return cleaned[:80] or "run"

    def _report(self, callback, phase: str, completed: float, total: int, text: str | None) -> None:
        """``text=None`` only moves the progress bar (e.g. batches within an epoch) without a log line."""
        if callback is not None:
            callback(phase, completed, total, text)