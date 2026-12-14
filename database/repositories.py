from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path

from database.sqlite_db import DatabaseManager
from model import progress
from model.entities import (
    AnnotationRecord,
    ImageRecord,
    LabelTemplate,
    ProjectDetails,
    ProjectSummary,
    SessionState,
    TaskSummary,
)


class AppRepository:
    def __init__(self, database: DatabaseManager) -> None:
        self.database = database

    def _now(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def list_projects(self) -> list[ProjectSummary]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    p.id,
                    p.name,
                    p.project_type,
                    p.storage_path,
                    p.updated_at,
                    (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id) AS task_count,
                    (
                        SELECT COUNT(*)
                        FROM images i
                        JOIN tasks t ON t.id = i.task_id
                        WHERE t.project_id = p.id AND i.is_deleted = 0
                    ) AS image_count,
                    (
                        SELECT COUNT(*)
                        FROM annotations a
                        JOIN images i ON i.id = a.image_id
                        JOIN tasks t ON t.id = i.task_id
                        WHERE t.project_id = p.id AND i.is_deleted = 0
                    ) AS annotation_count,
                    (
                        SELECT i.file_path
                        FROM images i
                        JOIN tasks t ON t.id = i.task_id
                        WHERE t.project_id = p.id AND i.is_deleted = 0
                        ORDER BY t.id, i.sort_index
                        LIMIT 1
                    ) AS preview_image_path
                FROM projects p
                ORDER BY p.updated_at DESC, p.name COLLATE NOCASE
                """
            ).fetchall()

        return [
            ProjectSummary(
                id=row["id"],
                name=row["name"],
                project_type=row["project_type"],
                task_count=row["task_count"],
                image_count=row["image_count"],
                annotation_count=row["annotation_count"],
                updated_at=row["updated_at"],
                preview_image_path=row["preview_image_path"],
                storage_path=row["storage_path"],
            )
            for row in rows
        ]

    def create_project(
        self,
        name: str,
        project_type: str,
        labels: list[LabelTemplate],
        storage_path: str | None,
    ) -> int:
        timestamp = self._now()
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO projects(name, project_type, storage_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (name, project_type, storage_path, timestamp, timestamp),
            )
            project_id = int(cursor.lastrowid)

            for label in labels:
                connection.execute(
                    """
                    INSERT INTO label_templates(project_id, name, label_type, preview_image_path, preview_definition_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        label.name,
                        label.label_type,
                        label.preview_image_path,
                        json.dumps(label.preview_definition, ensure_ascii=False) if label.preview_definition is not None else None,
                        timestamp,
                    ),
                )
        return project_id

    def get_project(self, project_id: int) -> ProjectDetails | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, name, project_type, storage_path, created_at, updated_at
                FROM projects
                WHERE id = ?
                """,
                (project_id,),
            ).fetchone()
            if row is None:
                return None

        return ProjectDetails(
            id=row["id"],
            name=row["name"],
            project_type=row["project_type"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            storage_path=row["storage_path"],
        )

    def list_label_templates(self, project_id: int) -> list[LabelTemplate]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, name, label_type, preview_image_path, preview_definition_json
                FROM label_templates
                WHERE project_id = ?
                ORDER BY name COLLATE NOCASE
                """,
                (project_id,),
            ).fetchall()

        return [
            LabelTemplate(
                id=row["id"],
                name=row["name"],
                label_type=row["label_type"],
                preview_image_path=row["preview_image_path"],
                preview_definition=json.loads(row["preview_definition_json"]) if row["preview_definition_json"] else None,
            )
            for row in rows
        ]

    def get_label_template(self, label_template_id: int) -> LabelTemplate | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, name, label_type, preview_image_path, preview_definition_json
                FROM label_templates
                WHERE id = ?
                """,
                (label_template_id,),
            ).fetchone()
        if row is None:
            return None
        return LabelTemplate(
            id=row["id"],
            name=row["name"],
            label_type=row["label_type"],
            preview_image_path=row["preview_image_path"],
            preview_definition=json.loads(row["preview_definition_json"]) if row["preview_definition_json"] else None,
        )

    def count_annotations_for_labels(self, label_template_ids: list[int]) -> int:
        if not label_template_ids:
            return 0
        placeholders = ", ".join("?" for _ in label_template_ids)
        with self.database.connect() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS annotation_count FROM annotations WHERE label_template_id IN ({placeholders})",
                tuple(label_template_ids),
            ).fetchone()
        return int(row["annotation_count"])

    def count_label_usage(self, project_id: int, task_id: int | None = None) -> dict[int, tuple[int, int]]:
        """(annotation count, image count) per label template of a project, or of one of its tasks.

        Images removed from a task are not counted, as everywhere else in the interface.
        """
        query = """
            SELECT
                a.label_template_id AS label_id,
                COUNT(*) AS annotation_count,
                COUNT(DISTINCT a.image_id) AS image_count
            FROM annotations a
            JOIN images i ON i.id = a.image_id
            JOIN tasks t ON t.id = i.task_id
            WHERE t.project_id = ? AND i.is_deleted = 0 AND a.label_template_id IS NOT NULL
        """
        parameters: list[int] = [project_id]
        if task_id is not None:
            query += " AND t.id = ?"
            parameters.append(task_id)
        query += " GROUP BY a.label_template_id"
        with self.database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return {int(row["label_id"]): (int(row["annotation_count"]), int(row["image_count"])) for row in rows}

    @staticmethod
    def _label_scope_condition(label_id: int, task_id: int | None) -> tuple[str, tuple[int, ...]]:
        """WHERE condition (on the annotations table) for the annotations of a label in the whole
        project (task_id None) or in one task."""
        if task_id is None:
            return "label_template_id = ?", (label_id,)
        return "label_template_id = ? AND image_id IN (SELECT id FROM images WHERE task_id = ?)", (label_id, task_id)

    def _prepare_label_scope_change(
        self,
        connection,
        project_id: int,
        label_id: int,
        task_id: int | None,
    ) -> tuple[str, tuple[int, ...], int, list[int]]:
        """Condition of the annotations in scope, their count (images removed from a task skipped)
        and the tasks they belong to."""
        label_row = connection.execute(
            "SELECT id FROM label_templates WHERE id = ? AND project_id = ?",
            (label_id, project_id),
        ).fetchone()
        if label_row is None:
            raise ValueError("Nie znaleziono etykiety w projekcie.")
        if task_id is not None:
            task_row = connection.execute(
                "SELECT id FROM tasks WHERE id = ? AND project_id = ?",
                (task_id, project_id),
            ).fetchone()
            if task_row is None:
                raise ValueError("Nie znaleziono taska w projekcie.")
        condition, parameters = self._label_scope_condition(label_id, task_id)
        visible_row = connection.execute(
            f"""
            SELECT COUNT(*) AS annotation_count
            FROM annotations
            WHERE {condition} AND image_id IN (SELECT id FROM images WHERE is_deleted = 0)
            """,
            parameters,
        ).fetchone()
        task_rows = connection.execute(
            f"SELECT DISTINCT task_id FROM images WHERE id IN (SELECT image_id FROM annotations WHERE {condition})",
            parameters,
        ).fetchall()
        return condition, parameters, int(visible_row["annotation_count"]), [int(row["task_id"]) for row in task_rows]

    def _touch_label_change(self, connection, project_id: int, task_ids: list[int]) -> None:
        timestamp = self._now()
        for task_id in task_ids:
            connection.execute("UPDATE tasks SET updated_at = ? WHERE id = ?", (timestamp, task_id))
        connection.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (timestamp, project_id))

    def rename_label_template(self, project_id: int, label_id: int, new_name: str) -> int:
        """Rename a label of the project together with all its annotations; returns their count."""
        with self.database.connect() as connection:
            condition, parameters, annotation_count, task_ids = self._prepare_label_scope_change(
                connection, project_id, label_id, None
            )
            connection.execute(
                "UPDATE label_templates SET name = ? WHERE id = ? AND project_id = ?",
                (new_name, label_id, project_id),
            )
            connection.execute(f"UPDATE annotations SET label_name = ? WHERE {condition}", (new_name, *parameters))
            self._touch_label_change(connection, project_id, task_ids)
        return annotation_count

    def reassign_label_annotations(
        self,
        project_id: int,
        source_label_id: int,
        target_label_id: int | None = None,
        task_id: int | None = None,
        new_target: LabelTemplate | None = None,
        delete_source: bool = False,
    ) -> int:
        """Move the annotations of a label (in the whole project or in one task) to another label:
        an existing one (target_label_id) or one created here (new_target), in one transaction.
        delete_source also removes the source label. Returns the number of moved annotations."""
        if (target_label_id is None) == (new_target is None):
            raise ValueError("Podaj dokładnie jedną etykietę docelową.")
        with self.database.connect() as connection:
            condition, parameters, annotation_count, task_ids = self._prepare_label_scope_change(
                connection, project_id, source_label_id, task_id
            )
            if new_target is not None:
                cursor = connection.execute(
                    """
                    INSERT INTO label_templates(
                        project_id, name, label_type, preview_image_path, preview_definition_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        new_target.name,
                        new_target.label_type,
                        new_target.preview_image_path,
                        json.dumps(new_target.preview_definition, ensure_ascii=False)
                        if new_target.preview_definition is not None
                        else None,
                        self._now(),
                    ),
                )
                target_label_id = int(cursor.lastrowid)
            target_row = connection.execute(
                "SELECT id, name, label_type FROM label_templates WHERE id = ? AND project_id = ?",
                (target_label_id, project_id),
            ).fetchone()
            if target_row is None:
                raise ValueError("Nie znaleziono etykiety docelowej w projekcie.")
            if int(target_row["id"]) == int(source_label_id):
                raise ValueError("Etykieta docelowa musi być inna niż źródłowa.")

            image_rows = connection.execute(
                f"SELECT DISTINCT image_id FROM annotations WHERE {condition}",
                parameters,
            ).fetchall()
            connection.execute(
                f"UPDATE annotations SET label_template_id = ?, label_name = ?, label_type = ? WHERE {condition}",
                (target_row["id"], target_row["name"], target_row["label_type"], *parameters),
            )
            if target_row["label_type"] == "Klasyfikacja":
                # An image holds a class once: merging two classes must not leave it twice.
                image_ids = [int(row["image_id"]) for row in image_rows]
                for start in range(0, len(image_ids), 500):
                    chunk = image_ids[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    connection.execute(
                        f"""
                        DELETE FROM annotations
                        WHERE label_template_id = ? AND image_id IN ({placeholders})
                          AND id NOT IN (
                              SELECT MIN(id) FROM annotations
                              WHERE label_template_id = ? AND image_id IN ({placeholders})
                              GROUP BY image_id
                          )
                        """,
                        (target_row["id"], *chunk, target_row["id"], *chunk),
                    )
            if delete_source:
                connection.execute(
                    "DELETE FROM label_templates WHERE id = ? AND project_id = ?",
                    (source_label_id, project_id),
                )
            self._touch_label_change(connection, project_id, task_ids)
        return annotation_count

    def delete_label_annotations(
        self,
        project_id: int,
        label_id: int,
        task_id: int | None = None,
        delete_template: bool = False,
    ) -> int:
        """Delete the annotations of a label in the whole project or in one task (delete_template
        also removes the label itself). Returns the number of deleted annotations."""
        with self.database.connect() as connection:
            condition, parameters, annotation_count, task_ids = self._prepare_label_scope_change(
                connection, project_id, label_id, task_id
            )
            connection.execute(f"DELETE FROM annotations WHERE {condition}", parameters)
            if delete_template:
                connection.execute(
                    "DELETE FROM label_templates WHERE id = ? AND project_id = ?",
                    (label_id, project_id),
                )
            self._touch_label_change(connection, project_id, task_ids)
        return annotation_count

    def update_project(
        self,
        project_id: int,
        name: str,
        labels: list[LabelTemplate],
        removed_label_ids: list[int],
        reset_annotation_label_ids: list[int],
    ) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            project_row = connection.execute(
                "SELECT id FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
            if project_row is None:
                raise ValueError("Nie znaleziono projektu.")

            annotation_label_ids = sorted(set(removed_label_ids) | set(reset_annotation_label_ids))
            if annotation_label_ids:
                placeholders = ", ".join("?" for _ in annotation_label_ids)
                connection.execute(
                    f"DELETE FROM annotations WHERE label_template_id IN ({placeholders})",
                    tuple(annotation_label_ids),
                )

            if removed_label_ids:
                placeholders = ", ".join("?" for _ in removed_label_ids)
                connection.execute(
                    f"DELETE FROM label_templates WHERE project_id = ? AND id IN ({placeholders})",
                    (project_id, *removed_label_ids),
                )

            for label_index, label in enumerate(labels):
                progress.report(label_index, len(labels), details=label.name)
                preview_definition_json = (
                    json.dumps(label.preview_definition, ensure_ascii=False)
                    if label.preview_definition is not None
                    else None
                )
                if label.id is None:
                    connection.execute(
                        """
                        INSERT INTO label_templates(
                            project_id, name, label_type, preview_image_path, preview_definition_json, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            project_id,
                            label.name,
                            label.label_type,
                            label.preview_image_path,
                            preview_definition_json,
                            timestamp,
                        ),
                    )
                    continue
                connection.execute(
                    """
                    UPDATE label_templates
                    SET name = ?, label_type = ?, preview_image_path = ?, preview_definition_json = ?
                    WHERE id = ? AND project_id = ?
                    """,
                    (
                        label.name,
                        label.label_type,
                        label.preview_image_path,
                        preview_definition_json,
                        label.id,
                        project_id,
                    ),
                )
                connection.execute(
                    """
                    UPDATE annotations
                    SET label_name = ?, label_type = ?
                    WHERE label_template_id = ?
                    """,
                    (label.name, label.label_type, label.id),
                )

            connection.execute(
                "UPDATE projects SET name = ?, updated_at = ? WHERE id = ?",
                (name, timestamp, project_id),
            )

    def create_task(self, project_id: int, task_name: str, dataset_path: str, image_paths: list[str]) -> int:
        timestamp = self._now()
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO tasks(project_id, name, dataset_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, task_name, dataset_path, timestamp, timestamp),
            )
            task_id = int(cursor.lastrowid)

            for index, image_path in enumerate(image_paths):
                connection.execute(
                    """
                    INSERT INTO images(task_id, file_path, sort_index, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (task_id, image_path, index, timestamp),
                )
                progress.report(index + 1, len(image_paths))

            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (timestamp, project_id),
            )
        return task_id

    _TASK_SUMMARY_SELECT = """
        SELECT
            t.id,
            t.project_id,
            t.name,
            t.dataset_path,
            t.updated_at,
            (
                SELECT COUNT(*)
                FROM images i
                WHERE i.task_id = t.id AND i.is_deleted = 0
            ) AS image_count,
            (
                SELECT COUNT(*)
                FROM annotations a
                JOIN images i ON i.id = a.image_id
                WHERE i.task_id = t.id AND i.is_deleted = 0
            ) AS annotation_count,
            (
                SELECT i.file_path
                FROM images i
                WHERE i.task_id = t.id AND i.is_deleted = 0
                ORDER BY i.sort_index
                LIMIT 1
            ) AS preview_image_path
        FROM tasks t
    """

    @staticmethod
    def _task_summary_from_row(row) -> TaskSummary:
        return TaskSummary(
            id=row["id"],
            project_id=row["project_id"],
            name=row["name"],
            dataset_path=row["dataset_path"],
            image_count=row["image_count"],
            annotation_count=row["annotation_count"],
            updated_at=row["updated_at"],
            preview_image_path=row["preview_image_path"],
        )

    def list_tasks(self, project_id: int) -> list[TaskSummary]:
        with self.database.connect() as connection:
            rows = connection.execute(
                self._TASK_SUMMARY_SELECT
                + """
                WHERE t.project_id = ?
                ORDER BY t.updated_at DESC, t.name COLLATE NOCASE
                """,
                (project_id,),
            ).fetchall()
        return [self._task_summary_from_row(row) for row in rows]

    def get_task(self, task_id: int) -> TaskSummary | None:
        with self.database.connect() as connection:
            row = connection.execute(
                self._TASK_SUMMARY_SELECT + " WHERE t.id = ?",
                (task_id,),
            ).fetchone()
        return self._task_summary_from_row(row) if row is not None else None

    def list_images(self, task_id: int) -> list[ImageRecord]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, task_id, file_path, sort_index, is_deleted
                FROM images
                WHERE task_id = ? AND is_deleted = 0
                ORDER BY sort_index
                """,
                (task_id,),
            ).fetchall()

        return [
            ImageRecord(
                id=row["id"],
                task_id=row["task_id"],
                file_path=row["file_path"],
                sort_index=row["sort_index"],
                is_deleted=bool(row["is_deleted"]),
            )
            for row in rows
        ]

    def list_annotations(self, image_id: int) -> list[AnnotationRecord]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT id, image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note
                FROM annotations
                WHERE image_id = ?
                ORDER BY id DESC
                """,
                (image_id,),
            ).fetchall()

        return [
            AnnotationRecord(
                id=row["id"],
                image_id=row["image_id"],
                label_template_id=row["label_template_id"],
                label_name=row["label_name"],
                label_type=row["label_type"],
                annotation_definition=json.loads(row["annotation_definition_json"]) if row["annotation_definition_json"] else None,
                is_visible=bool(row["is_visible"]),
                source=row["source"],
                note=row["note"],
            )
            for row in rows
        ]

    def list_annotations_for_task(self, task_id: int) -> dict[int, list[AnnotationRecord]]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT a.id, a.image_id, a.label_template_id, a.label_name, a.label_type, a.annotation_definition_json, a.is_visible, a.source, a.note
                FROM annotations a
                JOIN images i ON i.id = a.image_id
                WHERE i.task_id = ? AND i.is_deleted = 0
                ORDER BY a.image_id, a.id DESC
                """,
                (task_id,),
            ).fetchall()

        annotations_by_image: dict[int, list[AnnotationRecord]] = {}
        for row in rows:
            annotations_by_image.setdefault(row["image_id"], []).append(
                AnnotationRecord(
                    id=row["id"],
                    image_id=row["image_id"],
                    label_template_id=row["label_template_id"],
                    label_name=row["label_name"],
                    label_type=row["label_type"],
                    annotation_definition=json.loads(row["annotation_definition_json"]) if row["annotation_definition_json"] else None,
                    is_visible=bool(row["is_visible"]),
                    source=row["source"],
                    note=row["note"],
                )
            )
        return annotations_by_image

    def add_annotation(
        self,
        image_id: int,
        label_template_id: int,
        label_name: str,
        label_type: str,
        annotation_definition: dict[str, object] | None,
        source: str,
        note: str,
    ) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO annotations(image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    image_id,
                    label_template_id,
                    label_name,
                    label_type,
                    json.dumps(annotation_definition, ensure_ascii=False) if annotation_definition is not None else None,
                    source,
                    note,
                    timestamp,
                ),
            )
            self._touch_from_image(connection, image_id)

    def add_annotations_bulk(self, rows: list[dict[str, object]]) -> int:
        """Insert many annotations in one transaction (used by dataset import).

        Each row needs: image_id, label_template_id, label_name, label_type,
        annotation_definition, source and note. Tasks and projects are touched once.
        """
        if not rows:
            return 0
        timestamp = self._now()
        with self.database.connect() as connection:
            connection.executemany(
                """
                INSERT INTO annotations(image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                [
                    (
                        int(row["image_id"]),
                        row["label_template_id"],
                        str(row["label_name"]),
                        str(row["label_type"]),
                        json.dumps(row["annotation_definition"], ensure_ascii=False)
                        if row.get("annotation_definition") is not None
                        else None,
                        str(row.get("source") or "import"),
                        str(row.get("note") or ""),
                        timestamp,
                    )
                    for row in rows
                ],
            )
            touched_tasks: set[int] = set()
            for image_id in {int(row["image_id"]) for row in rows}:
                task_row = connection.execute("SELECT task_id FROM images WHERE id = ?", (image_id,)).fetchone()
                if task_row is not None:
                    touched_tasks.add(int(task_row["task_id"]))
            for task_id in touched_tasks:
                self._touch_task(connection, task_id, timestamp)
        return len(rows)

    def get_annotation(self, annotation_id: int) -> AnnotationRecord | None:
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note
                FROM annotations
                WHERE id = ?
                """,
                (annotation_id,),
            ).fetchone()

        if row is None:
            return None

        return AnnotationRecord(
            id=row["id"],
            image_id=row["image_id"],
            label_template_id=row["label_template_id"],
            label_name=row["label_name"],
            label_type=row["label_type"],
            annotation_definition=json.loads(row["annotation_definition_json"]) if row["annotation_definition_json"] else None,
            is_visible=bool(row["is_visible"]),
            source=row["source"],
            note=row["note"],
        )

    def update_annotation_definition(self, annotation_id: int, annotation_definition: dict[str, object] | None) -> None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT image_id FROM annotations WHERE id = ?",
                (annotation_id,),
            ).fetchone()
            if row is None:
                return
            connection.execute(
                "UPDATE annotations SET annotation_definition_json = ? WHERE id = ?",
                (json.dumps(annotation_definition, ensure_ascii=False) if annotation_definition is not None else None, annotation_id),
            )
            self._touch_from_image(connection, row["image_id"])

    def update_annotation_definitions(self, updates: list[tuple[int, dict[str, object]]]) -> None:
        if not updates:
            return
        with self.database.connect() as connection:
            image_ids: set[int] = set()
            for annotation_id, annotation_definition in updates:
                row = connection.execute(
                    "SELECT image_id FROM annotations WHERE id = ?",
                    (annotation_id,),
                ).fetchone()
                if row is None:
                    continue
                connection.execute(
                    "UPDATE annotations SET annotation_definition_json = ? WHERE id = ?",
                    (json.dumps(annotation_definition, ensure_ascii=False), annotation_id),
                )
                image_ids.add(int(row["image_id"]))
            for image_id in image_ids:
                self._touch_from_image(connection, image_id)

    def toggle_annotation_visibility(self, annotation_id: int) -> None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT image_id, is_visible FROM annotations WHERE id = ?",
                (annotation_id,),
            ).fetchone()
            if row is None:
                return
            connection.execute(
                "UPDATE annotations SET is_visible = ? WHERE id = ?",
                (0 if row["is_visible"] else 1, annotation_id),
            )
            self._touch_from_image(connection, row["image_id"])

    def delete_annotation(self, annotation_id: int) -> None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT image_id FROM annotations WHERE id = ?",
                (annotation_id,),
            ).fetchone()
            if row is None:
                return
            connection.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
            self._touch_from_image(connection, row["image_id"])

    def delete_annotations(self, annotation_ids: list[int]) -> int:
        """Delete many annotations in one transaction; returns how many were deleted."""
        unique_ids = list(dict.fromkeys(int(annotation_id) for annotation_id in annotation_ids))
        if not unique_ids:
            return 0
        deleted = 0
        image_ids: set[int] = set()
        with self.database.connect() as connection:
            for index, annotation_id in enumerate(unique_ids, start=1):
                progress.report(index, len(unique_ids))
                row = connection.execute(
                    "SELECT image_id FROM annotations WHERE id = ?",
                    (annotation_id,),
                ).fetchone()
                if row is None:
                    continue
                connection.execute("DELETE FROM annotations WHERE id = ?", (annotation_id,))
                image_ids.add(int(row["image_id"]))
                deleted += 1
            for image_id in image_ids:
                self._touch_from_image(connection, image_id)
        return deleted

    def delete_image_annotations(self, image_id: int) -> None:
        with self.database.connect() as connection:
            connection.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            self._touch_from_image(connection, image_id)

    def delete_image(self, image_id: int) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT task_id FROM images WHERE id = ?",
                (image_id,),
            ).fetchone()
            if row is None:
                return
            connection.execute(
                "UPDATE images SET is_deleted = 1 WHERE id = ?",
                (image_id,),
            )
            self._touch_task(connection, row["task_id"], timestamp)

    def delete_images(self, image_ids: list[int]) -> None:
        """Mark many images as deleted in one transaction (one commit instead of one per image)."""
        unique_ids = list(dict.fromkeys(int(image_id) for image_id in image_ids))
        if not unique_ids:
            return
        timestamp = self._now()
        task_ids: set[int] = set()
        with self.database.connect() as connection:
            for start in range(0, len(unique_ids), 500):
                chunk = unique_ids[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT DISTINCT task_id FROM images WHERE id IN ({placeholders})",
                    chunk,
                ).fetchall()
                task_ids.update(int(row["task_id"]) for row in rows)
                connection.execute(f"UPDATE images SET is_deleted = 1 WHERE id IN ({placeholders})", chunk)
            for task_id in task_ids:
                self._touch_task(connection, task_id, timestamp)

    def delete_project(self, project_id: int) -> None:
        with self.database.connect() as connection:
            connection.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    def delete_task(self, task_id: int) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            row = connection.execute("SELECT project_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return
            connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (timestamp, row["project_id"]),
            )

    def move_task(
        self,
        task_id: int,
        target_project_id: int,
        label_id_mapping: dict[int, int],
        image_path_mapping: dict[int, str] | None = None,
        dataset_path: str | None = None,
    ) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            task_row = connection.execute(
                "SELECT project_id, dataset_path FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            if task_row is None:
                raise ValueError("Nie znaleziono taska do przeniesienia.")
            source_project_id = int(task_row["project_id"])
            if source_project_id == target_project_id:
                raise ValueError("Task znajduje się już w wybranym projekcie.")
            target_row = connection.execute(
                "SELECT id FROM projects WHERE id = ?",
                (target_project_id,),
            ).fetchone()
            if target_row is None:
                raise ValueError("Nie znaleziono projektu docelowego.")

            used_label_rows = connection.execute(
                """
                SELECT DISTINCT a.label_template_id
                FROM annotations a
                JOIN images i ON i.id = a.image_id
                WHERE i.task_id = ? AND a.label_template_id IS NOT NULL
                """,
                (task_id,),
            ).fetchall()
            missing_label_ids = {
                int(row["label_template_id"])
                for row in used_label_rows
                if int(row["label_template_id"]) not in label_id_mapping
            }
            if missing_label_ids:
                raise ValueError("Nie można dopasować wszystkich etykiet taska w projekcie docelowym.")

            for source_label_id, target_label_id in label_id_mapping.items():
                connection.execute(
                    """
                    UPDATE annotations
                    SET label_template_id = (
                        SELECT id FROM label_templates WHERE id = ? AND project_id = ?
                    )
                    WHERE label_template_id = ?
                      AND image_id IN (SELECT id FROM images WHERE task_id = ?)
                    """,
                    (target_label_id, target_project_id, source_label_id, task_id),
                )
            moved_paths = list((image_path_mapping or {}).items())
            for index, (image_id, file_path) in enumerate(moved_paths, start=1):
                connection.execute(
                    "UPDATE images SET file_path = ? WHERE id = ? AND task_id = ?",
                    (file_path, image_id, task_id),
                )
                progress.report(index, len(moved_paths))
            connection.execute(
                "UPDATE tasks SET project_id = ?, dataset_path = ?, updated_at = ? WHERE id = ?",
                (
                    target_project_id,
                    dataset_path if dataset_path is not None else task_row["dataset_path"],
                    timestamp,
                    task_id,
                ),
            )
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id IN (?, ?)",
                (timestamp, source_project_id, target_project_id),
            )

    def get_image(self, image_id: int) -> ImageRecord | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT id, task_id, file_path, sort_index, is_deleted FROM images WHERE id = ?",
                (image_id,),
            ).fetchone()
        if row is None:
            return None
        return ImageRecord(
            id=row["id"],
            task_id=row["task_id"],
            file_path=row["file_path"],
            sort_index=row["sort_index"],
            is_deleted=bool(row["is_deleted"]),
        )

    def move_image(
        self,
        image_id: int,
        target_task_id: int,
        label_id_mapping: dict[int, int],
        file_path: str | None = None,
    ) -> None:
        """Move one image row (with its annotations) to another task, appended at the end."""
        timestamp = self._now()
        with self.database.connect() as connection:
            image_row = connection.execute(
                "SELECT task_id, file_path FROM images WHERE id = ? AND is_deleted = 0",
                (image_id,),
            ).fetchone()
            if image_row is None:
                raise ValueError("Nie znaleziono zdjęcia do przeniesienia.")
            source_task_id = int(image_row["task_id"])
            if source_task_id == target_task_id:
                raise ValueError("Zdjęcie znajduje się już w wybranym tasku.")
            target_row = connection.execute(
                "SELECT project_id FROM tasks WHERE id = ?",
                (target_task_id,),
            ).fetchone()
            if target_row is None:
                raise ValueError("Nie znaleziono taska docelowego.")
            target_project_id = int(target_row["project_id"])

            used_label_rows = connection.execute(
                "SELECT DISTINCT label_template_id FROM annotations WHERE image_id = ? AND label_template_id IS NOT NULL",
                (image_id,),
            ).fetchall()
            if any(int(row["label_template_id"]) not in label_id_mapping for row in used_label_rows):
                raise ValueError("Nie można dopasować wszystkich etykiet zdjęcia w projekcie docelowym.")

            for source_label_id, target_label_id in label_id_mapping.items():
                connection.execute(
                    """
                    UPDATE annotations
                    SET label_template_id = (
                        SELECT id FROM label_templates WHERE id = ? AND project_id = ?
                    )
                    WHERE label_template_id = ? AND image_id = ?
                    """,
                    (target_label_id, target_project_id, source_label_id, image_id),
                )

            next_sort_index = connection.execute(
                "SELECT COALESCE(MAX(sort_index), -1) + 1 AS next_index FROM images WHERE task_id = ?",
                (target_task_id,),
            ).fetchone()["next_index"]
            connection.execute(
                "UPDATE images SET task_id = ?, sort_index = ?, file_path = ? WHERE id = ?",
                (
                    target_task_id,
                    int(next_sort_index),
                    file_path if file_path is not None else image_row["file_path"],
                    image_id,
                ),
            )
            self._touch_task(connection, source_task_id, timestamp)
            self._touch_task(connection, target_task_id, timestamp)

    def is_image_path_root_used_by_other_task(self, task_id: int, path_root: Path) -> bool:
        return bool(self.find_referenced_paths_under(path_root, exclude_task_ids={task_id}))

    @staticmethod
    def _path_key(path: str | Path) -> str:
        return os.path.normcase(os.path.normpath(str(path)))

    def find_referenced_paths_under(
        self,
        path_root: Path,
        exclude_task_ids: set[int] | None = None,
        exclude_project_id: int | None = None,
    ) -> list[str]:
        """Return image and label-preview paths under ``path_root`` still referenced in the database.

        Images of ``exclude_task_ids`` and label previews of ``exclude_project_id`` are
        ignored, so callers can ask whether files would still be needed after
        deleting a task or project. Comparison is done in Python on normalized
        paths: SQLite ``LIKE`` treats ``_`` as a wildcard and only lowercases ASCII.
        """
        root_keys = {self._path_key(path_root)}
        try:
            root_keys.add(self._path_key(Path(path_root).resolve()))
        except OSError:
            pass
        prefixes = tuple(key.rstrip("\\/") + os.sep for key in root_keys)
        excluded_tasks = {int(task_id) for task_id in (exclude_task_ids or set())}

        with self.database.connect() as connection:
            image_rows = connection.execute(
                "SELECT task_id, file_path FROM images WHERE is_deleted = 0"
            ).fetchall()
            preview_rows = connection.execute(
                "SELECT project_id, preview_image_path FROM label_templates WHERE preview_image_path IS NOT NULL"
            ).fetchall()

        referenced: list[str] = []
        for row in image_rows:
            if int(row["task_id"]) in excluded_tasks:
                continue
            key = self._path_key(row["file_path"])
            if key in root_keys or key.startswith(prefixes):
                referenced.append(str(row["file_path"]))
        for row in preview_rows:
            if exclude_project_id is not None and int(row["project_id"]) == int(exclude_project_id):
                continue
            key = self._path_key(row["preview_image_path"])
            if key in root_keys or key.startswith(prefixes):
                referenced.append(str(row["preview_image_path"]))
        return referenced

    def merge_projects(
        self,
        source_project_id: int,
        target_project_id: int,
        merge_matching_labels: bool = True,
    ) -> None:
        if source_project_id == target_project_id:
            raise ValueError("Projekt zrodlowy i docelowy musza byc rozne.")

        timestamp = self._now()
        with self.database.connect() as connection:
            source_project_row = connection.execute(
                "SELECT name FROM projects WHERE id = ?",
                (source_project_id,),
            ).fetchone()
            if source_project_row is None:
                raise ValueError("Nie znaleziono projektu zrodlowego.")
            source_project_name = str(source_project_row["name"])
            label_rows = connection.execute(
                "SELECT id, name, label_type, preview_image_path, preview_definition_json FROM label_templates WHERE project_id = ?",
                (source_project_id,),
            ).fetchall()
            target_label_rows = connection.execute(
                "SELECT id, name, label_type FROM label_templates WHERE project_id = ?",
                (target_project_id,),
            ).fetchall()
            existing_labels = {(row["name"], row["label_type"]): int(row["id"]) for row in target_label_rows}
            existing_label_names = {str(row["name"]) for row in target_label_rows}
            label_id_mapping: dict[int, int] = {}
            label_name_mapping: dict[int, str] = {}
            for row in label_rows:
                key = (row["name"], row["label_type"])
                if merge_matching_labels and key in existing_labels:
                    label_id_mapping[int(row["id"])] = existing_labels[key]
                    label_name_mapping[int(row["id"])] = str(row["name"])
                    continue
                target_label_name = str(row["name"])
                if key in existing_labels:
                    base_name = f"{target_label_name} ({source_project_name})"
                    target_label_name = base_name
                    suffix = 2
                    while target_label_name in existing_label_names:
                        target_label_name = f"{base_name} {suffix}"
                        suffix += 1
                target_label_id = int(connection.execute(
                    """
                    INSERT INTO label_templates(project_id, name, label_type, preview_image_path, preview_definition_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        target_project_id,
                        target_label_name,
                        row["label_type"],
                        row["preview_image_path"],
                        row["preview_definition_json"],
                        timestamp,
                    ),
                ).lastrowid)
                target_key = (target_label_name, row["label_type"])
                existing_labels[target_key] = target_label_id
                existing_label_names.add(target_label_name)
                label_id_mapping[int(row["id"])] = target_label_id
                label_name_mapping[int(row["id"])] = target_label_name

            task_rows = connection.execute(
                "SELECT id, name, dataset_path FROM tasks WHERE project_id = ? ORDER BY id",
                (source_project_id,),
            ).fetchall()
            for task_index, task_row in enumerate(task_rows):
                progress.report(task_index, len(task_rows), details=str(task_row["name"]))
                new_task_id = int(
                    connection.execute(
                        """
                        INSERT INTO tasks(project_id, name, dataset_path, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            target_project_id,
                            f"{task_row['name']} (merged)",
                            task_row["dataset_path"],
                            timestamp,
                            timestamp,
                        ),
                    ).lastrowid
                )
                with progress.stage(task_index, len(task_rows)):
                    self._copy_task_payload(
                        connection,
                        task_row["id"],
                        new_task_id,
                        timestamp,
                        label_id_mapping,
                        label_name_mapping,
                    )

            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (timestamp, target_project_id),
            )

    def merge_tasks(self, source_task_id: int, target_task_id: int) -> None:
        if source_task_id == target_task_id:
            raise ValueError("Task zrodlowy i docelowy musza byc rozne.")

        timestamp = self._now()
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT id, project_id FROM tasks WHERE id IN (?, ?)",
                (source_task_id, target_task_id),
            ).fetchall()
            project_by_task = {int(row["id"]): int(row["project_id"]) for row in rows}
            if source_task_id not in project_by_task or target_task_id not in project_by_task:
                raise ValueError("Nie znaleziono taska zrodlowego albo docelowego.")
            if project_by_task[source_task_id] != project_by_task[target_task_id]:
                # Annotations keep label_template_id, which belongs to the source project.
                raise ValueError("Scalac mozna tylko taski z tego samego projektu.")
            self._copy_task_payload(connection, source_task_id, target_task_id, timestamp)
            self._touch_task(connection, target_task_id, timestamp)

    def split_task(self, task_id: int, part_count: int, delete_source: bool = False) -> list[int]:
        if part_count < 2:
            raise ValueError("Liczba części musi wynosić co najmniej 2.")

        timestamp = self._now()
        with self.database.connect() as connection:
            task_row = connection.execute(
                "SELECT project_id, name, dataset_path FROM tasks WHERE id = ?",
                (task_id,),
            ).fetchone()
            if task_row is None:
                raise ValueError("Nie znaleziono taska do podziału.")
            image_rows = connection.execute(
                "SELECT id, file_path FROM images WHERE task_id = ? AND is_deleted = 0 ORDER BY sort_index, id",
                (task_id,),
            ).fetchall()
            if part_count > len(image_rows):
                raise ValueError("Liczba części nie może być większa od liczby obrazów w tasku.")

            base_size, remaining_images = divmod(len(image_rows), part_count)
            created_task_ids: list[int] = []
            image_offset = 0
            copied_images = 0
            for part_index in range(part_count):
                # Spread the remainder over the first parts (10 / 4 -> 3, 3, 2, 2), not all on the last one.
                part_size = base_size + (1 if part_index < remaining_images else 0)
                part_images = image_rows[image_offset : image_offset + part_size]
                image_offset += part_size
                new_task_id = int(
                    connection.execute(
                        """
                        INSERT INTO tasks(project_id, name, dataset_path, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            task_row["project_id"],
                            f"{task_row['name']} - część {part_index + 1}",
                            task_row["dataset_path"],
                            timestamp,
                            timestamp,
                        ),
                    ).lastrowid
                )
                created_task_ids.append(new_task_id)
                for sort_index, image_row in enumerate(part_images):
                    new_image_id = int(
                        connection.execute(
                            """
                            INSERT INTO images(task_id, file_path, sort_index, created_at)
                            VALUES (?, ?, ?, ?)
                            """,
                            (new_task_id, image_row["file_path"], sort_index, timestamp),
                        ).lastrowid
                    )
                    annotation_rows = connection.execute(
                        """
                        SELECT label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at
                        FROM annotations
                        WHERE image_id = ?
                        ORDER BY id
                        """,
                        (image_row["id"],),
                    ).fetchall()
                    for annotation_row in annotation_rows:
                        connection.execute(
                            """
                            INSERT INTO annotations(image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                new_image_id,
                                annotation_row["label_template_id"],
                                annotation_row["label_name"],
                                annotation_row["label_type"],
                                annotation_row["annotation_definition_json"],
                                annotation_row["is_visible"],
                                annotation_row["source"],
                                annotation_row["note"],
                                annotation_row["created_at"],
                            ),
                        )
                    copied_images += 1
                    progress.report(
                        copied_images,
                        len(image_rows),
                        details=f"Część {part_index + 1} / {part_count}",
                    )

            if delete_source:
                connection.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (timestamp, task_row["project_id"]),
            )
        return created_task_ids

    def _copy_task_payload(
        self,
        connection,
        source_task_id: int,
        target_task_id: int,
        timestamp: str,
        label_id_mapping: dict[int, int] | None = None,
        label_name_mapping: dict[int, str] | None = None,
    ) -> None:
        image_rows = connection.execute(
            "SELECT id, file_path FROM images WHERE task_id = ? AND is_deleted = 0 ORDER BY sort_index",
            (source_task_id,),
        ).fetchall()
        next_index = connection.execute(
            "SELECT COALESCE(MAX(sort_index), -1) + 1 AS next_index FROM images WHERE task_id = ?",
            (target_task_id,),
        ).fetchone()["next_index"]

        for offset, image_row in enumerate(image_rows):
            progress.report(offset, len(image_rows))
            new_image_id = int(
                connection.execute(
                    """
                    INSERT INTO images(task_id, file_path, sort_index, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (target_task_id, image_row["file_path"], next_index + offset, timestamp),
                ).lastrowid
            )
            annotation_rows = connection.execute(
                """
                SELECT label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at
                FROM annotations
                WHERE image_id = ?
                ORDER BY id
                """,
                (image_row["id"],),
            ).fetchall()
            for annotation_row in annotation_rows:
                source_label_id = annotation_row["label_template_id"]
                target_label_id = (
                    label_id_mapping.get(int(source_label_id))
                    if label_id_mapping is not None and source_label_id is not None
                    else source_label_id
                )
                target_label_name = (
                    label_name_mapping.get(int(source_label_id), annotation_row["label_name"])
                    if label_name_mapping is not None and source_label_id is not None
                    else annotation_row["label_name"]
                )
                connection.execute(
                    """
                    INSERT INTO annotations(image_id, label_template_id, label_name, label_type, annotation_definition_json, is_visible, source, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_image_id,
                        target_label_id,
                        target_label_name,
                        annotation_row["label_type"],
                        annotation_row["annotation_definition_json"],
                        annotation_row["is_visible"],
                        annotation_row["source"],
                        annotation_row["note"],
                        annotation_row["created_at"],
                    ),
                )
        progress.report(len(image_rows), len(image_rows))

    def save_session_state(self, session: SessionState) -> None:
        timestamp = self._now()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO app_sessions(
                    id,
                    last_page,
                    last_project_id,
                    last_task_id,
                    last_image_id,
                    window_width,
                    window_height,
                    last_model_config_json,
                    last_task_dialog_config_json,
                    move_image_targets_json,
                    language,
                    show_model_result_dialog,
                    recent_model_configs_json,
                    updated_at
                )
                VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    last_page = excluded.last_page,
                    last_project_id = excluded.last_project_id,
                    last_task_id = excluded.last_task_id,
                    last_image_id = excluded.last_image_id,
                    window_width = excluded.window_width,
                    window_height = excluded.window_height,
                    last_model_config_json = excluded.last_model_config_json,
                    last_task_dialog_config_json = excluded.last_task_dialog_config_json,
                    move_image_targets_json = excluded.move_image_targets_json,
                    language = excluded.language,
                    show_model_result_dialog = excluded.show_model_result_dialog,
                    recent_model_configs_json = excluded.recent_model_configs_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session.last_page,
                    session.last_project_id,
                    session.last_task_id,
                    session.last_image_id,
                    session.window_width,
                    session.window_height,
                    json.dumps(session.last_model_config, ensure_ascii=False) if session.last_model_config is not None else None,
                    json.dumps(session.last_task_dialog_config, ensure_ascii=False)
                    if session.last_task_dialog_config is not None
                    else None,
                    json.dumps(session.move_image_targets, ensure_ascii=False) if session.move_image_targets else None,
                    session.language,
                    int(bool(session.show_model_result_dialog)),
                    json.dumps(session.recent_model_configs, ensure_ascii=False) if session.recent_model_configs else None,
                    timestamp,
                ),
            )

    def load_session_state(self) -> SessionState:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT last_page, last_project_id, last_task_id, last_image_id, window_width, window_height, last_model_config_json, last_task_dialog_config_json, move_image_targets_json, language, show_model_result_dialog, recent_model_configs_json FROM app_sessions WHERE id = 1"
            ).fetchone()

        if row is None:
            return SessionState()

        return SessionState(
            last_page=row["last_page"],
            last_project_id=row["last_project_id"],
            last_task_id=row["last_task_id"],
            last_image_id=row["last_image_id"],
            window_width=row["window_width"],
            window_height=row["window_height"],
            last_model_config=json.loads(row["last_model_config_json"]) if row["last_model_config_json"] else None,
            last_task_dialog_config=
            json.loads(row["last_task_dialog_config_json"]) if row["last_task_dialog_config_json"] else None,
            move_image_targets=self._load_json_dict(row["move_image_targets_json"]),
            language=row["language"] or "pl",
            show_model_result_dialog=row["show_model_result_dialog"] != 0,
            recent_model_configs=self._load_json_dict_list(row["recent_model_configs_json"]),
        )

    @staticmethod
    def _load_json_dict(raw_value: str | None) -> dict | None:
        if not raw_value:
            return None
        try:
            value = json.loads(raw_value)
        except (TypeError, ValueError):
            return None
        return value if isinstance(value, dict) else None

    @staticmethod
    def _load_json_dict_list(raw_value: str | None) -> list[dict] | None:
        if not raw_value:
            return None
        try:
            value = json.loads(raw_value)
        except (TypeError, ValueError):
            return None
        if not isinstance(value, list):
            return None
        return [item for item in value if isinstance(item, dict)] or None

    def _touch_from_image(self, connection, image_id: int) -> None:
        row = connection.execute(
            """
            SELECT t.id AS task_id, p.id AS project_id
            FROM images i
            JOIN tasks t ON t.id = i.task_id
            JOIN projects p ON p.id = t.project_id
            WHERE i.id = ?
            """,
            (image_id,),
        ).fetchone()
        if row is None:
            return
        self._touch_task(connection, row["task_id"], self._now())

    def _touch_task(self, connection, task_id: int, timestamp: str) -> None:
        connection.execute(
            "UPDATE tasks SET updated_at = ? WHERE id = ?",
            (timestamp, task_id),
        )
        project_row = connection.execute(
            "SELECT project_id FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()
        if project_row is not None:
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (timestamp, project_row["project_id"]),
            )