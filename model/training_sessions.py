"""Saved state of YOLO trainings, so a training can run in segments (e.g. 10 epochs at a time).

Every YOLO training of the app keeps ``training_session.json`` in its folder
(``model_trainings/yolo_<project>_<time>/``). The training state itself (weights, EMA, optimizer,
epoch, best fitness, run arguments) lives in an Ultralytics checkpoint on disk, so between
segments nothing stays in RAM or VRAM, and a training can be resumed after the application is
restarted. Ultralytics strips the optimizer from ``last.pt`` when a training stops, so a pause
keeps a full copy of it as ``weights/resume.pt``. A training cut off by a crash or by closing the
application is resumable from ``last.pt``, which holds the full state of the last finished epoch.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

SESSION_FILE_NAME = "training_session.json"
RESUME_CHECKPOINT_NAME = "resume.pt"
# Ultralytics run folder inside the session folder (``project=<session>, name=training``).
TRAINING_RUN_NAME = "training"

STATUS_RUNNING = "running"
STATUS_PAUSED = "paused"
STATUS_INTERRUPTED = "interrupted"
STATUS_FINISHED = "finished"
STATUS_ABANDONED = "abandoned"
# "running" in a saved file means the application stopped during a segment.
RESUMABLE_STATUSES = frozenset({STATUS_RUNNING, STATUS_PAUSED, STATUS_INTERRUPTED})


@dataclass(slots=True)
class YoloTrainingResult:
    """One run of a YOLO training: the whole training, or one segment of it.

    ``finished`` False: the training paused after a segment; ``weights`` is then the intermediate
    model (usable for inference) and ``session_dir`` is what resuming takes."""

    weights: Path
    session_dir: Path
    completed_epochs: int
    total_epochs: int
    segment_epochs: int
    finished: bool

    @property
    def next_segment_end(self) -> int:
        return segment_end(self.completed_epochs, self.total_epochs, self.segment_epochs)


def segment_end(completed_epochs: int, total_epochs: int, segment_epochs: int) -> int:
    """Epoch (counted from 1) after which a segment starting at ``completed_epochs`` stops."""
    if segment_epochs <= 0:
        return total_epochs
    return min(total_epochs, completed_epochs + segment_epochs)


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def weights_dir(session_dir: str | Path) -> Path:
    return Path(session_dir) / TRAINING_RUN_NAME / "weights"


def relative_to_session(path: str | Path, session_dir: str | Path) -> str:
    """``path`` relative to the session folder (so the folder can be moved), else absolute."""
    try:
        return Path(path).resolve().relative_to(Path(session_dir).resolve()).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def read_session(session_dir: str | Path) -> dict[str, object] | None:
    try:
        data = json.loads((Path(session_dir) / SESSION_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write_session(session_dir: str | Path, session: dict[str, object]) -> None:
    """Replace the file in one step: a crash never leaves it half written."""
    path = Path(session_dir) / SESSION_FILE_NAME
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def resume_checkpoint(session_dir: str | Path, session: dict[str, object]) -> Path | None:
    """The checkpoint to resume from, if it exists."""
    name = str(session.get("resume_checkpoint") or "").strip()
    if not name:
        return None
    path = Path(name)
    if not path.is_absolute():
        path = Path(session_dir) / path
    return path if path.is_file() else None


def save_resume_checkpoint(last_checkpoint: str | Path, session_dir: str | Path) -> Path:
    """Copy the full ``last.pt`` (with optimizer) to ``resume.pt`` before Ultralytics strips it."""
    target = weights_dir(session_dir) / RESUME_CHECKPOINT_NAME
    temporary = target.with_name(f"{target.name}.tmp")
    shutil.copy2(last_checkpoint, temporary)
    os.replace(temporary, target)
    return target


def remove_resume_checkpoint(session_dir: str | Path) -> None:
    for path in (weights_dir(session_dir) / RESUME_CHECKPOINT_NAME, weights_dir(session_dir) / f"{RESUME_CHECKPOINT_NAME}.tmp"):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def is_resumable(session_dir: str | Path, session: dict[str, object]) -> bool:
    if session.get("status") not in RESUMABLE_STATUSES:
        return False
    try:
        if int(session.get("completed_epochs") or 0) >= int(session.get("total_epochs") or 0):
            return False
    except (TypeError, ValueError):
        return False
    return resume_checkpoint(session_dir, session) is not None


def list_resumable_sessions(root: str | Path) -> list[dict[str, object]]:
    """Trainings in ``root`` that can be resumed, most recently changed first: the saved session
    with ``session_dir`` added."""
    root = Path(root)
    if not root.is_dir():
        return []
    sessions: list[dict[str, object]] = []
    for session_dir in root.iterdir():
        if not (session_dir / SESSION_FILE_NAME).is_file():
            continue
        session = read_session(session_dir)
        if session is None or not is_resumable(session_dir, session):
            continue
        sessions.append({**session, "session_dir": str(session_dir)})
    sessions.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    return sessions
