"""Auto-labeling models used before (model box of the task page).

A model configuration is the dict ``ModelInferenceDialog`` returns: mode, model_path, runtime,
labels_path, input size and thresholds. One entry per (model file, mode); the newest settings
of a model replace the older ones.
"""

from __future__ import annotations

from pathlib import PurePath

MAX_RECENT_MODEL_CONFIGS = 8


def model_config_key(config: dict[str, object]) -> tuple[str, str]:
    path = str(config.get("model_path") or "").strip().replace("\\", "/").casefold()
    return path, str(config.get("mode") or "").strip()


def remember_model_config(
    recent: list[dict[str, object]] | None,
    config: dict[str, object],
    limit: int = MAX_RECENT_MODEL_CONFIGS,
) -> list[dict[str, object]]:
    """``recent`` with ``config`` first (replacing the entry of the same model and mode)."""
    key = model_config_key(config)
    others = [dict(item) for item in (recent or []) if isinstance(item, dict) and model_config_key(item) != key]
    return [dict(config), *others][: max(1, int(limit))]


def forget_model_config(recent: list[dict[str, object]] | None, config: dict[str, object]) -> list[dict[str, object]]:
    key = model_config_key(config)
    return [dict(item) for item in (recent or []) if isinstance(item, dict) and model_config_key(item) != key]


def model_display_titles(configs: list[dict[str, object]], mode_label=None) -> list[str]:
    """Short names for a list of models: the file name, plus the nearest folder that tells apart
    files of the same name (YOLO runs all end in ``weights/best.pt``). ``mode_label`` turns a mode
    into the text shown (e.g. a translation)."""
    paths = [PurePath(str(config.get("model_path") or "").strip().replace("\\", "/")) for config in configs]
    names = [path.name or str(path) or "?" for path in paths]
    titles = list(names)
    for index, path in enumerate(paths):
        group = [other for position, other in enumerate(paths) if names[position].casefold() == names[index].casefold()]
        if len(group) < 2:
            continue
        own_parents = [parent.name for parent in path.parents if parent.name]
        distinguishing = own_parents[0] if own_parents else ""
        for depth in range(len(own_parents)):
            own_prefix = [name.casefold() for name in own_parents[: depth + 1]]
            clashes = sum(
                1
                for other in group
                if [parent.name.casefold() for parent in other.parents if parent.name][: depth + 1] == own_prefix
            )
            if clashes == 1:
                distinguishing = own_parents[depth]
                break
        if distinguishing:
            titles[index] = f"{names[index]} ({distinguishing})"
    # The same file used in two modes: the mode tells the entries apart.
    modes = {str(config.get("mode") or "").strip() for config in configs}
    if len(modes) > 1:
        label = mode_label if callable(mode_label) else (lambda mode: mode)
        titles = [f"{title} · {label(str(config.get('mode') or '').strip())}" for title, config in zip(titles, configs)]
    return titles
