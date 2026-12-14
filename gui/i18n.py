"""Interface language (Polish / English).

The code base keeps its texts in Polish. Instead of wrapping every literal in a call, texts are
translated where they reach Tk: the ``text``/``label`` options of widgets and canvas items,
Treeview headings, Notebook tabs, window titles, message boxes and file dialogs (title,
message, file type names). ``TrStringVar`` covers labels fed by a ``textvariable``.
``tr()`` can also be called directly.

Lookup order for a text: exact entry, template entry (``{0}`` placeholders, for f-strings),
then line by line (with list bullets such as "- " or "• " kept around the translated line).
Texts without an English entry are shown unchanged, so a missing entry never breaks the UI.
Values the code reads back (Combobox values, Treeview cells, variables of entry fields) are
never translated.
"""

from __future__ import annotations

import re
import tkinter as tk
from tkinter import commondialog, ttk

DEFAULT_LANGUAGE = "pl"
LANGUAGE_NAMES = {"pl": "Polski", "en": "English"}

_PLACEHOLDER = re.compile(r"\{(\d+)\}")
_LINE_PREFIX = re.compile(r"^(\s*(?:[-•]\s+|\d+[.)]\s+)?)(.*?)(\s*)$", re.S)
# Sentence end followed by a capitalised word ("np. person" does not split).
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ])")
_CACHE_LIMIT = 5000

_language = DEFAULT_LANGUAGE
_exact: dict[str, str] = {}
# (literal length, compiled template, target); longer (more specific) templates are tried first.
_templates: list[tuple[int, re.Pattern[str], str]] = []
_cache: dict[str, str] = {}
_loaded = False
_installed = False


def normalize_language(code: object) -> str:
    value = str(code or "").strip().lower()
    return value if value in LANGUAGE_NAMES else DEFAULT_LANGUAGE


def get_language() -> str:
    return _language


def set_language(code: object) -> None:
    global _language
    _language = normalize_language(code)
    _cache.clear()


def tr(text):
    """``text`` in the current language (non-strings and untranslated texts are returned as they are)."""
    if _language == DEFAULT_LANGUAGE or not isinstance(text, str) or not text:
        return text
    cached = _cache.get(text)
    if cached is not None:
        return cached
    _ensure_loaded()
    result = _translate(text)
    if len(_cache) >= _CACHE_LIMIT:
        _cache.clear()
    _cache[text] = result
    return result


class TrStringVar(tk.StringVar):
    """StringVar for display-only labels: values are translated when set."""

    def set(self, value):  # noqa: A003 - tkinter API name
        return super().set(tr(value))

    initialize = set


# ---------------------------------------------------------------------------- dictionary


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    from gui.translations_en import EN

    for source, target in EN.items():
        _register(source, target)
        source_lines = source.split("\n")
        target_lines = target.split("\n")
        # Multi-line entries also translate their lines one by one: pages render paragraphs
        # separately and messages are often assembled from several pieces.
        if len(source_lines) > 1 and len(source_lines) == len(target_lines):
            for source_line, target_line in zip(source_lines, target_lines):
                if source_line.strip():
                    _register(source_line, target_line, overwrite=False)
    _templates.sort(key=lambda item: -item[0])
    _loaded = True


def _register(source: str, target: str, overwrite: bool = True) -> None:
    variants = [(source, target)]
    source_match = _LINE_PREFIX.match(source)
    target_match = _LINE_PREFIX.match(target)
    if source_match and target_match and source_match.group(1).strip() and source_match.group(2):
        # "- item" is also known as "item", so "•  item" (as rendered) is found too.
        variants.append((source_match.group(2), target_match.group(2)))
    for variant_source, variant_target in variants:
        if _PLACEHOLDER.search(variant_source):
            literal = _PLACEHOLDER.sub("", variant_source)
            # A template without words of its own ("{0}", "{0}: {1}") would match any text.
            if any(character.isalpha() for character in literal):
                _templates.append((len(literal), _compile_template(variant_source), variant_target))
        elif variant_source.strip() and (overwrite or variant_source not in _exact):
            _exact[variant_source] = variant_target


def _compile_template(source: str) -> re.Pattern[str]:
    parts = _PLACEHOLDER.split(source)
    pattern = []
    seen: set[str] = set()
    for index, part in enumerate(parts):
        if index % 2 == 0:
            pattern.append(re.escape(part))
        elif part in seen:
            pattern.append(f"(?P=p{part})")
        else:
            seen.add(part)
            pattern.append(f"(?P<p{part}>.*?)")
    return re.compile("".join(pattern) + r"\Z", re.S)


# ---------------------------------------------------------------------------- lookup


def _translate(text: str) -> str:
    if not any(character.isalpha() for character in text):
        return text
    found = _translate_whole(text)
    if found is not None:
        return found
    if "\n" in text:
        return "\n".join(_translate_line(line) for line in text.split("\n"))
    return _translate_line(text)


def _translate_whole(text: str) -> str | None:
    found = _exact.get(text)
    if found is not None:
        return found
    found = _match_template(text)
    if found is not None:
        return found
    stripped = text.strip()
    if stripped and stripped != text:
        found = _exact.get(stripped) or _match_template(stripped)
        if found is not None:
            leading = text[: len(text) - len(text.lstrip())]
            trailing = text[len(text.rstrip()) :]
            return leading + found + trailing
    return None


def _match_template(text: str) -> str | None:
    for _literal_length, pattern, target in _templates:
        match = pattern.match(text)
        if match is None:
            continue
        values = match.groupdict()
        return _PLACEHOLDER.sub(lambda item: _translate_value(values.get(f"p{item.group(1)}", "")), target)
    return None


def _translate_value(value: str) -> str:
    # Inserted values are mostly data (names, numbers); only known texts and fragments are translated.
    if not value or not any(character.isalpha() for character in value):
        return value
    # A trailing placeholder may swallow further sentences or lines of an assembled message.
    return _translate(value) if "\n" in value else _translate_line(value)


def _translate_line(line: str) -> str:
    if not line.strip() or not any(character.isalpha() for character in line):
        return line
    found = _translate_whole(line)
    if found is not None:
        return found
    match = _LINE_PREFIX.match(line)
    if match is None:
        return line
    prefix, body, suffix = match.groups()
    if prefix and body:
        found = _translate_whole(body)
        if found is not None:
            return prefix + found + suffix
    # Headings are shown without their trailing colon.
    if body and not body.endswith(":"):
        found = _translate_whole(body + ":")
        if found is not None and found.endswith(":"):
            return prefix + found[:-1] + suffix
    # Error messages are often assembled from sentences: translate them one by one.
    sentences = _SENTENCE_BREAK.split(body)
    if len(sentences) > 1:
        translated = [_translate_whole(sentence) for sentence in sentences]
        if any(item is not None for item in translated):
            return prefix + " ".join(item if item is not None else sentence for item, sentence in zip(translated, sentences)) + suffix
    return line


# ---------------------------------------------------------------------------- Tk hooks


def _translate_options(options):
    if _language == DEFAULT_LANGUAGE or not isinstance(options, dict):
        return options
    if not any(isinstance(options.get(key), str) for key in ("text", "label")):
        return options
    translated = dict(options)
    for key in ("text", "label"):
        if isinstance(translated.get(key), str):
            translated[key] = tr(translated[key])
    return translated


def _translate_kw_text(kw: dict) -> dict:
    if _language != DEFAULT_LANGUAGE and isinstance(kw.get("text"), str):
        kw["text"] = tr(kw["text"])
    return kw


def install() -> None:
    """Patch tkinter once so texts are translated on their way to Tk."""
    global _installed
    if _installed:
        return
    _installed = True

    original_options = tk.Misc._options

    def _options(self, cnf, kw=None):
        return original_options(self, _translate_options(cnf), _translate_options(kw))

    tk.Misc._options = _options

    original_setitem = tk.Misc.__setitem__

    def __setitem__(self, key, value):
        if key in ("text", "label") and isinstance(value, str):
            value = tr(value)
        return original_setitem(self, key, value)

    tk.Misc.__setitem__ = __setitem__

    original_wm_title = tk.Wm.wm_title

    def wm_title(self, string=None):
        return original_wm_title(self, tr(string) if isinstance(string, str) else string)

    tk.Wm.wm_title = wm_title
    tk.Wm.title = wm_title

    original_heading = ttk.Treeview.heading

    def heading(self, column, option=None, **kw):
        return original_heading(self, column, option, **_translate_kw_text(kw))

    ttk.Treeview.heading = heading

    original_notebook_add = ttk.Notebook.add
    original_notebook_tab = ttk.Notebook.tab

    def notebook_add(self, child, **kw):
        return original_notebook_add(self, child, **_translate_kw_text(kw))

    def notebook_tab(self, tab_id, option=None, **kw):
        return original_notebook_tab(self, tab_id, option, **_translate_kw_text(kw))

    ttk.Notebook.add = notebook_add
    ttk.Notebook.tab = notebook_tab

    # Message boxes and file dialogs are commondialog.Dialog subclasses.
    original_dialog_init = commondialog.Dialog.__init__

    def dialog_init(self, master=None, **options):
        for key in ("title", "message", "detail"):
            if isinstance(options.get(key), str):
                options[key] = tr(options[key])
        filetypes = options.get("filetypes")
        if filetypes:
            options["filetypes"] = [
                (tr(item[0]), *item[1:]) if isinstance(item, tuple) and item and isinstance(item[0], str) else item
                for item in filetypes
            ]
        original_dialog_init(self, master, **options)

    commondialog.Dialog.__init__ = dialog_init
