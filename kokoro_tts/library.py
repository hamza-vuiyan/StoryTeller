"""Saved-text library backed by plain UTF-8 text files."""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

_MAX_TITLE_CHARS = 60
_INVALID_FILENAME_CHARS = re.compile(r'[\x00-\x1f\x7f/\\:*?"<>|]+')
_WHITESPACE = re.compile(r"\s+")


def get_library_dir() -> Path:
    """Return the directory used to store saved text files."""
    data_home = os.environ.get("XDG_DATA_HOME")
    base_dir = (
        Path(data_home).expanduser()
        if data_home
        else Path.home() / ".local" / "share"
    )
    return base_dir / "kokoro_tts" / "saved_texts"


def resolve_library_dir(directory=None) -> Path:
    """Return the library directory, optionally overriding the default."""
    if directory is None:
        return get_library_dir()
    return Path(directory).expanduser()


def sanitize_title(title: str) -> str:
    """Convert a display title into a safe file name without extension."""
    cleaned = _INVALID_FILENAME_CHARS.sub(" ", title or "")
    cleaned = _WHITESPACE.sub(" ", cleaned).strip(" .")
    if cleaned.lower().endswith(".txt"):
        cleaned = cleaned[:-4].rstrip(" .")
    cleaned = cleaned[:_MAX_TITLE_CHARS].rstrip(" .")
    return cleaned or "Untitled"


def default_title(text: str, now: datetime | None = None) -> str:
    """Return a suggested title from the first line or a timestamp."""
    for line in (text or "").splitlines():
        candidate = _WHITESPACE.sub(" ", line).strip()
        if candidate:
            return candidate[:_MAX_TITLE_CHARS].rstrip() or "Untitled"
    moment = now or datetime.now()
    return f"Untitled {moment:%Y-%m-%d %H:%M:%S}"


def _entry_path(path, directory=None) -> Path:
    """Resolve and validate a path as a direct `.txt` child of the library."""
    root = resolve_library_dir(directory).resolve()
    candidate = Path(path).expanduser().resolve()
    if candidate.parent != root or candidate.suffix.lower() != ".txt":
        raise ValueError(f"Not a saved text in {root}: {path}")
    return candidate


def _unique_path(directory: Path, title: str) -> Path:
    base_name = sanitize_title(title)
    candidate = directory / f"{base_name}.txt"
    suffix = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = directory / f"{base_name} ({suffix}).txt"
        suffix += 1
    return candidate


def _write_text_atomic(target: Path, content: str) -> None:
    fd, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=".saving-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _find_identical_entry(content: str, directory: Path) -> Path | None:
    """Return an existing entry with the same content, if one exists."""
    for path in list_entries(directory):
        try:
            if path.read_text(encoding="utf-8") == content:
                return _entry_path(path, directory)
        except (OSError, UnicodeDecodeError):
            continue
    return None


def save_text(title: str, content: str, directory=None) -> Path:
    """Save text into the library and return the created or existing path."""
    if not content or not content.strip():
        raise ValueError("Cannot save empty text")

    library_dir = resolve_library_dir(directory)
    library_dir.mkdir(parents=True, exist_ok=True)
    library_dir = library_dir.resolve()

    existing = _find_identical_entry(content, library_dir)
    if existing is not None:
        return existing

    target = _unique_path(library_dir, title)
    _write_text_atomic(target, content)
    return _entry_path(target, library_dir)


def create_blank_entry(title: str = "Untitled", directory=None) -> Path:
    """Create a new empty saved text and return its path."""
    library_dir = resolve_library_dir(directory)
    library_dir.mkdir(parents=True, exist_ok=True)
    library_dir = library_dir.resolve()
    target = _unique_path(library_dir, title)
    _write_text_atomic(target, "")
    return _entry_path(target, library_dir)


def update_entry(path, content: str, title: str | None = None,
                 directory=None) -> Path:
    """Replace an entry's content, optionally renaming it first."""
    library_dir = resolve_library_dir(directory).resolve()
    entry = _entry_path(path, library_dir)
    if title is not None:
        base_name = sanitize_title(title)
        target = library_dir / f"{base_name}.txt"
        if target != entry:
            if target.exists() or target.is_symlink():
                raise FileExistsError(
                    f'A saved text named "{base_name}" already exists'
                )
            entry.rename(target)
            entry = target
    _write_text_atomic(entry, content)
    return _entry_path(entry, library_dir)


def list_entries(directory=None) -> list[Path]:
    """Return saved text files, newest first."""
    library_dir = resolve_library_dir(directory)
    try:
        entries = [
            path
            for path in library_dir.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() == ".txt"
        ]
    except FileNotFoundError:
        return []

    def sort_key(path: Path):
        try:
            modified = path.stat().st_mtime
        except OSError:
            modified = 0.0
        return (-modified, path.stem.casefold(), path.name)

    return sorted(entries, key=sort_key)


def load_text(path, directory=None) -> str:
    """Read one saved text from the library."""
    entry = _entry_path(path, directory)
    return entry.read_text(encoding="utf-8")


def rename_entry(path, new_title: str, directory=None) -> Path:
    """Rename a saved text without overwriting another entry."""
    library_dir = resolve_library_dir(directory).resolve()
    entry = _entry_path(path, library_dir)
    base_name = sanitize_title(new_title)
    target = library_dir / f"{base_name}.txt"
    if target == entry:
        return entry
    if target.exists() or target.is_symlink():
        raise FileExistsError(f'A saved text named "{base_name}" already exists')
    entry.rename(target)
    return _entry_path(target, library_dir)


def delete_entry(path, directory=None) -> None:
    """Delete one saved text from the library."""
    entry = _entry_path(path, directory)
    entry.unlink()
