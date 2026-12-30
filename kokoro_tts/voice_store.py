"""Persistent installed-voice list and display-name aliases."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .voices import STARTER_VOICE_IDS, VOICE_NAMES, voice_label

_HF_REPO_ID = "hexgrad/Kokoro-82M"


def get_voice_store_path() -> Path:
    """Return the JSON file used to persist installed voice settings."""
    data_home = os.environ.get("XDG_DATA_HOME")
    base_dir = (
        Path(data_home).expanduser()
        if data_home
        else Path.home() / ".local" / "share"
    )
    return base_dir / "kokoro_tts" / "voices.json"


class VoiceStore:
    """Manage installed built-in voices and their display-name aliases."""

    def __init__(self, path=None, initial_voice=None):
        self.path = (
            Path(path).expanduser() if path is not None else get_voice_store_path()
        )
        self._installed: list[str] = []
        self._aliases: dict[str, str] = {}
        self._load(initial_voice)

    def _load(self, initial_voice):
        data = None
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            data = None

        if isinstance(data, dict):
            installed = []
            raw_installed = data.get("installed")
            if isinstance(raw_installed, list):
                for voice_id in raw_installed:
                    if (
                        isinstance(voice_id, str)
                        and voice_id in VOICE_NAMES
                        and voice_id not in installed
                    ):
                        installed.append(voice_id)

            aliases = {}
            raw_aliases = data.get("aliases")
            if isinstance(raw_aliases, dict):
                for voice_id, name in raw_aliases.items():
                    if (
                        voice_id in installed
                        and isinstance(name, str)
                    ):
                        cleaned = " ".join(name.split())
                        if cleaned and cleaned != VOICE_NAMES[voice_id]:
                            aliases[voice_id] = cleaned

            if installed:
                self._installed = installed
                self._aliases = aliases
                return

        seeds = list(STARTER_VOICE_IDS)
        if initial_voice in VOICE_NAMES and initial_voice not in seeds:
            seeds.append(initial_voice)
        self._installed = seeds
        self._aliases = {}
        try:
            self._save()
        except OSError:
            pass

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "installed": list(self._installed),
            "aliases": dict(self._aliases),
        }
        fd, temp_name = tempfile.mkstemp(
            dir=self.path.parent, prefix=".voices-", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.replace(temp_name, self.path)
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    @property
    def installed_ids(self) -> list[str]:
        return list(self._installed)

    @property
    def catalog_ids(self) -> list[str]:
        return list(VOICE_NAMES)

    @property
    def available_ids(self) -> list[str]:
        return [
            voice_id for voice_id in VOICE_NAMES
            if voice_id not in self._installed
        ]

    def is_installed(self, voice_id: str) -> bool:
        return voice_id in self._installed

    def display_name(self, voice_id: str) -> str:
        if voice_id not in VOICE_NAMES:
            raise KeyError(voice_id)
        return self._aliases.get(voice_id, VOICE_NAMES[voice_id])

    def default_name(self, voice_id: str) -> str:
        if voice_id not in VOICE_NAMES:
            raise KeyError(voice_id)
        return VOICE_NAMES[voice_id]

    def label(self, voice_id: str) -> str:
        return voice_label(self.display_name(voice_id), voice_id)

    def install(self, voice_id: str) -> bool:
        if voice_id not in VOICE_NAMES:
            raise ValueError(f"Unknown voice: {voice_id}")
        if voice_id in self._installed:
            return False
        self._installed.append(voice_id)
        self._aliases.pop(voice_id, None)
        self._save()
        return True

    def remove(self, voice_id: str) -> bool:
        if voice_id not in self._installed:
            raise ValueError("Voice is not installed")
        if len(self._installed) <= 1:
            raise ValueError("At least one voice must remain installed")
        self._installed.remove(voice_id)
        self._aliases.pop(voice_id, None)
        self._save()
        return True

    def rename(self, voice_id: str, new_name: str) -> str:
        if voice_id not in VOICE_NAMES:
            raise ValueError(f"Unknown voice: {voice_id}")
        if voice_id not in self._installed:
            raise ValueError("Voice is not installed")
        cleaned = " ".join((new_name or "").split())
        if not cleaned:
            raise ValueError("Voice name cannot be empty")
        if len(cleaned) > 80:
            raise ValueError("Voice name must be 80 characters or fewer")

        for other_id in VOICE_NAMES:
            if other_id == voice_id:
                continue
            if self.display_name(other_id).casefold() == cleaned.casefold():
                raise ValueError(f'A voice named "{cleaned}" already exists')

        if cleaned == VOICE_NAMES[voice_id]:
            self._aliases.pop(voice_id, None)
        else:
            self._aliases[voice_id] = cleaned
        self._save()
        return cleaned


def delete_cached_voice(
    voice_id: str, repo_id: str = _HF_REPO_ID
) -> bool:
    """Delete cached .pt file(s) for a voice from the Hugging Face cache.

    Returns True if at least one cached voice snapshot file was removed.
    Shared model files and other cached voices are left untouched.
    """
    try:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
    except Exception:
        return False

    target_files = []
    referenced_blobs = set()
    expected_name = f"{voice_id}.pt"

    for repo in cache_info.repos:
        for revision in repo.revisions:
            for file_info in revision.files:
                file_path = Path(file_info.file_path)
                is_target = (
                    repo.repo_id == repo_id
                    and file_info.file_name == expected_name
                    and file_path.parent.name == "voices"
                )
                if is_target:
                    target_files.append(file_info)
                elif getattr(file_info, "blob_path", None):
                    referenced_blobs.add(Path(file_info.blob_path))

    if not target_files:
        return False

    removed = False
    blobs_to_delete = set()
    for file_info in target_files:
        try:
            Path(file_info.file_path).unlink()
            removed = True
        except FileNotFoundError:
            pass
        except OSError:
            continue

        blob_path = getattr(file_info, "blob_path", None)
        if blob_path and Path(blob_path) not in referenced_blobs:
            blobs_to_delete.add(Path(blob_path))

    for blob_path in blobs_to_delete:
        try:
            blob_path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass

    return removed
