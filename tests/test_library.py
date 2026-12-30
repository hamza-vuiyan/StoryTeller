"""Tests for the saved-text library."""

import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from kokoro_tts.library import (
    create_blank_entry,
    default_title,
    delete_entry,
    get_library_dir,
    list_entries,
    load_text,
    rename_entry,
    sanitize_title,
    save_text,
    update_entry,
)


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.library_dir = Path(self._tmp.name).resolve() / "saved_texts"

    def test_save_load_list_and_delete(self):
        path = save_text("My Notes", "hello\nworld", self.library_dir)

        self.assertEqual(path.name, "My Notes.txt")
        self.assertEqual(load_text(path, self.library_dir), "hello\nworld")
        self.assertEqual(list_entries(self.library_dir), [path])

        delete_entry(path, self.library_dir)

        self.assertFalse(path.exists())
        self.assertEqual(list_entries(self.library_dir), [])

    def test_duplicate_titles_get_unique_names(self):
        first = save_text("Note", "first", self.library_dir)
        second = save_text("Note", "second", self.library_dir)

        self.assertEqual(first.name, "Note.txt")
        self.assertEqual(second.name, "Note (2).txt")
        self.assertEqual(load_text(first, self.library_dir), "first")
        self.assertEqual(load_text(second, self.library_dir), "second")

    def test_saving_identical_content_reuses_existing_entry(self):
        first = save_text("Note", "same text", self.library_dir)
        second = save_text("Note", "same text", self.library_dir)
        renamed = save_text("Another title", "same text", self.library_dir)

        self.assertEqual(second, first)
        self.assertEqual(renamed, first)
        self.assertEqual(list_entries(self.library_dir), [first])

    def test_create_blank_entry_and_update(self):
        blank = create_blank_entry("Untitled", self.library_dir)
        self.assertEqual(blank.name, "Untitled.txt")
        self.assertEqual(load_text(blank, self.library_dir), "")

        second = create_blank_entry("Untitled", self.library_dir)
        self.assertEqual(second.name, "Untitled (2).txt")

        updated = update_entry(
            blank, "first draft", title="Draft", directory=self.library_dir
        )
        self.assertEqual(updated.name, "Draft.txt")
        self.assertFalse(blank.exists())
        self.assertEqual(load_text(updated, self.library_dir), "first draft")

        same = update_entry(updated, "second draft", directory=self.library_dir)
        self.assertEqual(same, updated)
        self.assertEqual(load_text(updated, self.library_dir), "second draft")

        with self.assertRaises(FileExistsError):
            update_entry(
                updated, "replacement", title="Untitled (2)",
                directory=self.library_dir
            )
        self.assertEqual(load_text(updated, self.library_dir), "second draft")

    def test_title_sanitizing_and_unicode(self):
        self.assertEqual(sanitize_title("  diary.txt  "), "diary")
        self.assertEqual(sanitize_title("नमस्ते / notes?"), "नमस्ते notes")
        self.assertEqual(sanitize_title("..."), "Untitled")

        path = save_text("नमस्ते नोट्स", "नमस्ते दुनिया", self.library_dir)
        self.assertEqual(path.name, "नमस्ते नोट्स.txt")
        self.assertEqual(load_text(path, self.library_dir), "नमस्ते दुनिया")

    def test_default_title(self):
        self.assertEqual(
            default_title("\n  first   line\nsecond line"),
            "first line",
        )
        moment = datetime(2026, 1, 2, 3, 4, 5)
        self.assertEqual(
            default_title("   \n", now=moment),
            "Untitled 2026-01-02 03:04:05",
        )

    def test_rename_entry_keeps_content_and_handles_collisions(self):
        path = save_text("Old Title", "body text", self.library_dir)
        renamed = rename_entry(path, "New Title", self.library_dir)

        self.assertEqual(renamed.name, "New Title.txt")
        self.assertFalse(path.exists())
        self.assertEqual(load_text(renamed, self.library_dir), "body text")
        self.assertEqual(list_entries(self.library_dir), [renamed])
        self.assertEqual(
            rename_entry(renamed, "New Title", self.library_dir), renamed
        )

        other = save_text("Other", "other body", self.library_dir)
        with self.assertRaises(FileExistsError):
            rename_entry(other, "New Title", self.library_dir)
        self.assertTrue(other.exists())
        self.assertEqual(load_text(other, self.library_dir), "other body")

        safe = rename_entry(renamed, "../escaped", self.library_dir)
        self.assertEqual(safe.parent, self.library_dir)
        self.assertEqual(safe.name, "escaped.txt")

    def test_rejects_empty_text(self):
        with self.assertRaises(ValueError):
            save_text("Empty", "   \n", self.library_dir)

    def test_rejects_paths_outside_library_or_non_txt(self):
        outside = Path(self._tmp.name) / "outside.txt"
        outside.write_text("secret", encoding="utf-8")

        with self.assertRaises(ValueError):
            load_text(outside, self.library_dir)
        with self.assertRaises(ValueError):
            delete_entry(outside, self.library_dir)
        self.assertTrue(outside.exists())

        self.library_dir.mkdir(parents=True)
        wrong_suffix = self.library_dir / "notes.json"
        wrong_suffix.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_text(wrong_suffix, self.library_dir)
        self.assertEqual(list_entries(self.library_dir), [])

    def test_list_entries_newest_first(self):
        older = save_text("Older", "old", self.library_dir)
        newer = save_text("Newer", "new", self.library_dir)
        os.utime(older, (1000, 1000))
        os.utime(newer, (2000, 2000))

        self.assertEqual(list_entries(self.library_dir), [newer, older])

    def test_get_library_dir_respects_xdg_data_home(self):
        with mock.patch.dict(
            os.environ, {"XDG_DATA_HOME": "/tmp/xdg-test"}, clear=False
        ):
            self.assertEqual(
                get_library_dir(),
                Path("/tmp/xdg-test/kokoro_tts/saved_texts"),
            )


if __name__ == "__main__":
    unittest.main()
