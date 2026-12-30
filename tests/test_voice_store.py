"""Tests for the installed-voice store and cache cleanup."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from kokoro_tts.voice_store import (
    VoiceStore,
    delete_cached_voice,
    get_voice_store_path,
)
from kokoro_tts.voices import VOICE_NAMES


class VoiceStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "voices.json"

    def test_first_run_seeds_starter_set_and_existing_voice(self):
        store = VoiceStore(self.path, initial_voice="jf_alpha")

        self.assertEqual(
            store.installed_ids, ["am_adam", "af_heart", "jf_alpha"]
        )
        self.assertTrue(self.path.exists())
        self.assertEqual(json.loads(self.path.read_text())["installed"],
                         ["am_adam", "af_heart", "jf_alpha"])

    def test_install_rename_persistence_and_delete_reset(self):
        store = VoiceStore(self.path)
        self.assertTrue(store.install("af_bella"))
        self.assertFalse(store.install("af_bella"))
        self.assertTrue(store.is_installed("af_bella"))

        store.rename("af_heart", "My Heart")
        self.assertEqual(store.display_name("af_heart"), "My Heart")
        self.assertIn("❤️", store.label("af_heart"))

        reloaded = VoiceStore(self.path, initial_voice="jf_alpha")
        self.assertEqual(reloaded.display_name("af_heart"), "My Heart")
        self.assertNotIn("jf_alpha", reloaded.installed_ids)

        reloaded.remove("af_heart")
        self.assertNotIn("af_heart", reloaded.installed_ids)
        reloaded.install("af_heart")
        self.assertEqual(reloaded.display_name("af_heart"),
                         VOICE_NAMES["af_heart"])

    def test_cannot_remove_last_installed_voice(self):
        store = VoiceStore(self.path)
        store.remove("am_adam")
        with self.assertRaises(ValueError):
            store.remove("af_heart")
        self.assertEqual(store.installed_ids, ["af_heart"])

    def test_rename_validation_and_reset_to_default(self):
        store = VoiceStore(self.path)
        with self.assertRaises(ValueError):
            store.rename("af_heart", "   ")
        with self.assertRaises(ValueError):
            store.rename("af_heart", "American Male - Adam")
        with self.assertRaises(ValueError):
            store.rename("af_heart", "x" * 81)
        with self.assertRaises(ValueError):
            store.rename("af_bella", "Not Installed")

        store.rename("af_heart", "Custom Name")
        store.rename("af_heart", VOICE_NAMES["af_heart"])
        self.assertEqual(store.display_name("af_heart"),
                         VOICE_NAMES["af_heart"])

    def test_corrupt_state_file_falls_back_to_starter(self):
        self.path.write_text("{broken", encoding="utf-8")
        store = VoiceStore(self.path)
        self.assertEqual(store.installed_ids, ["am_adam", "af_heart"])
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved["installed"], ["am_adam", "af_heart"])

    def test_get_voice_store_path_respects_xdg_data_home(self):
        with mock.patch.dict(
            os.environ, {"XDG_DATA_HOME": "/tmp/xdg-voices"}, clear=False
        ):
            self.assertEqual(
                get_voice_store_path(),
                Path("/tmp/xdg-voices/kokoro_tts/voices.json"),
            )


class CacheDeletionTests(unittest.TestCase):
    def _make_cache_info(self, root):
        repo_root = root / "models--hexgrad--Kokoro-82M"
        voices_dir = repo_root / "snapshots" / "rev1" / "voices"
        blobs_dir = repo_root / "blobs"
        voices_dir.mkdir(parents=True)
        blobs_dir.mkdir(parents=True)

        target_blob = blobs_dir / "target-blob"
        target_blob.write_text("heart voice", encoding="utf-8")
        target_file = voices_dir / "af_heart.pt"
        target_file.symlink_to(target_blob)

        other_blob = blobs_dir / "other-blob"
        other_blob.write_text("other voice", encoding="utf-8")
        other_file = voices_dir / "am_adam.pt"
        other_file.symlink_to(other_blob)

        target_info = SimpleNamespace(
            file_name="af_heart.pt",
            file_path=target_file,
            blob_path=target_blob,
        )
        other_info = SimpleNamespace(
            file_name="am_adam.pt",
            file_path=other_file,
            blob_path=other_blob,
        )
        info = SimpleNamespace(
            repos=[
                SimpleNamespace(
                    repo_id="hexgrad/Kokoro-82M",
                    revisions=[SimpleNamespace(
                        files=[target_info, other_info]
                    )],
                )
            ]
        )
        return info, target_file, target_blob, other_file, other_blob

    def test_delete_cached_voice_removes_only_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info, target_file, target_blob, other_file, other_blob = (
                self._make_cache_info(root)
            )
            with mock.patch("huggingface_hub.scan_cache_dir", return_value=info):
                removed = delete_cached_voice("af_heart")

            self.assertTrue(removed)
            self.assertFalse(target_file.exists())
            self.assertFalse(target_blob.exists())
            self.assertTrue(other_file.exists())
            self.assertTrue(other_blob.exists())

            with mock.patch("huggingface_hub.scan_cache_dir", return_value=info):
                self.assertFalse(delete_cached_voice("af_heart"))

    def test_shared_blob_is_kept_while_another_voice_uses_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            info, target_file, target_blob, other_file, _ = (
                self._make_cache_info(root)
            )
            other_file.unlink()
            other_file.symlink_to(target_blob)
            info.repos[0].revisions[0].files[1].blob_path = target_blob

            with mock.patch("huggingface_hub.scan_cache_dir", return_value=info):
                removed = delete_cached_voice("af_heart")

            self.assertTrue(removed)
            self.assertFalse(target_file.exists())
            self.assertTrue(other_file.exists())
            self.assertTrue(target_blob.exists())


if __name__ == "__main__":
    unittest.main()
