"""PyQt6 interface and playback orchestration for Kokoro TTS."""

import json
import os
import threading
import subprocess
import queue
import signal
import re
from pathlib import Path

import numpy as np

from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont, QFontInfo, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QPushButton, QTextEdit, QSlider, QFrame,
    QFileDialog, QStatusBar, QMessageBox, QLineEdit,
    QMenuBar, QDialog, QDialogButtonBox, QFormLayout,
    QListWidget, QListWidgetItem, QInputDialog
)

from kokoro import KPipeline
from .audio import get_player_command, trim_silence
from .config import get_kokoro_device
from .library import (
    create_blank_entry, default_title, delete_entry, get_library_dir,
    list_entries, load_text, rename_entry, save_text, update_entry
)
from .voices import VOICES, VOICE_TRAITS

_SETTINGS_PATH = Path.home() / ".kokoro_tts_settings.json"
_DEVANAGARI_FONT_FAMILIES = (
    "Noto Sans Devanagari", "Noto Sans", "DejaVu Sans", "Ubuntu", "Inter"
)


def _text_font(size=11):
    """Return a QFont for the first installed Devanagari-capable family."""
    for family in _DEVANAGARI_FONT_FAMILIES:
        f = QFont(family, size)
        if f.exactMatch() or QFontInfo(f).family() == family:
            return f
    return QFont()


def _load_settings():
    """Load persisted UI settings from disk."""
    try:
        with open(_SETTINGS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_settings(settings):
    """Persist UI settings to disk."""
    try:
        with open(_SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=2)
    except Exception:
        pass


class _SettingsDialog(QDialog):
    """Dialog for setting the default voice model and other preferences."""

    def __init__(self, voices, voice_traits, current_default, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)

        form = QFormLayout()

        self.default_voice_cb = QComboBox()
        self.default_voice_label_to_id = {}
        for name, voice_id in voices.items():
            label = (
                f"{name} {voice_traits[voice_id]}"
                if voice_id in voice_traits
                else name
            )
            self.default_voice_cb.addItem(label, voice_id)
            self.default_voice_label_to_id[label] = voice_id
        if current_default in self.default_voice_label_to_id.values():
            for label, vid in self.default_voice_label_to_id.items():
                if vid == current_default:
                    self.default_voice_cb.setCurrentText(label)
                    break
        form.addRow("Default voice:", self.default_voice_cb)

        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_voice_id(self):
        return self.default_voice_cb.currentData()


class _Bridge(QObject):
    """Thread-safe bridge for UI updates from the generation thread."""

    status_changed = pyqtSignal(str)
    slider_changed = pyqtSignal(int)
    playback_finished = pyqtSignal()
    playback_error = pyqtSignal(str)
    play_button_enabled = pyqtSignal(bool)


class KokoroApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kokoro TTS")
        self.resize(900, 600)
        self.setMinimumSize(760, 450)

        self.pipelines = {}
        self.stop_event = threading.Event()
        self.current_process = None
        self.is_paused = False
        self.current_sentences = []
        self.player_command = get_player_command()

        self._settings = _load_settings()
        self._library_dir = get_library_dir()
        self._active_saved_path = None

        self._bridge = _Bridge()
        self._bridge.status_changed.connect(self._set_status)
        self._bridge.slider_changed.connect(self._set_slider_value)
        self._bridge.playback_finished.connect(self._on_playback_finished)
        self._bridge.playback_error.connect(self._on_playback_error)
        self._bridge.play_button_enabled.connect(self._set_play_button_enabled)

        self._build_ui()
        self._apply_settings()
        self._install_shortcuts()
        self.refresh_saved_texts()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Menu bar
        menu_bar = QMenuBar()
        self.setMenuBar(menu_bar)
        settings_menu = menu_bar.addMenu("&Settings")
        settings_action = settings_menu.addAction("Preferences…")
        settings_action.triggered.connect(self._open_settings)

        content = QHBoxLayout()
        content.setSpacing(10)
        content.addWidget(self._build_library_panel())

        editor = QWidget()
        layout = QVBoxLayout(editor)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # Voice row
        voice_row = QHBoxLayout()
        voice_label = QLabel("Voice:")
        voice_label.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        voice_row.addWidget(voice_label)

        self.voice_label_to_id = {
            f"{name} {VOICE_TRAITS[voice_id]}" if voice_id in VOICE_TRAITS else name: voice_id
            for name, voice_id in VOICES.items()
        }
        default_voice_label = next(
            name for name, voice_id in VOICES.items() if voice_id == "am_adam"
        )

        self.voice_filter = QLineEdit()
        self.voice_filter.setPlaceholderText("Filter voices…")
        self.voice_filter.setClearButtonEnabled(True)
        self.voice_filter.textChanged.connect(self._filter_voices)
        voice_row.addWidget(self.voice_filter)

        self.voice_cb = QComboBox()
        self.voice_cb.addItems(list(self.voice_label_to_id))
        self.voice_cb.setCurrentText(default_voice_label)
        self.voice_cb.setMinimumWidth(320)
        voice_row.addWidget(self.voice_cb)
        voice_row.addStretch()
        layout.addLayout(voice_row)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(sep)

        # Text area
        self.text_area = QTextEdit()
        self.text_area.setFont(_text_font(11))
        self.text_area.setAcceptRichText(False)
        layout.addWidget(self.text_area, stretch=1)

        # Transport buttons
        transport = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.play_btn.clicked.connect(self.play_text)
        transport.addWidget(self.play_btn)

        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.clicked.connect(self.pause_playback)
        transport.addWidget(self.pause_btn)

        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.clicked.connect(self.stop_playback)
        transport.addWidget(self.stop_btn)

        transport.addSpacing(20)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_text)
        transport.addWidget(self.clear_btn)

        self.paste_btn = QPushButton("Paste")
        self.paste_btn.clicked.connect(self.paste_clipboard)
        transport.addWidget(self.paste_btn)

        self.upload_btn = QPushButton("Upload File")
        self.upload_btn.clicked.connect(self.upload_file)
        transport.addWidget(self.upload_btn)

        self.save_btn = QPushButton("Save Text")
        self.save_btn.clicked.connect(self.save_current_text)
        transport.addWidget(self.save_btn)

        transport.addStretch()
        layout.addLayout(transport)

        # Seek row
        seek_row = QHBoxLayout()
        seek_label = QLabel("Seek:")
        seek_row.addWidget(seek_label)

        self.seek_prev_btn = QPushButton("⏪")
        self.seek_prev_btn.setFixedWidth(32)
        self.seek_prev_btn.clicked.connect(self.seek_prev)
        seek_row.addWidget(self.seek_prev_btn)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.valueChanged.connect(self._on_slider_value_changed)
        seek_row.addWidget(self.seek_slider, stretch=1)

        self.seek_next_btn = QPushButton("⏩")
        self.seek_next_btn.setFixedWidth(32)
        self.seek_next_btn.clicked.connect(self.seek_next)
        seek_row.addWidget(self.seek_next_btn)

        layout.addLayout(seek_row)
        content.addWidget(editor, stretch=1)
        root.addLayout(content, stretch=1)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

    def _build_library_panel(self):
        panel = QFrame()
        panel.setFrameShape(QFrame.Shape.StyledPanel)
        panel.setMinimumWidth(190)
        panel.setMaximumWidth(240)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(4)
        heading = QLabel("Saved Texts")
        heading.setStyleSheet("font-weight: 600;")
        header.addWidget(heading)
        header.addStretch()

        self.add_saved_btn = QPushButton("+")
        self.add_saved_btn.setFixedSize(24, 24)
        self.add_saved_btn.setToolTip("New blank text")
        self.add_saved_btn.clicked.connect(self.create_new_saved_text)
        header.addWidget(self.add_saved_btn)
        layout.addLayout(header)

        self.saved_list = QListWidget()
        self.saved_list.itemClicked.connect(
            lambda _item: self.open_selected_saved()
        )
        self.saved_list.itemSelectionChanged.connect(
            self._update_library_buttons
        )
        layout.addWidget(self.saved_list, stretch=1)

        buttons = QHBoxLayout()
        buttons.setSpacing(4)
        self.rename_saved_btn = QPushButton("Rename")
        self.rename_saved_btn.clicked.connect(self.rename_selected_saved)
        buttons.addWidget(self.rename_saved_btn)

        self.delete_saved_btn = QPushButton("Delete")
        self.delete_saved_btn.clicked.connect(self.delete_selected_saved)
        buttons.addWidget(self.delete_saved_btn)
        layout.addLayout(buttons)
        self._update_library_buttons()
        return panel

    # ------------------------------------------------------------------
    # Settings / shortcuts
    # ------------------------------------------------------------------

    def _apply_settings(self):
        # Prefer explicit default voice, fall back to last-used voice, then am_adam
        default_voice = self._settings.get("default_voice")
        last_voice = self._settings.get("voice")
        startup_voice = default_voice or last_voice or "am_adam"

        if startup_voice in self.voice_label_to_id.values():
            for label, vid in self.voice_label_to_id.items():
                if vid == startup_voice:
                    self.voice_cb.setCurrentText(label)
                    break

        text = self._settings.get("text", "")
        if text:
            self.text_area.setPlainText(text)

        geometry = self._settings.get("geometry")
        if geometry:
            self.restoreGeometry(geometry.encode("latin-1"))

    def _save_current_settings(self):
        self._settings["voice"] = self.voice_label_to_id.get(
            self.voice_cb.currentText()
        )
        self._settings["text"] = self.text_area.toPlainText()
        self._settings["geometry"] = self.saveGeometry().data().decode("latin-1")
        _save_settings(self._settings)

    def _install_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_play_pause)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.stop_playback)
        QShortcut(QKeySequence.StandardKey.Paste, self, self.paste_clipboard)
        QShortcut(QKeySequence.StandardKey.Open, self, self.upload_file)

    def _toggle_play_pause(self):
        if self.current_process:
            self.pause_playback()
        else:
            self.play_text()

    def _open_settings(self):
        default_voice = self._settings.get("default_voice")
        dialog = _SettingsDialog(
            VOICES, VOICE_TRAITS, default_voice, self
        )
        if dialog.exec():
            selected = dialog.selected_voice_id()
            self._settings["default_voice"] = selected
            _save_settings(self._settings)
            # Apply the new default voice to the combo box
            for label, vid in self.voice_label_to_id.items():
                if vid == selected:
                    self.voice_cb.setCurrentText(label)
                    break
            self._set_status(f"Default voice set to {selected}")

    # ------------------------------------------------------------------
    # Voice filter
    # ------------------------------------------------------------------

    def _filter_voices(self, text):
        text = text.lower().strip()
        self.voice_cb.clear()
        for name, voice_id in VOICES.items():
            label = (
                f"{name} {VOICE_TRAITS[voice_id]}"
                if voice_id in VOICE_TRAITS
                else name
            )
            if not text or text in label.lower() or text in voice_id.lower():
                self.voice_cb.addItem(label, voice_id)
        if self.voice_cb.count() > 0:
            self.voice_cb.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Thread-safe UI helpers
    # ------------------------------------------------------------------

    def _set_status(self, text):
        self.status_bar.showMessage(text)

    def _set_slider_value(self, val):
        self.seek_slider.setValue(val)

    def _set_play_button_enabled(self, enabled):
        self.play_btn.setEnabled(enabled)

    def _on_playback_finished(self):
        self.play_btn.setEnabled(True)
        self.status_bar.showMessage("Ready")

    def _on_playback_error(self, err):
        self.play_btn.setEnabled(True)
        self.status_bar.showMessage(f"Error: {err}")
        QMessageBox.critical(self, "Playback error", str(err))

    # ------------------------------------------------------------------
    # Text helpers
    # ------------------------------------------------------------------

    def clear_text(self):
        self.text_area.clear()
        self._active_saved_path = None

    def paste_clipboard(self):
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        if text:
            cursor = self.text_area.textCursor()
            cursor.insertText(text)
            self._set_status("Pasted from clipboard")
        else:
            self._set_status("Clipboard is empty or contains no text")

    def upload_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select a Text File", "",
            "Text Files (*.txt);;All Files (*)"
        )
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.text_area.setPlainText(content)
                self._active_saved_path = None
                self._set_status(f"Loaded {os.path.basename(path)}")
            except Exception as e:
                self._set_status("Error loading file")
                print(f"Error loading file: {e}")

    # ------------------------------------------------------------------
    # Saved text library
    # ------------------------------------------------------------------

    def refresh_saved_texts(self, select_path=None):
        self.saved_list.clear()
        try:
            entries = list_entries(self._library_dir)
        except OSError as e:
            entries = []
            self._set_status(f"Could not read saved texts: {e}")

        selected_item = None
        selected_resolved = (
            Path(select_path).resolve() if select_path is not None else None
        )
        for path in entries:
            item = QListWidgetItem(path.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            item.setToolTip(str(path))
            self.saved_list.addItem(item)
            if selected_resolved is not None and path.resolve() == selected_resolved:
                selected_item = item

        if selected_item is not None:
            self.saved_list.setCurrentItem(selected_item)
        self._update_library_buttons()

    def _selected_saved_path(self):
        item = self.saved_list.currentItem()
        if item is None:
            return None
        data = item.data(Qt.ItemDataRole.UserRole)
        return Path(data) if data else None

    def _update_library_buttons(self):
        enabled = self.saved_list.currentItem() is not None
        self.rename_saved_btn.setEnabled(enabled)
        self.delete_saved_btn.setEnabled(enabled)

    def create_new_saved_text(self):
        try:
            path = create_blank_entry("Untitled", directory=self._library_dir)
        except (OSError, ValueError) as e:
            self._set_status("Error creating new text")
            QMessageBox.critical(self, "New text error", str(e))
            return

        self._active_saved_path = path.resolve()
        self.refresh_saved_texts(select_path=path)
        self.text_area.clear()
        self._set_status(f'Created "{path.stem}"')

    def save_current_text(self):
        text = self.text_area.toPlainText()
        if not text.strip():
            self._set_status("Nothing to save")
            return

        active_path = self._active_saved_path
        if active_path is not None and not active_path.exists():
            active_path = None
            self._active_saved_path = None

        suggested = (
            active_path.stem if active_path is not None else default_title(text)
        )
        title, ok = QInputDialog.getText(
            self, "Save Text", "Title:", QLineEdit.EchoMode.Normal, suggested
        )
        if not ok:
            return
        title = title.strip() or suggested

        if active_path is not None:
            try:
                path = update_entry(
                    active_path, text, title=title, directory=self._library_dir
                )
            except FileExistsError as e:
                self._set_status("A saved text with that title already exists")
                QMessageBox.warning(self, "Save error", str(e))
                return
            except FileNotFoundError:
                self._active_saved_path = None
                active_path = None
            except (OSError, ValueError) as e:
                self._set_status("Error saving text")
                QMessageBox.critical(self, "Save error", str(e))
                return
            else:
                self._active_saved_path = path.resolve()
                self.refresh_saved_texts(select_path=path)
                self._set_status(f'Saved "{path.stem}"')
                return

        try:
            existing_paths = {
                entry.resolve() for entry in list_entries(self._library_dir)
            }
        except OSError:
            existing_paths = set()

        try:
            path = save_text(title, text, directory=self._library_dir)
        except (OSError, ValueError) as e:
            self._set_status("Error saving text")
            QMessageBox.critical(self, "Save error", str(e))
            return

        self._active_saved_path = path.resolve()
        self.refresh_saved_texts(select_path=path)
        if path.resolve() in existing_paths:
            self._set_status(f'Already saved as "{path.stem}"')
        else:
            self._set_status(f'Saved "{path.stem}"')

    def _load_saved_path(self, path):
        try:
            text = load_text(path, directory=self._library_dir)
        except (OSError, ValueError) as e:
            self._set_status("Error opening saved text")
            QMessageBox.critical(self, "Open error", str(e))
            self.refresh_saved_texts()
            return False

        self.text_area.setPlainText(text)
        self._active_saved_path = path.resolve()
        self._set_status(f'Opened "{path.stem}"')
        return True

    def open_selected_saved(self):
        path = self._selected_saved_path()
        if path is not None:
            self._load_saved_path(path)

    def rename_selected_saved(self):
        path = self._selected_saved_path()
        if path is None:
            return

        current_title = path.stem
        new_title, ok = QInputDialog.getText(
            self, "Rename Saved Text", "New title:",
            QLineEdit.EchoMode.Normal, current_title
        )
        if not ok:
            return
        if not new_title.strip():
            self._set_status("Title cannot be empty")
            return

        try:
            new_path = rename_entry(
                path, new_title, directory=self._library_dir
            )
        except FileExistsError as e:
            self._set_status("A saved text with that title already exists")
            QMessageBox.warning(self, "Rename error", str(e))
            return
        except (OSError, ValueError) as e:
            self._set_status("Error renaming saved text")
            QMessageBox.critical(self, "Rename error", str(e))
            self.refresh_saved_texts(select_path=path)
            return

        if (
            self._active_saved_path is not None
            and self._active_saved_path.resolve() == path.resolve()
        ):
            self._active_saved_path = new_path.resolve()

        self.refresh_saved_texts(select_path=new_path)
        if new_path.resolve() == path.resolve():
            self._set_status("Title unchanged")
        else:
            self._set_status(f'Renamed to "{new_path.stem}"')

    def delete_selected_saved(self):
        path = self._selected_saved_path()
        if path is None:
            return

        answer = QMessageBox.question(
            self,
            "Delete Saved Text",
            f'Delete "{path.stem}"?\n\nThis cannot be undone.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            delete_entry(path, directory=self._library_dir)
        except (OSError, ValueError) as e:
            self._set_status("Error deleting saved text")
            QMessageBox.critical(self, "Delete error", str(e))
            self.refresh_saved_texts()
            return

        if (
            self._active_saved_path is not None
            and self._active_saved_path.resolve() == path.resolve()
        ):
            self._active_saved_path = None

        self.refresh_saved_texts()
        self._set_status(f'Deleted "{path.stem}"')

    # ------------------------------------------------------------------
    # Playback control
    # ------------------------------------------------------------------

    def stop_playback(self):
        self.stop_event.set()
        proc = self.current_process
        if proc:
            try:
                proc.terminate()
            except Exception:
                pass
        self._set_status("Stopped")
        self.play_btn.setEnabled(True)

    def pause_playback(self):
        proc = self.current_process
        if not proc:
            return
        if self.is_paused:
            os.kill(proc.pid, signal.SIGCONT)
            self.is_paused = False
            self.pause_btn.setText("⏸ Pause")
            self._set_status("Resumed")
        else:
            os.kill(proc.pid, signal.SIGSTOP)
            self.is_paused = True
            self.pause_btn.setText("▶ Resume")
            self._set_status("Paused")

    # ------------------------------------------------------------------
    # Seeking
    # ------------------------------------------------------------------

    def _on_slider_value_changed(self, val):
        pass

    def seek_prev(self):
        if not self.current_sentences:
            return
        new_index = max(0, self.seek_slider.value() - 1)
        self.seek_slider.setValue(new_index)
        self._perform_seek(new_index)

    def seek_next(self):
        if not self.current_sentences:
            return
        new_index = min(len(self.current_sentences) - 1, self.seek_slider.value() + 1)
        self.seek_slider.setValue(new_index)
        self._perform_seek(new_index)

    def _perform_seek(self, new_index):
        if not self.current_sentences or new_index >= len(self.current_sentences):
            return
        if self.current_process:
            self.stop_playback()
        QApplication.processEvents()
        self.play_text(start_index=new_index)

    # ------------------------------------------------------------------
    # Play
    # ------------------------------------------------------------------

    def play_text(self, start_index=0):
        text = self.text_area.toPlainText().strip()
        if not text:
            return

        text = " ".join(text.split())

        if start_index == 0:
            self.current_sentences = [
                s.strip()
                for s in re.split(r'(?<=[.!?])\s+', text)
                if s.strip()
            ]
            if not self.current_sentences:
                self.current_sentences = [text]

            self.seek_slider.setRange(0, max(1, len(self.current_sentences) - 1))
            self.seek_slider.setValue(0)

        self.play_btn.setEnabled(False)
        self.stop_event.clear()
        self.is_paused = False
        self.pause_btn.setText("⏸ Pause")

        voice_id = self.voice_label_to_id[self.voice_cb.currentText()]
        lang_code = voice_id[0]

        threading.Thread(
            target=self._generation_thread,
            args=(lang_code, voice_id, start_index),
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # Background generation + playback
    # ------------------------------------------------------------------

    def _generation_thread(self, lang_code, voice_id, start_index):
        try:
            pipeline = self.get_pipeline(lang_code)
            self._bridge.status_changed.emit("Generating…")

            text_subset = self.current_sentences[start_index:]
            generator = pipeline(
                text_subset, voice=voice_id
            )

            audio_queue = queue.Queue(maxsize=12)

            proc = subprocess.Popen(self.player_command, stdin=subprocess.PIPE)
            self.current_process = proc

            def playback_worker():
                total = len(self.current_sentences)
                while not self.stop_event.is_set():
                    try:
                        item = audio_queue.get(block=True, timeout=0.2)
                    except queue.Empty:
                        continue
                    if item is None:
                        break
                    audio_np, idx = item
                    abs_idx = start_index + idx

                    self._bridge.slider_changed.emit(abs_idx)
                    self._bridge.status_changed.emit(
                        f"Sentence {abs_idx + 1}/{total}"
                    )

                    try:
                        proc.stdin.write(audio_np.tobytes())
                        proc.stdin.flush()
                    except Exception:
                        break

                try:
                    proc.stdin.close()
                except Exception:
                    pass

            player_thread = threading.Thread(target=playback_worker, daemon=True)
            player_thread.start()

            for i, (_gs, _ps, audio) in enumerate(generator):
                if self.stop_event.is_set():
                    break

                audio_np = audio.numpy() if hasattr(audio, "numpy") else np.asarray(audio, dtype=np.float32)
                audio_np = trim_silence(audio_np)

                while not self.stop_event.is_set():
                    try:
                        audio_queue.put((audio_np, i), timeout=0.1)
                        break
                    except queue.Full:
                        continue

            while not self.stop_event.is_set():
                try:
                    audio_queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

            if not self.stop_event.is_set():
                player_thread.join()
                try:
                    proc.wait()
                except Exception:
                    pass

            self.current_process = None

            if not self.stop_event.is_set():
                self._bridge.playback_finished.emit()

        except Exception as e:
            self._bridge.playback_error.emit(str(e))
            print(f"Error: {e}")
        finally:
            self._bridge.play_button_enabled.emit(True)

    def get_pipeline(self, lang_code):
        if lang_code not in self.pipelines:
            self._bridge.status_changed.emit(f"Loading {lang_code.upper()} model…")
            device = get_kokoro_device()
            pipeline_options = {} if device == "auto" else {"device": device}
            self.pipelines[lang_code] = KPipeline(
                lang_code=lang_code,
                **pipeline_options,
            )
        return self.pipelines[lang_code]

    # ------------------------------------------------------------------
    # Window events
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        self.stop_playback()
        self._save_current_settings()
        super().closeEvent(event)
