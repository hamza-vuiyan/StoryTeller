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
    QListWidget, QListWidgetItem, QInputDialog, QTabWidget
)

from kokoro import KPipeline
from .audio import get_player_command, trim_silence
from .config import get_kokoro_device
from .library import (
    create_blank_entry, default_title, delete_entry, get_library_dir,
    list_entries, load_text, rename_entry, save_text, update_entry
)
from .voice_store import VoiceStore, delete_cached_voice
from .voices import (
    DEFAULT_VOICE_ID, language_code_for, language_label_for
)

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

    def __init__(self, voice_store, current_default, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)

        form = QFormLayout()

        self.default_voice_cb = QComboBox()
        for voice_id in voice_store.installed_ids:
            self.default_voice_cb.addItem(
                voice_store.label(voice_id), voice_id
            )
        index = self.default_voice_cb.findData(current_default)
        if index >= 0:
            self.default_voice_cb.setCurrentIndex(index)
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


class _ManageVoicesDialog(QDialog):
    """Manage installed voices, their display names, and full catalog."""

    voices_changed = pyqtSignal()
    voice_deleted = pyqtSignal(str)

    def __init__(self, voice_store, parent=None):
        super().__init__(parent)
        self.voice_store = voice_store
        self.setWindowTitle("Manage Voices")
        self.resize(620, 480)
        self.setMinimumSize(520, 380)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        self._build_installed_tab()
        self._build_catalog_tab()

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.accept)
        layout.addWidget(buttons)

        self._refresh_installed()
        self._refresh_catalog()

    def _build_installed_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.installed_filter = QLineEdit()
        self.installed_filter.setPlaceholderText("Filter installed voices…")
        self.installed_filter.setClearButtonEnabled(True)
        self.installed_filter.textChanged.connect(self._refresh_installed)
        layout.addWidget(self.installed_filter)

        self.installed_list = QListWidget()
        self.installed_list.itemSelectionChanged.connect(
            self._update_installed_buttons
        )
        layout.addWidget(self.installed_list, stretch=1)

        buttons = QHBoxLayout()
        self.rename_voice_btn = QPushButton("Rename")
        self.rename_voice_btn.clicked.connect(self._rename_selected)
        buttons.addWidget(self.rename_voice_btn)

        self.delete_voice_btn = QPushButton("Delete")
        self.delete_voice_btn.clicked.connect(self._delete_selected)
        buttons.addWidget(self.delete_voice_btn)
        buttons.addStretch()
        layout.addLayout(buttons)

        self.tabs.addTab(tab, "Installed Voices")
        self._update_installed_buttons()

    def _build_catalog_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        self.catalog_filter = QLineEdit()
        self.catalog_filter.setPlaceholderText("Filter full catalog…")
        self.catalog_filter.setClearButtonEnabled(True)
        self.catalog_filter.textChanged.connect(self._refresh_catalog)
        layout.addWidget(self.catalog_filter)

        self.catalog_list = QListWidget()
        self.catalog_list.itemSelectionChanged.connect(
            self._update_catalog_buttons
        )
        layout.addWidget(self.catalog_list, stretch=1)

        buttons = QHBoxLayout()
        self.install_voice_btn = QPushButton("Install")
        self.install_voice_btn.clicked.connect(self._install_selected)
        buttons.addWidget(self.install_voice_btn)
        buttons.addStretch()
        layout.addLayout(buttons)

        self.tabs.addTab(tab, "Full Catalog")
        self._update_catalog_buttons()

    @staticmethod
    def _selected_id(list_widget):
        item = list_widget.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _refresh_installed(self):
        selected_id = self._selected_id(self.installed_list)
        query = self.installed_filter.text().strip().lower()
        self.installed_list.blockSignals(True)
        self.installed_list.clear()
        selected_item = None
        for voice_id in self.voice_store.installed_ids:
            label = self.voice_store.label(voice_id)
            language = language_label_for(voice_id)
            haystack = f"{label} {voice_id} {language}".lower()
            if query and query not in haystack:
                continue
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, voice_id)
            item.setToolTip(f"{voice_id} · {language}")
            self.installed_list.addItem(item)
            if voice_id == selected_id:
                selected_item = item
        if selected_item is not None:
            self.installed_list.setCurrentItem(selected_item)
        self.installed_list.blockSignals(False)
        self._update_installed_buttons()

    def _refresh_catalog(self):
        selected_id = self._selected_id(self.catalog_list)
        query = self.catalog_filter.text().strip().lower()
        self.catalog_list.blockSignals(True)
        self.catalog_list.clear()
        selected_item = None
        for voice_id in self.voice_store.catalog_ids:
            label = self.voice_store.label(voice_id)
            language = language_label_for(voice_id)
            installed = self.voice_store.is_installed(voice_id)
            haystack = f"{label} {voice_id} {language}".lower()
            if query and query not in haystack:
                continue
            text = f"{label}  (Installed)" if installed else label
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, voice_id)
            item.setToolTip(f"{voice_id} · {language}")
            self.catalog_list.addItem(item)
            if voice_id == selected_id:
                selected_item = item
        if selected_item is not None:
            self.catalog_list.setCurrentItem(selected_item)
        self.catalog_list.blockSignals(False)
        self._update_catalog_buttons()

    def _update_installed_buttons(self):
        selected_id = self._selected_id(self.installed_list)
        has_selection = selected_id is not None
        can_delete = (
            has_selection
            and len(self.voice_store.installed_ids) > 1
        )
        self.rename_voice_btn.setEnabled(has_selection)
        self.delete_voice_btn.setEnabled(can_delete)
        if has_selection and not can_delete:
            self.delete_voice_btn.setToolTip(
                "At least one voice must remain installed"
            )
        else:
            self.delete_voice_btn.setToolTip("")

    def _update_catalog_buttons(self):
        voice_id = self._selected_id(self.catalog_list)
        can_install = (
            voice_id is not None
            and not self.voice_store.is_installed(voice_id)
        )
        self.install_voice_btn.setEnabled(can_install)

    def _install_selected(self):
        voice_id = self._selected_id(self.catalog_list)
        if voice_id is None:
            return
        try:
            installed = self.voice_store.install(voice_id)
        except (OSError, ValueError) as e:
            QMessageBox.critical(self, "Install error", str(e))
            return
        if not installed:
            return
        name = self.voice_store.label(voice_id)
        self.status_label.setText(f'Installed "{name}"')
        self._refresh_installed()
        self._refresh_catalog()
        self.voices_changed.emit()

    def _rename_selected(self):
        voice_id = self._selected_id(self.installed_list)
        if voice_id is None:
            return
        current_name = self.voice_store.display_name(voice_id)
        new_name, ok = QInputDialog.getText(
            self, "Rename Voice", "Display name:",
            QLineEdit.EchoMode.Normal, current_name
        )
        if not ok:
            return
        try:
            cleaned = self.voice_store.rename(voice_id, new_name)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Rename error", str(e))
            return
        self.status_label.setText(f'Renamed to "{cleaned}"')
        self._refresh_installed()
        self._refresh_catalog()
        self.voices_changed.emit()

    def _delete_selected(self):
        voice_id = self._selected_id(self.installed_list)
        if voice_id is None:
            return
        name = self.voice_store.display_name(voice_id)
        answer = QMessageBox.question(
            self,
            "Delete Voice",
            (
                f'Delete "{name}" from installed voices?\n\n'
                "This also deletes its cached model file from the Hugging "
                "Face cache if it has been downloaded. You can reinstall it "
                "later from the full catalog."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.voice_store.remove(voice_id)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Delete error", str(e))
            return

        cached_removed = delete_cached_voice(voice_id)
        self.voice_deleted.emit(voice_id)
        self._refresh_installed()
        self._refresh_catalog()
        message = f'Deleted "{name}"'
        if cached_removed:
            message += " and removed its cached model file"
        self.status_label.setText(message)
        self.voices_changed.emit()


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
        initial_voice = (
            self._settings.get("default_voice")
            or self._settings.get("voice")
            or DEFAULT_VOICE_ID
        )
        self._voice_store = VoiceStore(initial_voice=initial_voice)
        self._current_voice_id = None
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
        manage_voices_action = settings_menu.addAction("Manage Voices…")
        manage_voices_action.triggered.connect(self._open_voice_manager)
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

        self.voice_filter = QLineEdit()
        self.voice_filter.setPlaceholderText("Filter installed voices…")
        self.voice_filter.setClearButtonEnabled(True)
        self.voice_filter.textChanged.connect(self._filter_voices)
        voice_row.addWidget(self.voice_filter)

        self.voice_cb = QComboBox()
        self.voice_cb.setMinimumWidth(320)
        voice_row.addWidget(self.voice_cb)

        self.manage_voices_btn = QPushButton("Manage Voices…")
        self.manage_voices_btn.clicked.connect(self._open_voice_manager)
        voice_row.addWidget(self.manage_voices_btn)
        voice_row.addStretch()
        self._populate_voice_combo()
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
        startup_voice = default_voice or last_voice or DEFAULT_VOICE_ID

        if not self._select_voice_combo(startup_voice):
            if self.voice_cb.count() > 0:
                self.voice_cb.setCurrentIndex(0)

        text = self._settings.get("text", "")
        if text:
            self.text_area.setPlainText(text)

        geometry = self._settings.get("geometry")
        if geometry:
            self.restoreGeometry(geometry.encode("latin-1"))

    def _save_current_settings(self):
        self._settings["voice"] = self._selected_voice_id()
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
        dialog = _SettingsDialog(self._voice_store, default_voice, self)
        if dialog.exec():
            selected = dialog.selected_voice_id()
            if not selected:
                return
            self._settings["default_voice"] = selected
            _save_settings(self._settings)
            self._select_voice_combo(selected)
            self._set_status(
                f"Default voice set to {self._voice_store.display_name(selected)}"
            )

    def _open_voice_manager(self):
        dialog = _ManageVoicesDialog(self._voice_store, self)
        dialog.voice_deleted.connect(self._on_voice_deleted)
        dialog.voices_changed.connect(self._refresh_voices_ui)
        dialog.exec()
        self._refresh_voices_ui()

    # ------------------------------------------------------------------
    # Voice selection / management
    # ------------------------------------------------------------------

    def _selected_voice_id(self):
        return self.voice_cb.currentData()

    def _select_voice_combo(self, voice_id):
        index = self.voice_cb.findData(voice_id)
        if index < 0:
            return False
        self.voice_cb.setCurrentIndex(index)
        return True

    def _populate_voice_combo(self, preserve_id=None):
        if preserve_id is None:
            preserve_id = self._selected_voice_id()
        query = self.voice_filter.text().strip().lower()
        self.voice_cb.clear()
        selected_index = -1
        for voice_id in self._voice_store.installed_ids:
            label = self._voice_store.label(voice_id)
            language = language_label_for(voice_id)
            haystack = f"{label} {voice_id} {language}".lower()
            if query and query not in haystack:
                continue
            self.voice_cb.addItem(label, voice_id)
            index = self.voice_cb.count() - 1
            self.voice_cb.setItemData(
                index,
                f"{voice_id} · {language}",
                Qt.ItemDataRole.ToolTipRole,
            )
            if voice_id == preserve_id:
                selected_index = index
        if selected_index >= 0:
            self.voice_cb.setCurrentIndex(selected_index)
        elif self.voice_cb.count() > 0:
            self.voice_cb.setCurrentIndex(0)

    def _filter_voices(self, _text):
        current_id = self._selected_voice_id()
        self._populate_voice_combo(preserve_id=current_id)

    def _on_voice_deleted(self, voice_id):
        if self._current_voice_id == voice_id and (
            self.current_process is not None or not self.play_btn.isEnabled()
        ):
            self.stop_playback()
            self._current_voice_id = None
        for pipeline in self.pipelines.values():
            voices = getattr(pipeline, "voices", None)
            if isinstance(voices, dict):
                voices.pop(voice_id, None)

    def _refresh_voices_ui(self):
        current_id = self._selected_voice_id()
        if not self._voice_store.is_installed(current_id):
            current_id = None
        self._populate_voice_combo(preserve_id=current_id)
        if self.voice_cb.count() == 0 and self._voice_store.installed_ids:
            self.voice_filter.clear()
            self._populate_voice_combo(preserve_id=current_id)
        if self.voice_cb.count() == 0:
            return
        default_voice = self._settings.get("default_voice")
        if not self._voice_store.is_installed(default_voice):
            new_default = (
                self._selected_voice_id()
                or self._voice_store.installed_ids[0]
            )
            self._settings["default_voice"] = new_default
            _save_settings(self._settings)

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

        voice_id = self._selected_voice_id()
        if not voice_id:
            self._set_status("No voice selected")
            return
        self._current_voice_id = voice_id
        lang_code = language_code_for(voice_id)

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
