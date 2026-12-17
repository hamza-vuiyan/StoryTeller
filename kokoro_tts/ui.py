"""Tkinter interface and playback orchestration for Kokoro TTS."""

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, font as tkfont
import threading
import subprocess
import os
import queue
import signal
import re
import numpy as np

from kokoro import KPipeline
from .audio import get_player_command, trim_silence
from .config import get_kokoro_device
from .voices import VOICES, VOICE_TRAITS

# Font families known to include Devanagari glyphs, tried in order of
# preference. Tkinter font objects silently fall back to a default when a
# family is missing, so we verify the resolved family name matches before
# accepting it.
_DEVANAGARI_FONT_FAMILIES = ("Noto Sans Devanagari", "Noto Sans", "DejaVu Sans", "Ubuntu", "Inter")


def _text_font(size=11):
    """Return (family, size) for the first installed Devanagari-capable font."""
    for family in _DEVANAGARI_FONT_FAMILIES:
        try:
            candidate = tkfont.Font(family=family, size=size)
            if candidate.actual("family") == family:
                return (family, size)
        except tk.TclError:
            continue
    return ("TkTextFont", size)


class KokoroApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Kokoro TTS")
        self.root.geometry("650x520")
        self.root.minsize(500, 400)

        # Lazy loaded pipelines
        self.pipelines = {}

        # Playback state — only ever written from the main thread or the
        # generation thread *before* the player thread starts; reads from any
        # thread are therefore safe.
        self.stop_event = threading.Event()
        self.current_process = None
        self.is_paused = False
        self.current_sentences = []
        self.seek_debounce_id = None
        self.player_command = get_player_command()

        # Throttle UI updates: avoid spamming root.after on every chunk
        self._last_slider_val = -1
        self._last_status = ""

        self.setup_ui()

    # -----------------------------------------------------------------------
    # UI construction
    # -----------------------------------------------------------------------

    def setup_ui(self):
        # Top frame: voice
        control_frame = ttk.Frame(self.root)
        control_frame.pack(fill=tk.X, padx=10, pady=10)

        ttk.Label(control_frame, text="Voice:").grid(row=0, column=0, padx=(0, 5))
        self.voice_label_to_id = {
            f"{name} {VOICE_TRAITS[voice_id]}" if voice_id in VOICE_TRAITS else name: voice_id
            for name, voice_id in VOICES.items()
        }
        default_voice_label = next(
            name for name, voice_id in VOICES.items() if voice_id == "am_adam"
        )
        self.voice_var = tk.StringVar(value=default_voice_label)
        self.voice_cb = ttk.Combobox(
            control_frame, textvariable=self.voice_var,
            values=list(self.voice_label_to_id),
            state="readonly", width=38
        )
        self.voice_cb.grid(row=0, column=1, padx=(0, 15))


        # Bottom frame: transport buttons + status
        bottom_frame = ttk.Frame(self.root)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))

        self.play_btn = ttk.Button(bottom_frame, text="▶ Play", command=self.play_text)
        self.play_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.pause_btn = ttk.Button(bottom_frame, text="⏸ Pause", command=self.pause_playback)
        self.pause_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.stop_btn = ttk.Button(bottom_frame, text="■ Stop", command=self.stop_playback)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 5))

        ttk.Separator(bottom_frame, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=5)

        self.clear_btn = ttk.Button(bottom_frame, text="Clear", command=self.clear_text)
        self.clear_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.paste_btn = ttk.Button(bottom_frame, text="Paste", command=self.paste_clipboard)
        self.paste_btn.pack(side=tk.LEFT, padx=(0, 5))

        self.upload_btn = ttk.Button(bottom_frame, text="Upload File", command=self.upload_file)
        self.upload_btn.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Ready")
        status_label = ttk.Label(
            bottom_frame, textvariable=self.status_var, font=("Inter", 10, "italic")
        )
        status_label.pack(side=tk.RIGHT)

        # Seek row
        slider_frame = ttk.Frame(self.root)
        slider_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 5))

        ttk.Label(slider_frame, text="Seek:").pack(side=tk.LEFT)

        self.seek_prev_btn = ttk.Button(slider_frame, text="⏪", width=3, command=self.seek_prev)
        self.seek_prev_btn.pack(side=tk.LEFT, padx=(5, 0))

        self.seek_var = tk.DoubleVar(value=0)
        self.seek_slider = ttk.Scale(
            slider_frame, from_=0, to=1, variable=self.seek_var, command=self._on_seek_moved
        )
        self.seek_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.seek_next_btn = ttk.Button(slider_frame, text="⏩", width=3, command=self.seek_next)
        self.seek_next_btn.pack(side=tk.LEFT, padx=(0, 5))

        # Main text area
        self.text_area = scrolledtext.ScrolledText(
            self.root, wrap=tk.WORD, font=_text_font(11)
        )
        self.text_area.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    # -----------------------------------------------------------------------
    # Thread-safe UI helpers
    # -----------------------------------------------------------------------

    def set_status(self, text):
        """Update status label from any thread (rate-limited to reduce jank)."""
        if text == self._last_status:
            return
        self._last_status = text
        self.root.after_idle(lambda t=text: self.status_var.set(t))

    def _set_slider(self, val):
        """Update seek slider from any thread (rate-limited)."""
        ival = int(val)
        if ival == self._last_slider_val:
            return
        self._last_slider_val = ival
        self.root.after_idle(lambda v=ival: self.seek_var.set(v))

    # -----------------------------------------------------------------------
    # Text helpers
    # -----------------------------------------------------------------------

    def clear_text(self):
        self.text_area.delete(1.0, tk.END)

    def paste_clipboard(self):
        try:
            clipboard_text = self.root.clipboard_get()
            self.text_area.insert(tk.INSERT, clipboard_text)
            self.set_status("Pasted from clipboard")
        except tk.TclError:
            self.set_status("Clipboard is empty or contains no text")

    def upload_file(self):
        file_path = filedialog.askopenfilename(
            title="Select a Text File",
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
        )
        if file_path:
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.text_area.delete(1.0, tk.END)
                self.text_area.insert(1.0, content)
                self.set_status(f"Loaded {os.path.basename(file_path)}")
            except Exception as e:
                self.set_status("Error loading file")
                print(f"Error loading file: {e}")

    # -----------------------------------------------------------------------
    # Playback control
    # -----------------------------------------------------------------------

    def stop_playback(self):
        """Stop all audio — safe to call from main thread only."""
        self.stop_event.set()
        proc = self.current_process
        if proc:
            try:
                proc.terminate()
            except Exception:
                pass
        self.set_status("Stopped")
        self.play_btn.config(state=tk.NORMAL)

    def pause_playback(self):
        proc = self.current_process
        if not proc:
            return
        if self.is_paused:
            os.kill(proc.pid, signal.SIGCONT)
            self.is_paused = False
            self.pause_btn.config(text="⏸ Pause")
            self.set_status("Resumed")
        else:
            os.kill(proc.pid, signal.SIGSTOP)
            self.is_paused = True
            self.pause_btn.config(text="▶ Resume")
            self.set_status("Paused")

    # -----------------------------------------------------------------------
    # Seeking
    # -----------------------------------------------------------------------

    def _on_seek_moved(self, val):
        """Called continuously while slider is dragged — debounce to 300 ms."""
        if self.seek_debounce_id:
            self.root.after_cancel(self.seek_debounce_id)
        self.seek_debounce_id = self.root.after(300, self._perform_seek)

    def seek_prev(self):
        if not self.current_sentences:
            return
        new_index = max(0, int(self.seek_var.get()) - 1)
        self.seek_var.set(new_index)
        self._perform_seek()

    def seek_next(self):
        if not self.current_sentences:
            return
        new_index = min(len(self.current_sentences) - 1, int(self.seek_var.get()) + 1)
        self.seek_var.set(new_index)
        self._perform_seek()

    def _perform_seek(self):
        new_index = int(self.seek_var.get())
        if not self.current_sentences or new_index >= len(self.current_sentences):
            return
        if self.current_process:
            self.stop_playback()
        # Small delay so stop_playback thread can clean up before we restart
        self.root.after(80, lambda: self.play_text(start_index=new_index))

    # -----------------------------------------------------------------------
    # Play
    # -----------------------------------------------------------------------

    def play_text(self, start_index=0):
        text = self.text_area.get(1.0, tk.END).strip()
        if not text:
            return

        text = " ".join(text.split())  # collapse all whitespace / newlines

        if start_index == 0:
            self.current_sentences = [
                s.strip()
                for s in re.split(r'(?<=[.!?])\s+', text)
                if s.strip()
            ]
            if not self.current_sentences:
                self.current_sentences = [text]

            max_val = max(1, len(self.current_sentences) - 1)
            self.seek_slider.config(to=max_val)
            self.seek_var.set(0)
            self._last_slider_val = -1

        self.play_btn.config(state=tk.DISABLED)
        self.stop_event.clear()
        self.is_paused = False
        self.pause_btn.config(text="⏸ Pause")

        voice_id = self.voice_label_to_id[self.voice_var.get()]
        lang_code = voice_id[0]

        threading.Thread(
            target=self._generation_thread,
            args=(lang_code, voice_id, start_index),
            daemon=True
        ).start()

    # -----------------------------------------------------------------------
    # Background generation + playback
    # -----------------------------------------------------------------------

    def _generation_thread(self, lang_code, voice_id, start_index):
        try:
            pipeline = self.get_pipeline(lang_code)
            self.set_status("Generating…")

            text_subset = self.current_sentences[start_index:]
            generator = pipeline(text_subset, voice=voice_id, speed=1.0)

            # Bound queued audio so generation cannot grow memory without limit.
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

                    # Rate-limited UI updates
                    self._set_slider(abs_idx)
                    self.set_status(f"Sentence {abs_idx + 1}/{total}")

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

                # Block here if player is falling behind (back-pressure)
                while not self.stop_event.is_set():
                    try:
                        audio_queue.put((audio_np, i), timeout=0.1)
                        break
                    except queue.Full:
                        continue

            # Signal player thread to finish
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
                self.set_status("Ready")
                self._last_slider_val = -1

        except Exception as e:
            self.set_status(f"Error: {e}")
            print(f"Error: {e}")
        finally:
            self.root.after_idle(lambda: self.play_btn.config(state=tk.NORMAL))

    def get_pipeline(self, lang_code):
        if lang_code not in self.pipelines:
            self.set_status(f"Loading {lang_code.upper()} model…")
            # Let Kokoro auto-select an available accelerator by default, while
            # allowing users to force CPU/CUDA for custom installations.
            device = get_kokoro_device()
            pipeline_options = {} if device == "auto" else {"device": device}
            self.pipelines[lang_code] = KPipeline(
                lang_code=lang_code,
                **pipeline_options,
            )
        return self.pipelines[lang_code]
