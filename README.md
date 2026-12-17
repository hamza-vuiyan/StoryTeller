# Kokoro TTS Desktop GUI

A small, offline-capable desktop interface for local Kokoro text-to-speech. The same application code can run with CPU-only PyTorch or a CUDA-enabled PyTorch install; users choose the compute backend when setting up their own environment.

## Project layout

```text
kokoro/
├── app.py                 # Backward-compatible launcher
├── kokoro_tts/             # Installable application package
│   ├── __main__.py         # Desktop application entry point
│   ├── ui.py               # PyQt6 interface and playback coordination
│   ├── audio.py            # Audio player selection and silence trimming
│   ├── config.py           # Runtime environment configuration
│   └── voices.py           # All 54 built-in voice labels and identifiers
├── pyproject.toml          # Package metadata and console command
├── requirements.txt        # Editable project install
└── .gitignore              # Local environments, caches, and build output
```

The current desktop audio implementation targets Linux (Ubuntu tested) and uses `paplay` or `aplay`. The Kokoro model and voice data are downloaded on first use and cached locally; after that, synthesis can run without a network connection.

## Requirements

- Linux with Python 3.10–3.13.
- `paplay` (PulseAudio/PipeWire) or `aplay` (ALSA) for audio playback.
- PyTorch installed for the desired compute profile (CPU or compatible NVIDIA CUDA).

The Qt-based interface is provided by PyQt6, which is installed automatically as a project dependency (its bundled Qt libraries mean no extra system packages are needed).

Install either `pulseaudio-utils` (for `paplay`) or `alsa-utils` (for `aplay`) if neither player is already available.

## Choose a compute profile

Create a virtual environment first:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### CPU-only

Install the CPU PyTorch build, then the application dependencies:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### NVIDIA GPU (CUDA)

Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) to choose Linux, Pip, Python, and a CUDA build compatible with your NVIDIA driver. Run the command it provides, then install the app dependencies:

```bash
python -m pip install -r requirements.txt
```

PyTorch's CUDA build includes the CUDA runtime libraries it needs; the host still needs a compatible NVIDIA driver. The app defaults to automatic device selection (CUDA when available, otherwise CPU). To override it, set `KOKORO_DEVICE` to `auto`, `cpu`, or `cuda` before launching.

## Run

```bash
python -m kokoro_tts
```

The old `python app.py` entry point remains available. Installing the project also provides the `kokoro-tts` command.

To explicitly select a backend:

```bash
KOKORO_DEVICE=cpu python app.py
# or
KOKORO_DEVICE=cuda python app.py
```

The requirements install includes the Japanese and Mandarin G2P extras, so all listed language voices can be used. The first synthesis downloads the Kokoro model and required voice data. Subsequent runs use the local cache. The source and instructions are shared; each user installs the PyTorch build that matches their own hardware rather than relying on one oversized, hardware-specific binary.

## Features

- Local Kokoro synthesis with streaming playback.
- Sentence-level navigation, pause, and stop controls.
- Text entry, paste, and `.txt` file loading.
- Searchable voice list with all 54 built-in voices.
- Settings dialog to choose a default voice (persisted between runs).
- Keyboard shortcuts: Space (play/pause), Esc (stop), Ctrl+V (paste), Ctrl+O (open file).
- Unicode-aware text area (PyQt6/HarfBuzz), so complex scripts such as Devanagari render correctly.
- CPU-only and NVIDIA CUDA execution profiles.
