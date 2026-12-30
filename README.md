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
│   ├── library.py          # Saved-text library backed by .txt files
│   ├── voice_store.py      # Installed voice list, aliases, cache cleanup
│   └── voices.py           # All 54 built-in voice labels and identifiers
├── tests/
│   ├── test_library.py     # Saved-text library tests
│   └── test_voice_store.py # Voice management and cache cleanup tests
├── pyproject.toml          # Package metadata and console command
├── requirements.txt        # Editable project install
├── scripts/
│   ├── install-common.sh   # Shared installer helpers
│   ├── install-cpu.sh      # CPU-only PyTorch installation
│   └── install-gpu.sh      # NVIDIA CUDA PyTorch installation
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

The two profiles are installed into `.venv`. Each script creates `.venv` if needed, recreates it if it is broken, uses an unsupported Python, or contains the other profile's PyTorch build, and reuses it when no conflicting build is present. Switching profiles therefore never leaves GPU packages in a CPU-only environment (or stale CPU packages in a GPU environment). Both scripts look for a system Python 3.10–3.13; if none is found and [`uv`](https://docs.astral.sh/uv/) is installed, they create the environment with `uv` using Python 3.11 (override with `PYTHON_VERSION`).

### CPU-only

```bash
./scripts/install-cpu.sh
```

By default this installs `torch==2.15.0+cpu` from the PyTorch CPU index, then installs the project and its dependencies. No CUDA, `nvidia-*`, or `triton` packages are installed. PyTorch is pinned below 2.16 because 2.16 removed `torch.jit.script`, which `curated-transformers` (used by `misaki`) still imports. Override `TORCH_VERSION` to install a different `<2.16` CPU release.

<details>
<summary>Manual CPU-only commands</summary>

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unidic download
```

</details>

### NVIDIA GPU (CUDA)

```bash
./scripts/install-gpu.sh
```

By default this installs `torch==2.15.0+cu132` from the PyTorch CUDA 13.2 index, then installs the project and its dependencies. PyTorch publishes 2.15.0 only for CUDA 13.2 (`cu132`). To target another CUDA release supported by your NVIDIA driver, override both `TORCH_VERSION` and `CUDA_TAG` with a published wheel pair, for example:

```bash
TORCH_VERSION=2.11.0 CUDA_TAG=cu128 ./scripts/install-gpu.sh
```

The script checks that the installed torch matches the requested version and CUDA tag. PyTorch's CUDA build includes the CUDA runtime libraries it needs; the host still needs a compatible NVIDIA driver. To use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) for another version, install that `torch` wheel first, then run `python -m pip install -r requirements.txt`.

<details>
<summary>Manual GPU commands (CUDA 13.2)</summary>

```bash
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -m unidic download
```

</details>

The app defaults to automatic device selection (CUDA when available, otherwise CPU). To override it, set `KOKORO_DEVICE` to `auto`, `cpu`, or `cuda` before launching.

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

The install includes the Japanese and Mandarin G2P extras, so all listed language voices can be used. The install scripts also download the UniDic dictionary required by the Japanese G2P frontend; the English frontend downloads `en_core_web_sm` automatically on first use if it is missing. The first synthesis downloads the Kokoro model and required voice data. Subsequent runs use the local cache. The source and instructions are shared; each user installs the PyTorch build that matches their own hardware rather than relying on one oversized, hardware-specific binary.

## Saved text library

Use the **+** button at the top right of the **Saved Texts** section to create a new blank entry and open it in the editor. Use **Save Text** to keep the current editor content as a named entry: when a saved entry is active, saving updates that entry (and renames it if you change the title); otherwise it creates a new entry. Saved texts are stored as individual UTF-8 `.txt` files in `$XDG_DATA_HOME/kokoro_tts/saved_texts` (default `~/.local/share/kokoro_tts/saved_texts`), so they are easy to inspect or back up. Duplicate titles receive a numeric suffix instead of overwriting existing files.

Saving identical content when no entry is active reuses the existing entry instead of creating a duplicate file. Different content under an existing title gets a numeric suffix instead of overwriting the original.

The **Saved Texts** sidebar lists entries newest first. Click an entry to load it into the editor, then use the main **Play** button to listen. Use **Rename** to change its file name or **Delete** to remove it after confirmation.

## Voice management

Use **Manage Voices…** in the voice row or Settings menu to curate which built-in Kokoro voices appear in the app. The dialog has two searchable views:

- **Installed Voices** — the voices shown in the main dropdown and default-voice selector. **Rename** changes only the display name; **Delete** removes a voice from the installed list and also deletes its cached `.pt` file from the Hugging Face cache if it was downloaded. Shared model files and other voices are left untouched. At least one voice must remain installed.
- **Full Catalog** — all built-in Kokoro voices. **Install** adds an available voice to the installed list using its default display name, with no naming prompt.

On first run after this feature, the installed list starts with `am_adam` and `af_heart`, plus any previously saved default/last-used voice. Voice selection and display-name aliases are stored in `$XDG_DATA_HOME/kokoro_tts/voices.json` (default `~/.local/share/kokoro_tts/voices.json`). Installing only adds a voice to the app list; its model file is still downloaded lazily on first playback. Importing external or custom voice models is not supported yet.

## Features

- Local Kokoro synthesis with streaming playback.
- Sentence-level navigation, pause, and stop controls.
- Text entry, paste, and `.txt` file loading.
- Saved text library sidebar: save, open, play, rename, and delete reusable texts.
- Searchable installed-voice list backed by a full 54-voice catalog, with install, rename, and delete management.
- Settings dialog to choose a default voice (persisted between runs).
- Keyboard shortcuts: Space (play/pause), Esc (stop), Ctrl+V (paste), Ctrl+O (open file).
- Unicode-aware text area (PyQt6/HarfBuzz), so complex scripts such as Devanagari render correctly.
- CPU-only and NVIDIA CUDA execution profiles.
