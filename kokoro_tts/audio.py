"""Linux audio-player discovery and small audio-processing helpers."""

import shutil

import numpy as np


def get_player_command():
    """Return the available command for streaming 24 kHz mono float audio."""
    if shutil.which("paplay"):
        return ["paplay", "--raw", "--rate=24000", "--format=float32le", "--channels=1"]
    if shutil.which("aplay"):
        return ["aplay", "-f", "FLOAT_LE", "-r", "24000", "-c", "1"]
    raise RuntimeError(
        "No supported audio player found. Install paplay (PulseAudio) or aplay (ALSA)."
    )


def trim_silence(audio_np, threshold=0.01, pad_samples=1200):
    """Trim quiet padding while retaining a short margin around the speech."""
    active_samples = np.where(np.abs(audio_np) > threshold)[0]
    if len(active_samples) == 0:
        return audio_np

    start = max(0, active_samples[0] - pad_samples)
    end = min(len(audio_np), active_samples[-1] + pad_samples)
    return audio_np[start:end]
