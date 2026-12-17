"""Runtime configuration read from environment variables."""

import os


def get_kokoro_device():
    """Return the requested Kokoro device, validating the user setting."""
    device = os.environ.get("KOKORO_DEVICE", "auto").strip().lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("KOKORO_DEVICE must be 'auto', 'cpu', or 'cuda'")
    return device
