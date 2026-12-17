"""Application entry point for ``python -m kokoro_tts``."""

import tkinter as tk
from tkinter import ttk

from .ui import KokoroApp


def main():
    """Create the desktop window and start Tk's event loop."""
    root = tk.Tk()
    style = ttk.Style()
    if "clam" in style.theme_names():
        style.theme_use("clam")

    KokoroApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
