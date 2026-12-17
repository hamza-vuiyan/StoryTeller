"""Application entry point for ``python -m kokoro_tts``."""

import sys

from PyQt6.QtWidgets import QApplication

from .ui import KokoroApp


def main():
    """Create the desktop window and start Qt's event loop."""
    app = QApplication(sys.argv)
    window = KokoroApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
