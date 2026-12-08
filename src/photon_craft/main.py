"""Entry point for Photon Craft."""

import sys
from PySide6.QtWidgets import QApplication

from .ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Photon Craft")
    win = MainWindow()
    if len(sys.argv) > 1:
        win.load_file(sys.argv[1])
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
