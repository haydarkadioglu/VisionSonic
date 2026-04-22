"""
VisionSonic — entry point.
Run with:  python app.py
"""

import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore    import Qt
from ui.main_window    import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("VisionSonic")
    app.setApplicationVersion("2.0")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
