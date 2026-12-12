import sys

from PySide6.QtWidgets import QApplication

from blackboard.ui.main_window import MainWindow
from blackboard.ui.theme import apply_theme


def main():
    app = QApplication(sys.argv)
    apply_theme(app)             # the dark look of the whole app, set once at the start
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()