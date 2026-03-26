#!/usr/bin/env python3
"""
ADC/DAC Analysis Toolbox - Main Entry Point
============================================
A professional desktop GUI toolbox for analog/mixed-signal engineers.

Usage:
    python main.py

Requirements:
    pip install -r requirements.txt
"""

import sys
import os

# Ensure the project root is on the Python path so all packages resolve
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont


def main():
    """Launch the ADC/DAC Analysis Toolbox GUI."""

    # High-DPI support
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)

    # Use Fusion style for consistent cross-platform look
    app.setStyle("Fusion")

    # Set default application font
    font = QFont("Segoe UI", 9)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)

    # Import and create the main window
    from gui.main_window import MainWindow

    window = MainWindow()
    window.show()

    # Log startup message
    window.log("ADC/DAC Analysis Toolbox v1.0 started.", "success")
    window.log(
        "Use 'Tools > Generate Demo Data' or go to the Import tab to get started.",
        "info",
    )

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
