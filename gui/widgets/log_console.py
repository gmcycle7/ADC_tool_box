"""Read-only log / message console widget.

Provides :class:`LogConsole`, a ``QTextEdit``-based widget that displays
colour-coded log messages at four severity levels: *info*, *warning*,
*error*, and *success*.

Usage::

    from gui.widgets.log_console import LogConsole

    console = LogConsole()
    console.log("Analysis complete.", level="success")
    console.log("SNR below threshold.", level="warning")
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QTextCursor, QColor, QTextCharFormat
from PySide6.QtWidgets import QTextEdit, QWidget


# Colour scheme for each log level
_LEVEL_COLORS: dict[str, str] = {
    "info":    "#1c1c1c",   # near-black
    "warning": "#b8860b",   # dark goldenrod
    "error":   "#cc0000",   # red
    "success": "#228b22",   # forest green
    "debug":   "#6a5acd",   # slate blue
}

_LEVEL_PREFIXES: dict[str, str] = {
    "info":    "INFO",
    "warning": "WARN",
    "error":   "ERROR",
    "success": "OK",
    "debug":   "DEBUG",
}


class LogConsole(QTextEdit):
    """Read-only text console for log messages.

    Messages are time-stamped and colour-coded by severity level.

    Parameters
    ----------
    parent : QWidget or None
        Parent widget (default *None*).
    max_lines : int
        Maximum number of lines to keep.  Once exceeded the oldest lines
        are removed.  Set to 0 for unlimited (default 5000).
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        max_lines: int = 5000,
    ) -> None:
        super().__init__(parent)
        self._max_lines = max_lines

        # Read-only
        self.setReadOnly(True)

        # Monospace font
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.Monospace)
        self.setFont(font)

        # Appearance
        self.setStyleSheet(
            "QTextEdit {"
            "  background-color: #1e1e1e;"
            "  color: #d4d4d4;"
            "  border: 1px solid #3c3c3c;"
            "  padding: 4px;"
            "}"
        )

        # Scroll to bottom by default
        self.setLineWrapMode(QTextEdit.NoWrap)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def log(self, message: str, level: str = "info") -> None:
        """Append a log message to the console.

        Parameters
        ----------
        message : str
            The message text.  Multi-line strings are supported.
        level : str
            Severity level -- one of ``"info"``, ``"warning"``,
            ``"error"``, ``"success"``, or ``"debug"`` (default
            ``"info"``).
        """
        level = level.lower()
        if level not in _LEVEL_COLORS:
            level = "info"

        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        prefix = _LEVEL_PREFIXES.get(level, "INFO")
        color = _LEVEL_COLORS[level]

        # Format the line as coloured HTML
        escaped_message = (
            message
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br/>")
        )

        html = (
            f'<span style="color:#6a9fb5;">[{timestamp}]</span> '
            f'<span style="color:{color}; font-weight:bold;">{prefix}:</span> '
            f'<span style="color:{color};">{escaped_message}</span>'
        )

        self.append(html)

        # Enforce max-lines limit
        if self._max_lines > 0:
            self._trim_lines()

        # Auto-scroll to the latest entry
        self._scroll_to_bottom()

    def log_separator(self) -> None:
        """Insert a visual separator line."""
        self.append(
            '<span style="color:#555555;">'
            "------------------------------------------------------------"
            "</span>"
        )
        self._scroll_to_bottom()

    def clear_log(self) -> None:
        """Clear all messages from the console."""
        self.clear()

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    def _scroll_to_bottom(self) -> None:
        """Scroll the viewport to the bottom of the text."""
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def _trim_lines(self) -> None:
        """Remove the oldest lines when the buffer exceeds *max_lines*."""
        doc = self.document()
        if doc is None:
            return
        block_count = doc.blockCount()
        if block_count <= self._max_lines:
            return

        # Remove excess lines from the top
        excess = block_count - self._max_lines
        cursor = QTextCursor(doc)
        cursor.movePosition(QTextCursor.Start)
        for _ in range(excess):
            cursor.movePosition(QTextCursor.Down, QTextCursor.KeepAnchor)
        cursor.movePosition(
            QTextCursor.StartOfLine, QTextCursor.KeepAnchor
        )
        cursor.removeSelectedText()
        cursor.deleteChar()  # remove trailing newline
