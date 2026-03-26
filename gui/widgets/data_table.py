"""QTableWidget wrapper for previewing imported data.

Provides :class:`DataPreviewTable`, a convenience widget that can display
2-D lists, NumPy arrays, or dictionaries of arrays in a read-only table
with configurable maximum row count for performance.

Usage::

    from gui.widgets.data_table import DataPreviewTable

    table = DataPreviewTable()
    table.load_data(my_2d_array, headers=["Time", "Voltage"])
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView


class DataPreviewTable(QTableWidget):
    """Table widget for previewing imported data.

    The table is read-only by default so users cannot accidentally modify
    preview data.

    Parameters
    ----------
    parent : QWidget or None
        Parent widget (default *None*).
    max_rows : int
        Default maximum number of rows to display (default 100).
    """

    def __init__(self, parent=None, max_rows: int = 100) -> None:
        super().__init__(parent)
        self._default_max_rows = max_rows

        # Read-only by default
        self.setEditTriggers(QTableWidget.NoEditTriggers)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setSelectionMode(QTableWidget.SingleSelection)

        # Stretch last column to fill space
        header = self.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)

        # Sensible stylesheet for readability
        self.setStyleSheet(
            "QTableWidget { font-family: 'Consolas', 'Courier New', monospace;"
            " font-size: 10pt; }"
            "QTableWidget::item:alternate { background-color: #f7f7f7; }"
        )

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def load_data(
        self,
        data: Union[np.ndarray, List[List], dict],
        headers: Optional[Sequence[str]] = None,
        max_rows: Optional[int] = None,
    ) -> None:
        """Load data into the table.

        Parameters
        ----------
        data : ndarray, list of lists, or dict
            * **ndarray** -- 1-D or 2-D array.  A 1-D array is displayed
              as a single column.
            * **list of lists** -- each inner list is one row.
            * **dict** -- keys become column headers, values are array-like
              columns.
        headers : sequence of str or None
            Column headers.  When *None* and *data* is a dict the keys
            are used; otherwise generic ``Col 0, Col 1, ...`` headers are
            generated.
        max_rows : int or None
            Override the default maximum row count for this call.
        """
        if max_rows is None:
            max_rows = self._default_max_rows

        self.clear_data()

        # ---- normalise input to a 2-D structure --------------------------
        if isinstance(data, dict):
            if headers is None:
                headers = list(data.keys())
            # Stack columns side-by-side
            columns = [np.asarray(v).ravel() for v in data.values()]
            n_rows = max(len(c) for c in columns) if columns else 0
            n_cols = len(columns)
        elif isinstance(data, np.ndarray):
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            n_rows, n_cols = data.shape
            columns = None  # we'll read directly from data
        elif isinstance(data, (list, tuple)):
            if not data:
                return
            # Ensure 2-D
            if not isinstance(data[0], (list, tuple, np.ndarray)):
                # 1-D list -- treat as single column
                data = [[v] for v in data]
            n_rows = len(data)
            n_cols = max(len(row) for row in data) if data else 0
            columns = None
        else:
            return

        # ---- cap to max_rows ---------------------------------------------
        display_rows = min(n_rows, max_rows)

        # ---- configure table dimensions ----------------------------------
        self.setRowCount(display_rows)
        self.setColumnCount(n_cols)

        # ---- headers -----------------------------------------------------
        if headers is not None and len(headers) == n_cols:
            self.setHorizontalHeaderLabels([str(h) for h in headers])
        else:
            self.setHorizontalHeaderLabels(
                [f"Col {i}" for i in range(n_cols)]
            )

        # ---- populate cells ----------------------------------------------
        for row_idx in range(display_rows):
            for col_idx in range(n_cols):
                value = self._get_value(data, columns, row_idx, col_idx)
                item = QTableWidgetItem(self._format_cell(value))
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.setItem(row_idx, col_idx, item)

        # ---- resize columns to contents ---------------------------------
        self.resizeColumnsToContents()

    def clear_data(self) -> None:
        """Clear all table contents and reset dimensions."""
        self.clearContents()
        self.setRowCount(0)
        self.setColumnCount(0)

    def get_row_count(self) -> int:
        """Return the number of currently displayed rows."""
        return self.rowCount()

    def get_column_count(self) -> int:
        """Return the number of currently displayed columns."""
        return self.columnCount()

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_value(data, columns, row: int, col: int):
        """Retrieve a single cell value from the normalised data source."""
        if columns is not None:
            # dict-based source
            if col < len(columns) and row < len(columns[col]):
                return columns[col][row]
            return ""
        if isinstance(data, np.ndarray):
            if row < data.shape[0] and col < data.shape[1]:
                return data[row, col]
            return ""
        # list-of-lists
        if row < len(data):
            row_data = data[row]
            if col < len(row_data):
                return row_data[col]
        return ""

    @staticmethod
    def _format_cell(value) -> str:
        """Format a value for display in a table cell."""
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "NaN"
            if np.isinf(value):
                return "Inf" if value > 0 else "-Inf"
            # Use scientific notation for very large/small values
            abs_val = abs(value)
            if abs_val == 0.0:
                return "0"
            if abs_val < 1e-3 or abs_val >= 1e6:
                return f"{value:.6e}"
            return f"{value:.6g}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return str(value)
