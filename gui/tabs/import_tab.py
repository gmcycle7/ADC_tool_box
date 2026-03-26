"""Data import tab for the ADC/DAC Analysis Toolbox.

Provides file browsing, format detection, data preview, metadata
entry, and one-click importing into the main application's dataset
registry.  Also includes quick-load buttons for common demo signals.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
    QGroupBox,
    QSplitter,
    QFileDialog,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
)

from core.config import DEFAULT_FS, DEFAULT_NBITS, DEFAULT_FULL_SCALE, WINDOW_TYPES
from gui.widgets import DataPreviewTable
from demo.generators import (
    generate_sine_wave,
    generate_adc_output,
    generate_noise_signal,
)


def _import_io_module(module_name: str):
    """Import a module from the project's ``io`` package by file path.

    The project-level ``io/`` package shadows Python's built-in ``io``
    module, so standard ``from io.xxx import yyy`` fails.  This helper
    uses :mod:`importlib.util` to load the module directly.
    """
    import importlib.util
    import os as _os

    project_root = _os.path.dirname(
        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    )
    file_path = _os.path.join(project_root, "io", f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(f"io_{module_name}", file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_data_import = _import_io_module("data_import")
auto_import = _data_import.auto_import
preview_file = _data_import.preview_file
parse_columns = _data_import.parse_columns


class ImportTab(QWidget):
    """Data import and preview tab.

    Parameters
    ----------
    parent : QWidget
        The main window (must expose ``datasets``, ``add_dataset``, ``log``).
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent
        self._current_filepath: Optional[str] = None
        self._detected_headers: list[str] = []

        # ---- Top-level splitter: left | centre | right -----------------------
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.setHandleWidth(4)

        # =====================================================================
        #  LEFT PANEL -- controls
        # =====================================================================
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMinimumWidth(280)
        left_scroll.setMaximumWidth(380)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(10)
        left_layout.setContentsMargins(10, 10, 10, 10)

        # -- File selection ----------------------------------------------------
        file_box = QGroupBox("File Selection")
        file_box.setStyleSheet(self._group_style())
        file_form = QVBoxLayout(file_box)
        file_form.setSpacing(6)

        browse_layout = QHBoxLayout()
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.setMinimumHeight(30)
        self._browse_btn.clicked.connect(self._on_browse)
        browse_layout.addWidget(self._browse_btn)
        file_form.addLayout(browse_layout)

        self._filepath_edit = QLineEdit()
        self._filepath_edit.setReadOnly(True)
        self._filepath_edit.setPlaceholderText("No file selected")
        file_form.addWidget(self._filepath_edit)

        self._file_info_label = QLabel("")
        self._file_info_label.setStyleSheet("color: #666; font-size: 9pt;")
        self._file_info_label.setWordWrap(True)
        file_form.addWidget(self._file_info_label)

        left_layout.addWidget(file_box)

        # -- Data format settings ----------------------------------------------
        format_box = QGroupBox("Data Format")
        format_box.setStyleSheet(self._group_style())
        format_form = QFormLayout(format_box)
        format_form.setSpacing(6)

        self._sep_combo = QComboBox()
        self._sep_combo.addItems(["Auto", "Comma (,)", "Tab", "Space", "Semicolon (;)"])
        format_form.addRow("Separator:", self._sep_combo)

        self._header_check = QCheckBox("First row is header")
        self._header_check.setChecked(True)
        format_form.addRow(self._header_check)

        self._skip_rows_spin = QSpinBox()
        self._skip_rows_spin.setRange(0, 1000)
        self._skip_rows_spin.setValue(0)
        format_form.addRow("Skip rows:", self._skip_rows_spin)

        self._data_col_combo = QComboBox()
        self._data_col_combo.addItem("Auto (first numeric)")
        format_form.addRow("Data column:", self._data_col_combo)

        self._time_col_combo = QComboBox()
        self._time_col_combo.addItem("None - use index")
        format_form.addRow("Time column:", self._time_col_combo)

        left_layout.addWidget(format_box)

        # -- Dataset metadata --------------------------------------------------
        meta_box = QGroupBox("Dataset Metadata")
        meta_box.setStyleSheet(self._group_style())
        meta_form = QFormLayout(meta_box)
        meta_form.setSpacing(6)

        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Auto from filename")
        meta_form.addRow("Name:", self._name_edit)

        self._fs_spin = QDoubleSpinBox()
        self._fs_spin.setRange(1.0, 100e9)
        self._fs_spin.setDecimals(1)
        self._fs_spin.setValue(DEFAULT_FS)
        self._fs_spin.setSuffix(" Hz")
        self._fs_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        meta_form.addRow("Sampling rate:", self._fs_spin)

        self._nbits_spin = QSpinBox()
        self._nbits_spin.setRange(1, 32)
        self._nbits_spin.setValue(DEFAULT_NBITS)
        self._nbits_spin.setSuffix(" bits")
        meta_form.addRow("Resolution:", self._nbits_spin)

        self._fsr_spin = QDoubleSpinBox()
        self._fsr_spin.setRange(0.001, 1e6)
        self._fsr_spin.setDecimals(4)
        self._fsr_spin.setValue(DEFAULT_FULL_SCALE)
        self._fsr_spin.setSuffix(" V")
        self._fsr_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        meta_form.addRow("Full-scale range:", self._fsr_spin)

        self._tone_spin = QDoubleSpinBox()
        self._tone_spin.setRange(0.0, 50e9)
        self._tone_spin.setDecimals(1)
        self._tone_spin.setValue(0.0)
        self._tone_spin.setSuffix(" Hz")
        self._tone_spin.setSpecialValueText("0 (auto-detect)")
        self._tone_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        meta_form.addRow("Tone frequency:", self._tone_spin)

        self._window_combo = QComboBox()
        self._window_combo.addItems(WINDOW_TYPES)
        self._window_combo.setCurrentText("hann")
        meta_form.addRow("Window type:", self._window_combo)

        self._diff_check = QCheckBox("Differential input")
        meta_form.addRow(self._diff_check)

        left_layout.addWidget(meta_box)

        # -- Import button -----------------------------------------------------
        self._import_btn = QPushButton("Import Dataset")
        self._import_btn.setMinimumHeight(36)
        self._import_btn.setEnabled(False)
        self._import_btn.setStyleSheet(
            "QPushButton { background-color: #27ae60; color: white; "
            "font-weight: bold; font-size: 11pt; border: none; "
            "border-radius: 5px; padding: 6px 16px; }"
            "QPushButton:hover { background-color: #2ecc71; }"
            "QPushButton:pressed { background-color: #1e8449; }"
            "QPushButton:disabled { background-color: #bdc3c7; color: #7f8c8d; }"
        )
        self._import_btn.clicked.connect(self._on_import)
        left_layout.addWidget(self._import_btn)

        # -- Demo buttons ------------------------------------------------------
        demo_box = QGroupBox("Quick Load Demo Data")
        demo_box.setStyleSheet(self._group_style())
        demo_layout = QVBoxLayout(demo_box)
        demo_layout.setSpacing(6)

        demo_btn_style = (
            "QPushButton { background-color: #3498db; color: white; "
            "font-weight: bold; border: none; border-radius: 4px; "
            "padding: 6px 12px; font-size: 9pt; }"
            "QPushButton:hover { background-color: #5dade2; }"
            "QPushButton:pressed { background-color: #2471a3; }"
        )

        self._demo_sine_btn = QPushButton("Load Demo: Sine Wave")
        self._demo_sine_btn.setStyleSheet(demo_btn_style)
        self._demo_sine_btn.clicked.connect(self._on_load_demo_sine)
        demo_layout.addWidget(self._demo_sine_btn)

        self._demo_adc_btn = QPushButton("Load Demo: ADC Output")
        self._demo_adc_btn.setStyleSheet(demo_btn_style)
        self._demo_adc_btn.clicked.connect(self._on_load_demo_adc)
        demo_layout.addWidget(self._demo_adc_btn)

        self._demo_noise_btn = QPushButton("Load Demo: Noise Signal")
        self._demo_noise_btn.setStyleSheet(demo_btn_style)
        self._demo_noise_btn.clicked.connect(self._on_load_demo_noise)
        demo_layout.addWidget(self._demo_noise_btn)

        left_layout.addWidget(demo_box)

        left_layout.addStretch(1)
        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # =====================================================================
        #  CENTRE PANEL -- data preview table
        # =====================================================================
        centre_widget = QWidget()
        centre_layout = QVBoxLayout(centre_widget)
        centre_layout.setContentsMargins(4, 4, 4, 4)
        centre_layout.setSpacing(4)

        preview_label = QLabel("File Preview")
        preview_label.setStyleSheet(
            "font-weight: bold; font-size: 11pt; color: #2c3e50;"
        )
        centre_layout.addWidget(preview_label)

        self._preview_table = DataPreviewTable()
        self._preview_table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        centre_layout.addWidget(self._preview_table)

        splitter.addWidget(centre_widget)

        # =====================================================================
        #  RIGHT PANEL -- import summary
        # =====================================================================
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setMinimumWidth(220)
        right_scroll.setMaximumWidth(320)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(10, 10, 10, 10)

        summary_label = QLabel("Dataset Summary")
        summary_label.setStyleSheet(
            "font-weight: bold; font-size: 12pt; color: #2c3e50;"
        )
        summary_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(summary_label)

        self._summary_frame = QFrame()
        self._summary_frame.setFrameShape(QFrame.StyledPanel)
        self._summary_frame.setStyleSheet(
            "QFrame { background-color: #f8f9f9; border: 1px solid #d5d8dc; "
            "border-radius: 6px; padding: 10px; }"
        )
        summary_form = QFormLayout(self._summary_frame)
        summary_form.setSpacing(8)
        summary_form.setContentsMargins(12, 12, 12, 12)

        self._sum_labels: dict[str, QLabel] = {}
        summary_fields = [
            ("num_samples", "Samples:"),
            ("fs", "Sampling Rate:"),
            ("duration", "Duration:"),
            ("mean", "Mean:"),
            ("rms", "RMS:"),
            ("peak_to_peak", "Peak-to-Peak:"),
            ("data_min", "Min:"),
            ("data_max", "Max:"),
        ]
        for key, label_text in summary_fields:
            val_label = QLabel("--")
            val_label.setStyleSheet("font-weight: bold; font-size: 10pt;")
            self._sum_labels[key] = val_label
            row_label = QLabel(label_text)
            row_label.setStyleSheet("font-size: 10pt; color: #555;")
            summary_form.addRow(row_label, val_label)

        right_layout.addWidget(self._summary_frame)

        # Dataset combo for reference (informational)
        ds_box = QGroupBox("Loaded Datasets")
        ds_box.setStyleSheet(self._group_style())
        ds_inner = QVBoxLayout(ds_box)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setPlaceholderText("No datasets loaded")
        ds_inner.addWidget(self.dataset_combo)
        right_layout.addWidget(ds_box)

        right_layout.addStretch(1)
        right_scroll.setWidget(right_widget)
        splitter.addWidget(right_scroll)

        # ---- Splitter proportions --------------------------------------------
        splitter.setStretchFactor(0, 0)  # left: fixed
        splitter.setStretchFactor(1, 1)  # centre: expand
        splitter.setStretchFactor(2, 0)  # right: fixed

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(splitter)
        self.setLayout(outer_layout)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Repopulate the dataset combo from ``parent.datasets``."""
        datasets = getattr(self._parent, "datasets", {})
        self.dataset_combo.clear()
        for name in datasets:
            self.dataset_combo.addItem(name)

    # ------------------------------------------------------------------
    #  Slots -- file browsing
    # ------------------------------------------------------------------

    def _on_browse(self) -> None:
        """Open a file dialog to select a data file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Data File",
            "",
            "All Data Files (*.csv *.txt *.tsv *.dat *.xls *.xlsx);;"
            "CSV Files (*.csv);;"
            "Text Files (*.txt *.tsv *.dat);;"
            "Excel Files (*.xls *.xlsx);;"
            "All Files (*)",
        )
        if not filepath:
            return

        self._current_filepath = filepath
        self._filepath_edit.setText(filepath)

        # File info
        try:
            fsize = os.path.getsize(filepath)
            ext = Path(filepath).suffix.lower()
            size_str = self._format_size(fsize)
            self._file_info_label.setText(
                f"Type: {ext}  |  Size: {size_str}"
            )
        except OSError:
            self._file_info_label.setText("Unable to read file info.")

        # Auto-fill name
        if not self._name_edit.text():
            self._name_edit.setText(Path(filepath).stem)

        # Detect columns
        try:
            headers = parse_columns(filepath)
            self._detected_headers = headers
            self._data_col_combo.clear()
            self._time_col_combo.clear()
            self._data_col_combo.addItem("Auto (first numeric)")
            self._time_col_combo.addItem("None - use index")
            for h in headers:
                self._data_col_combo.addItem(h)
                self._time_col_combo.addItem(h)
        except Exception:
            self._detected_headers = []

        # Preview
        try:
            rows = preview_file(filepath, max_rows=20)
            if rows:
                headers_for_table = self._detected_headers if self._detected_headers else None
                self._preview_table.load_data(rows, headers=headers_for_table)
            else:
                self._preview_table.clear_data()
        except Exception as exc:
            self._log(f"Preview failed: {exc}", "warning")
            self._preview_table.clear_data()

        self._import_btn.setEnabled(True)

    # ------------------------------------------------------------------
    #  Slots -- import
    # ------------------------------------------------------------------

    def _on_import(self) -> None:
        """Import the selected file and register it as a dataset."""
        if not self._current_filepath:
            self._log("No file selected.", "warning")
            return

        try:
            name = self._name_edit.text().strip()
            if not name:
                name = Path(self._current_filepath).stem

            dataset = auto_import(
                self._current_filepath,
                name=name,
                fs=self._fs_spin.value(),
                nbits=self._nbits_spin.value(),
                full_scale=self._fsr_spin.value(),
                tone_freq=self._tone_spin.value(),
                window_type=self._window_combo.currentText(),
            )
            dataset.differential = self._diff_check.isChecked()

            self._parent.add_dataset(dataset)
            self._update_summary(dataset)
            self._log(
                f"Imported '{dataset.name}': {dataset.num_samples:,} samples "
                f"@ {dataset.fs:,.0f} Hz",
                "success",
            )

        except Exception as exc:
            self._log(f"Import failed: {exc}", "error")
            QMessageBox.critical(self, "Import Error", str(exc))

    # ------------------------------------------------------------------
    #  Slots -- demo data
    # ------------------------------------------------------------------

    def _on_load_demo_sine(self) -> None:
        """Generate and register a demo sine wave dataset."""
        try:
            ds = generate_sine_wave(
                fs=1e6, freq=10e3, amplitude=0.9,
                num_samples=8192, noise_rms=0.001,
                num_harmonics=3, nbits=14, full_scale=2.0,
            )
            self._parent.add_dataset(ds)
            self._update_summary(ds)
            self._log(f"Loaded demo sine wave: '{ds.name}'", "success")
        except Exception as exc:
            self._log(f"Demo sine generation failed: {exc}", "error")

    def _on_load_demo_adc(self) -> None:
        """Generate and register a demo ADC output dataset."""
        try:
            ds = generate_adc_output(
                fs=2e6, freq=50e3, amplitude=0.95,
                num_samples=65536, nbits=12, noise_lsb=0.5,
                num_harmonics=5, full_scale=2.0,
            )
            self._parent.add_dataset(ds)
            self._update_summary(ds)
            self._log(f"Loaded demo ADC output: '{ds.name}'", "success")
        except Exception as exc:
            self._log(f"Demo ADC generation failed: {exc}", "error")

    def _on_load_demo_noise(self) -> None:
        """Generate and register a demo noise signal dataset."""
        try:
            ds = generate_noise_signal(
                fs=1e6, duration=0.01,
                white_noise_rms=1e-3,
                flicker_corner=1e3, flicker_amplitude=1e-3,
            )
            self._parent.add_dataset(ds)
            self._update_summary(ds)
            self._log(f"Loaded demo noise signal: '{ds.name}'", "success")
        except Exception as exc:
            self._log(f"Demo noise generation failed: {exc}", "error")

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _update_summary(self, ds) -> None:
        """Update the right-panel summary labels from a DataSet."""
        s = ds.summary()
        self._sum_labels["num_samples"].setText(f"{s['num_samples']:,}")
        self._sum_labels["fs"].setText(f"{s['fs']:,.1f} Hz")
        self._sum_labels["duration"].setText(f"{s['duration']:.6g} s")
        self._sum_labels["mean"].setText(f"{s['mean']:.6g}")
        self._sum_labels["rms"].setText(f"{s['rms']:.6g}")
        self._sum_labels["peak_to_peak"].setText(f"{s['peak_to_peak']:.6g}")
        self._sum_labels["data_min"].setText(f"{s['data_min']:.6g}")
        self._sum_labels["data_max"].setText(f"{s['data_max']:.6g}")

    def _log(self, message: str, level: str = "info") -> None:
        """Forward a log message to the main window."""
        if hasattr(self._parent, "log"):
            self._parent.log(message, level)

    @staticmethod
    def _format_size(nbytes: int) -> str:
        """Format a byte count as a human-readable string."""
        for unit in ("B", "KB", "MB", "GB"):
            if nbytes < 1024:
                return f"{nbytes:.1f} {unit}"
            nbytes /= 1024
        return f"{nbytes:.1f} TB"

    @staticmethod
    def _group_style() -> str:
        """Return a consistent QGroupBox stylesheet."""
        return (
            "QGroupBox { font-weight: bold; font-size: 10pt; "
            "border: 1px solid #d5d8dc; border-radius: 5px; "
            "margin-top: 10px; padding-top: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 8px; }"
        )
