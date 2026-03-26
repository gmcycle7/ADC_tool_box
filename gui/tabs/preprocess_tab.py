"""Data Preprocessing tab for the ADC/DAC Analysis Toolbox.

Provides interactive preprocessing operations (mean removal, detrending,
smoothing, FIR filtering, normalisation, cropping, resampling) with
before/after visualisation and statistics comparison.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.config import COLORS, PLOT_STYLE
from core.data_model import DataSet
from analysis.preprocessing import (
    crop_data,
    detrend_data,
    fir_smooth,
    moving_average,
    normalize_fullscale,
    remove_mean,
    resample_data,
)
from gui.widgets.plot_widget import PlotWidget


# Mapping from display name to internal key
_OPERATIONS = [
    ("Remove Mean", "remove_mean"),
    ("Detrend", "detrend"),
    ("Moving Average", "moving_avg"),
    ("FIR Smooth", "fir_smooth"),
    ("Normalize to Full Scale", "normalize"),
    ("Crop Range", "crop"),
    ("Resample", "resample"),
]

# Index for stacked parameter pages (must match _OPERATIONS order)
_PAGE_NONE = 0       # Remove Mean, Detrend (no params)
_PAGE_MOV_AVG = 1
_PAGE_FIR = 2
_PAGE_NORMALIZE = 3
_PAGE_CROP = 4
_PAGE_RESAMPLE = 5

# Map operation key -> stacked page index
_OP_PAGE = {
    "remove_mean": _PAGE_NONE,
    "detrend": _PAGE_NONE,
    "moving_avg": _PAGE_MOV_AVG,
    "fir_smooth": _PAGE_FIR,
    "normalize": _PAGE_NORMALIZE,
    "crop": _PAGE_CROP,
    "resample": _PAGE_RESAMPLE,
}


class PreprocessTab(QWidget):
    """Tab widget for data preprocessing operations.

    Parameters
    ----------
    parent : QWidget
        The main window, expected to expose ``datasets`` (dict),
        ``results`` (list), ``add_dataset()``, and ``log()``.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent
        self._processed_data: Optional[np.ndarray] = None
        self._source_dataset_name: Optional[str] = None

        self._build_ui()
        self._connect_signals()

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # --- LEFT panel ---
        left_panel = self._build_left_panel()
        left_panel.setFixedWidth(280)
        main_layout.addWidget(left_panel)

        # --- CENTER panel (plot) ---
        self.plot_widget = PlotWidget(self)
        self.plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.plot_widget, stretch=1)

        # --- RIGHT panel (stats) ---
        right_panel = self._build_right_panel()
        right_panel.setFixedWidth(280)
        main_layout.addWidget(right_panel)

    # -- Left panel --------------------------------------------------------

    def _build_left_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Dataset selector
        ds_group = QGroupBox("Source Dataset")
        ds_layout = QVBoxLayout(ds_group)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setToolTip("Select source dataset for preprocessing")
        ds_layout.addWidget(self.dataset_combo)
        layout.addWidget(ds_group)

        # Operation selector
        op_group = QGroupBox("Operation")
        op_layout = QVBoxLayout(op_group)
        self.operation_combo = QComboBox()
        for display_name, _ in _OPERATIONS:
            self.operation_combo.addItem(display_name)
        op_layout.addWidget(self.operation_combo)
        layout.addWidget(op_group)

        # Operation-specific parameters (stacked widget)
        params_group = QGroupBox("Parameters")
        params_layout = QVBoxLayout(params_group)
        self.params_stack = QStackedWidget()

        # Page 0: No parameters (Remove Mean, Detrend)
        page_none = QWidget()
        page_none_layout = QVBoxLayout(page_none)
        page_none_layout.addWidget(
            QLabel("No additional parameters required.")
        )
        page_none_layout.addStretch()
        self.params_stack.addWidget(page_none)

        # Page 1: Moving Average
        page_mov_avg = QWidget()
        mov_avg_layout = QFormLayout(page_mov_avg)
        mov_avg_layout.setLabelAlignment(Qt.AlignRight)
        self.ma_window_spin = QSpinBox()
        self.ma_window_spin.setRange(1, 100000)
        self.ma_window_spin.setValue(5)
        self.ma_window_spin.setToolTip("Moving average window size (samples)")
        mov_avg_layout.addRow("Window Size:", self.ma_window_spin)
        self.params_stack.addWidget(page_mov_avg)

        # Page 2: FIR Smooth
        page_fir = QWidget()
        fir_layout = QFormLayout(page_fir)
        fir_layout.setLabelAlignment(Qt.AlignRight)
        self.fir_taps_spin = QSpinBox()
        self.fir_taps_spin.setRange(3, 10001)
        self.fir_taps_spin.setValue(21)
        self.fir_taps_spin.setSingleStep(2)
        self.fir_taps_spin.setToolTip("Number of FIR filter taps (odd, >= 3)")
        fir_layout.addRow("Num Taps:", self.fir_taps_spin)

        self.fir_cutoff_spin = QDoubleSpinBox()
        self.fir_cutoff_spin.setRange(0.001, 0.999)
        self.fir_cutoff_spin.setValue(0.1)
        self.fir_cutoff_spin.setSingleStep(0.01)
        self.fir_cutoff_spin.setDecimals(3)
        self.fir_cutoff_spin.setToolTip(
            "Normalized cutoff frequency (0-1, where 1 = Nyquist)"
        )
        fir_layout.addRow("Cutoff Ratio:", self.fir_cutoff_spin)
        self.params_stack.addWidget(page_fir)

        # Page 3: Normalize
        page_norm = QWidget()
        norm_layout = QFormLayout(page_norm)
        norm_layout.setLabelAlignment(Qt.AlignRight)
        self.norm_fullscale_spin = QDoubleSpinBox()
        self.norm_fullscale_spin.setRange(0.001, 1e9)
        self.norm_fullscale_spin.setValue(2.0)
        self.norm_fullscale_spin.setSingleStep(0.1)
        self.norm_fullscale_spin.setDecimals(6)
        self.norm_fullscale_spin.setToolTip(
            "Full-scale peak-to-peak value for normalization"
        )
        norm_layout.addRow("Full Scale:", self.norm_fullscale_spin)
        self.params_stack.addWidget(page_norm)

        # Page 4: Crop
        page_crop = QWidget()
        crop_layout = QFormLayout(page_crop)
        crop_layout.setLabelAlignment(Qt.AlignRight)
        self.crop_start_spin = QSpinBox()
        self.crop_start_spin.setRange(0, 0)
        self.crop_start_spin.setValue(0)
        self.crop_start_spin.setToolTip("Start index (inclusive)")
        crop_layout.addRow("Start Index:", self.crop_start_spin)

        self.crop_end_spin = QSpinBox()
        self.crop_end_spin.setRange(0, 0)
        self.crop_end_spin.setValue(0)
        self.crop_end_spin.setToolTip("End index (exclusive)")
        crop_layout.addRow("End Index:", self.crop_end_spin)
        self.params_stack.addWidget(page_crop)

        # Page 5: Resample
        page_resample = QWidget()
        resample_layout = QFormLayout(page_resample)
        resample_layout.setLabelAlignment(Qt.AlignRight)
        self.resample_fs_spin = QDoubleSpinBox()
        self.resample_fs_spin.setRange(1.0, 1e12)
        self.resample_fs_spin.setValue(1e6)
        self.resample_fs_spin.setSingleStep(1000.0)
        self.resample_fs_spin.setDecimals(1)
        self.resample_fs_spin.setToolTip("Target sampling rate in Hz")
        resample_layout.addRow("Target Fs (Hz):", self.resample_fs_spin)
        self.params_stack.addWidget(page_resample)

        params_layout.addWidget(self.params_stack)
        layout.addWidget(params_group)

        # Apply & Preview button
        self.apply_button = QPushButton("Apply && Preview")
        self.apply_button.setMinimumHeight(34)
        self.apply_button.setStyleSheet(
            "QPushButton { background-color: #1a3c5e; color: white; "
            "font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #2d6a9f; }"
            "QPushButton:disabled { background-color: #aaaaaa; }"
        )
        layout.addWidget(self.apply_button)

        # Save as new dataset
        save_group = QGroupBox("Save Result")
        save_layout = QVBoxLayout(save_group)
        self.new_name_edit = QLineEdit()
        self.new_name_edit.setPlaceholderText("New dataset name...")
        save_layout.addWidget(self.new_name_edit)

        self.save_button = QPushButton("Save as New Dataset")
        self.save_button.setMinimumHeight(30)
        self.save_button.setEnabled(False)
        self.save_button.setStyleSheet(
            "QPushButton { background-color: #28a745; color: white; "
            "font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #218838; }"
            "QPushButton:disabled { background-color: #aaaaaa; }"
        )
        save_layout.addWidget(self.save_button)
        layout.addWidget(save_group)

        layout.addStretch()
        return panel

    # -- Right panel -------------------------------------------------------

    def _build_right_panel(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Before stats
        self.before_group = QGroupBox("Before (Original)")
        self._before_form = QFormLayout(self.before_group)
        self._before_form.setLabelAlignment(Qt.AlignRight)
        self._before_labels: dict[str, QLabel] = {}
        for key, label_text in [
            ("mean", "Mean:"),
            ("rms", "RMS:"),
            ("p2p", "Peak-to-Peak:"),
            ("samples", "Samples:"),
        ]:
            lbl = QLabel("--")
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl.setStyleSheet(
                "QLabel { font-family: 'Consolas', 'Courier New', monospace; "
                "font-size: 12px; }"
            )
            self._before_form.addRow(label_text, lbl)
            self._before_labels[key] = lbl
        layout.addWidget(self.before_group)

        # After stats
        self.after_group = QGroupBox("After (Processed)")
        self._after_form = QFormLayout(self.after_group)
        self._after_form.setLabelAlignment(Qt.AlignRight)
        self._after_labels: dict[str, QLabel] = {}
        for key, label_text in [
            ("mean", "Mean:"),
            ("rms", "RMS:"),
            ("p2p", "Peak-to-Peak:"),
            ("samples", "Samples:"),
        ]:
            lbl = QLabel("--")
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl.setStyleSheet(
                "QLabel { font-family: 'Consolas', 'Courier New', monospace; "
                "font-size: 12px; }"
            )
            self._after_form.addRow(label_text, lbl)
            self._after_labels[key] = lbl
        layout.addWidget(self.after_group)

        # Change summary
        self.change_group = QGroupBox("Change Summary")
        self._change_form = QFormLayout(self.change_group)
        self._change_form.setLabelAlignment(Qt.AlignRight)
        self._change_labels: dict[str, QLabel] = {}
        for key, label_text in [
            ("mean", "Mean Delta:"),
            ("rms", "RMS Delta:"),
            ("p2p", "P2P Delta:"),
            ("samples", "Samples Delta:"),
        ]:
            lbl = QLabel("--")
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl.setStyleSheet(
                "QLabel { font-family: 'Consolas', 'Courier New', monospace; "
                "font-size: 12px; }"
            )
            self._change_form.addRow(label_text, lbl)
            self._change_labels[key] = lbl
        layout.addWidget(self.change_group)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------
    #  Signals
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.operation_combo.currentIndexChanged.connect(self._on_operation_changed)
        self.dataset_combo.currentTextChanged.connect(self._on_dataset_changed)
        self.apply_button.clicked.connect(self._apply_preview)
        self.save_button.clicked.connect(self._save_as_dataset)

    def _on_operation_changed(self, index: int) -> None:
        """Switch stacked parameter page when operation changes."""
        if 0 <= index < len(_OPERATIONS):
            _, op_key = _OPERATIONS[index]
            page = _OP_PAGE.get(op_key, _PAGE_NONE)
            self.params_stack.setCurrentIndex(page)

    def _on_dataset_changed(self, name: str) -> None:
        """Update crop spin box ranges when dataset changes."""
        ds = self._parent.datasets.get(name)
        if ds is None:
            return
        n = ds.num_samples
        self.crop_start_spin.setRange(0, max(0, n - 1))
        self.crop_end_spin.setRange(1, max(1, n))
        self.crop_end_spin.setValue(n)
        # Suggest default full-scale from dataset
        self.norm_fullscale_spin.setValue(ds.full_scale)
        # Set default target Fs from dataset
        self.resample_fs_spin.setValue(ds.fs)

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Refresh the dataset combo box from the parent's dataset dict."""
        current = self.dataset_combo.currentText()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        names = list(self._parent.datasets.keys())
        self.dataset_combo.addItems(names)
        if current in names:
            self.dataset_combo.setCurrentText(current)
        self.dataset_combo.blockSignals(False)
        if self.dataset_combo.currentText():
            self._on_dataset_changed(self.dataset_combo.currentText())

    # ------------------------------------------------------------------
    #  Core logic
    # ------------------------------------------------------------------

    def _apply_preview(self) -> None:
        """Execute the selected preprocessing operation and update display."""
        name = self.dataset_combo.currentText()
        if not name:
            self._parent.log("Preprocess: no dataset selected.", "warning")
            return

        ds = self._parent.datasets.get(name)
        if ds is None:
            self._parent.log(f"Preprocess: dataset '{name}' not found.", "error")
            return

        op_index = self.operation_combo.currentIndex()
        if op_index < 0 or op_index >= len(_OPERATIONS):
            return
        op_display, op_key = _OPERATIONS[op_index]
        original = ds.data.astype(np.float64)

        try:
            processed = self._execute_operation(op_key, original, ds)
        except Exception as exc:
            self._parent.log(f"Preprocess error: {exc}", "error")
            return

        self._processed_data = processed
        self._source_dataset_name = name
        self.save_button.setEnabled(True)

        # Auto-suggest a name
        if not self.new_name_edit.text():
            self.new_name_edit.setText(f"{name}_{op_key}")

        self._parent.log(
            f"Preprocess: applied '{op_display}' to '{name}'.", "info"
        )

        self._update_plots(original, processed, ds)
        self._update_stats(original, processed)

    def _execute_operation(
        self, op_key: str, data: np.ndarray, ds: DataSet
    ) -> np.ndarray:
        """Dispatch to the appropriate preprocessing function."""
        if op_key == "remove_mean":
            return remove_mean(data)

        if op_key == "detrend":
            return detrend_data(data)

        if op_key == "moving_avg":
            window = self.ma_window_spin.value()
            return moving_average(data, window)

        if op_key == "fir_smooth":
            taps = self.fir_taps_spin.value()
            cutoff = self.fir_cutoff_spin.value()
            return fir_smooth(data, num_taps=taps, cutoff=cutoff)

        if op_key == "normalize":
            fs_val = self.norm_fullscale_spin.value()
            return normalize_fullscale(data, fs_val)

        if op_key == "crop":
            start = self.crop_start_spin.value()
            end = self.crop_end_spin.value()
            return crop_data(data, start, end)

        if op_key == "resample":
            target_fs = self.resample_fs_spin.value()
            return resample_data(data, ds.fs, target_fs)

        raise ValueError(f"Unknown operation: {op_key}")

    # ------------------------------------------------------------------
    #  Save result as new dataset
    # ------------------------------------------------------------------

    def _save_as_dataset(self) -> None:
        """Save the processed data as a new DataSet in the parent."""
        if self._processed_data is None:
            self._parent.log("Preprocess: no processed data to save.", "warning")
            return

        new_name = self.new_name_edit.text().strip()
        if not new_name:
            self._parent.log(
                "Preprocess: please enter a name for the new dataset.", "warning"
            )
            return

        if new_name in self._parent.datasets:
            self._parent.log(
                f"Preprocess: dataset '{new_name}' already exists. "
                "Choose a different name.",
                "warning",
            )
            return

        # Copy metadata from source dataset
        source_name = self._source_dataset_name or ""
        source_ds = self._parent.datasets.get(source_name)

        new_ds = DataSet(
            name=new_name,
            data=self._processed_data.copy(),
            fs=source_ds.fs if source_ds else 1e6,
            nbits=source_ds.nbits if source_ds else 12,
            full_scale=source_ds.full_scale if source_ds else 2.0,
            tone_freq=source_ds.tone_freq if source_ds else 0.0,
            differential=source_ds.differential if source_ds else False,
            window_type=source_ds.window_type if source_ds else "hann",
            metadata={
                **(source_ds.metadata if source_ds else {}),
                "preprocessing_source": source_name,
                "preprocessing_operation": self.operation_combo.currentText(),
            },
        )

        # Handle resample: update fs on the new dataset
        op_index = self.operation_combo.currentIndex()
        if 0 <= op_index < len(_OPERATIONS):
            _, op_key = _OPERATIONS[op_index]
            if op_key == "resample":
                new_ds.fs = self.resample_fs_spin.value()

        self._parent.add_dataset(new_ds)
        self._parent.log(
            f"Preprocess: saved processed data as '{new_name}' "
            f"({new_ds.num_samples} samples).",
            "info",
        )

        # Reset
        self._processed_data = None
        self.save_button.setEnabled(False)
        self.new_name_edit.clear()

    # ------------------------------------------------------------------
    #  Plot update
    # ------------------------------------------------------------------

    def _update_plots(
        self,
        original: np.ndarray,
        processed: np.ndarray,
        ds: DataSet,
    ) -> None:
        """Redraw the two-subplot figure: original (top) and processed (bottom)."""
        fig = self.plot_widget.get_figure()
        fig.clear()

        lw = PLOT_STYLE.get("line_width", 1.2)
        title_size = PLOT_STYLE.get("title_size", 13)
        label_size = PLOT_STYLE.get("label_size", 11)

        # --- Top subplot: original data ---
        ax1 = fig.add_subplot(2, 1, 1)
        x_orig = np.arange(len(original))
        ax1.plot(
            x_orig, original,
            color=COLORS.get("measured", "#1f77b4"),
            linewidth=lw,
            alpha=0.85,
        )
        ax1.set_title("Original Data", fontsize=title_size)
        ax1.set_xlabel("Sample Index", fontsize=label_size)
        ax1.set_ylabel("Amplitude", fontsize=label_size)
        ax1.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )

        # --- Bottom subplot: processed data ---
        ax2 = fig.add_subplot(2, 1, 2)
        x_proc = np.arange(len(processed))
        ax2.plot(
            x_proc, processed,
            color=COLORS.get("signal", "#2ca02c"),
            linewidth=lw,
            alpha=0.85,
        )
        ax2.set_title("Processed Data", fontsize=title_size)
        ax2.set_xlabel("Sample Index", fontsize=label_size)
        ax2.set_ylabel("Amplitude", fontsize=label_size)
        ax2.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )

        self.plot_widget.refresh()

    # ------------------------------------------------------------------
    #  Statistics update
    # ------------------------------------------------------------------

    def _update_stats(self, original: np.ndarray, processed: np.ndarray) -> None:
        """Compute and display before/after/change statistics."""
        before = self._compute_stats(original)
        after = self._compute_stats(processed)

        for key in ("mean", "rms", "p2p", "samples"):
            b_val = before[key]
            a_val = after[key]

            self._before_labels[key].setText(self._format_stat(b_val))
            self._after_labels[key].setText(self._format_stat(a_val))

            delta = a_val - b_val
            delta_str = self._format_stat(delta, signed=True)
            # Color: green if absolute value decreased or unchanged, red if increased
            if key == "samples":
                color = "#333333"
            elif abs(a_val) <= abs(b_val):
                color = "#28a745"
            else:
                color = "#d62728"
            self._change_labels[key].setText(delta_str)
            self._change_labels[key].setStyleSheet(
                f"QLabel {{ font-family: 'Consolas', 'Courier New', monospace; "
                f"font-size: 12px; color: {color}; }}"
            )

    @staticmethod
    def _compute_stats(data: np.ndarray) -> dict:
        """Compute basic statistics for a 1-D array."""
        arr = np.asarray(data, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "rms": float(np.sqrt(np.mean(arr ** 2))),
            "p2p": float(np.ptp(arr)),
            "samples": float(arr.size),
        }

    @staticmethod
    def _format_stat(value: float, signed: bool = False) -> str:
        """Format a statistic value for display."""
        if value == int(value) and abs(value) < 1e12:
            # Integer-like (e.g. sample count)
            if signed and value > 0:
                return f"+{int(value)}"
            return str(int(value))
        if abs(value) >= 1e6 or (abs(value) < 1e-3 and abs(value) > 0):
            if signed and value > 0:
                return f"+{value:.4e}"
            return f"{value:.4e}"
        if signed and value > 0:
            return f"+{value:.6g}"
        return f"{value:.6g}"
