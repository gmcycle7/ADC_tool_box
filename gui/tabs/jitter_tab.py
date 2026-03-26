"""Jitter Analysis tab for the ADC/DAC Analysis Toolbox.

Provides period jitter, cycle-to-cycle jitter, and Time Interval Error
(TIE) analysis with threshold-crossing detection on periodic signals.
"""

from __future__ import annotations

import traceback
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
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.config import COLORS
from core.data_model import AnalysisResult
from gui.widgets.plot_widget import PlotWidget


class JitterTab(QWidget):
    """Jitter / timing analysis tab."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._parent = parent
        self._result: Optional[AnalysisResult] = None
        self._build_ui()

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        # --- LEFT panel ---------------------------------------------------
        left_panel = self._build_left_panel()
        left_panel.setFixedWidth(240)
        main_layout.addWidget(left_panel)

        # --- CENTER panel -------------------------------------------------
        self._plot_widget = PlotWidget(self)
        self._plot_widget.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        main_layout.addWidget(self._plot_widget, stretch=1)

        # --- RIGHT panel --------------------------------------------------
        right_panel = self._build_right_panel()
        right_panel.setFixedWidth(260)
        main_layout.addWidget(right_panel)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(6)

        # Dataset selector
        ds_group = QGroupBox("Dataset")
        ds_layout = QVBoxLayout(ds_group)
        self._dataset_combo = QComboBox()
        self._dataset_combo.setToolTip(
            "Select a periodic signal for jitter analysis"
        )
        ds_layout.addWidget(self._dataset_combo)
        btn_refresh = QPushButton("Refresh List")
        btn_refresh.clicked.connect(self.refresh_datasets)
        ds_layout.addWidget(btn_refresh)
        layout.addWidget(ds_group)

        # Parameters
        param_group = QGroupBox("Parameters")
        param_form = QFormLayout(param_group)

        self._threshold_spin = QDoubleSpinBox()
        self._threshold_spin.setRange(-1e6, 1e6)
        self._threshold_spin.setValue(0.0)
        self._threshold_spin.setDecimals(4)
        self._threshold_spin.setSuffix(" V")
        self._threshold_spin.setToolTip("Crossing threshold voltage")
        param_form.addRow("Threshold:", self._threshold_spin)

        self._period_spin = QDoubleSpinBox()
        self._period_spin.setRange(0.0, 1e6)
        self._period_spin.setValue(0.0)
        self._period_spin.setDecimals(6)
        self._period_spin.setSuffix(" s")
        self._period_spin.setSpecialValueText("Auto-detect")
        self._period_spin.setToolTip(
            "Expected period in seconds (0 = auto-detect from data)"
        )
        param_form.addRow("Expected Period:", self._period_spin)

        self._edge_combo = QComboBox()
        self._edge_combo.addItems(["rising", "falling", "both"])
        self._edge_combo.setToolTip("Which edge(s) to detect")
        param_form.addRow("Edge Type:", self._edge_combo)

        layout.addWidget(param_group)

        # Action buttons
        btn_group = QGroupBox("Actions")
        btn_layout = QVBoxLayout(btn_group)

        btn_analyze = QPushButton("Analyze")
        btn_analyze.setStyleSheet(
            "QPushButton { font-weight: bold; padding: 6px; }"
        )
        btn_analyze.clicked.connect(self._on_analyze)
        btn_layout.addWidget(btn_analyze)

        btn_demo = QPushButton("Generate Clock Demo")
        btn_demo.clicked.connect(self._on_generate_demo)
        btn_layout.addWidget(btn_demo)

        layout.addWidget(btn_group)

        layout.addStretch()
        return panel

    def _build_right_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        title = QLabel("Results")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        results_widget = QWidget()
        results_form = QFormLayout(results_widget)
        results_form.setLabelAlignment(Qt.AlignRight)
        results_form.setContentsMargins(4, 4, 4, 4)
        results_form.setSpacing(4)

        self._lbl_period_mean = QLabel("--")
        self._lbl_period_jitter_rms = QLabel("--")
        self._lbl_period_jitter_pp = QLabel("--")
        self._lbl_cc_jitter_rms = QLabel("--")
        self._lbl_tie_rms = QLabel("--")
        self._lbl_tie_pp = QLabel("--")
        self._lbl_num_crossings = QLabel("--")

        results_form.addRow("Period Mean:", self._lbl_period_mean)
        results_form.addRow("Period Jitter RMS:", self._lbl_period_jitter_rms)
        results_form.addRow("Period Jitter P-P:", self._lbl_period_jitter_pp)
        results_form.addRow("C2C Jitter RMS:", self._lbl_cc_jitter_rms)
        results_form.addRow("TIE RMS:", self._lbl_tie_rms)
        results_form.addRow("TIE P-P:", self._lbl_tie_pp)
        results_form.addRow("Num Crossings:", self._lbl_num_crossings)

        scroll.setWidget(results_widget)
        layout.addWidget(scroll)

        layout.addStretch()
        return panel

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Refresh the dataset combo box from parent.datasets."""
        self._dataset_combo.clear()
        if self._parent and hasattr(self._parent, "datasets"):
            for name in self._parent.datasets:
                self._dataset_combo.addItem(name)

    # ------------------------------------------------------------------
    #  Slots
    # ------------------------------------------------------------------

    def _on_generate_demo(self) -> None:
        """Generate a clock demo dataset and add to parent datasets."""
        try:
            from demo.generators import generate_clock_signal

            dataset = generate_clock_signal(
                fs=1e9,
                freq=100e6,
                num_periods=1000,
                jitter_rms_ps=5.0,
                amplitude=1.0,
            )
            if self._parent and hasattr(self._parent, "add_dataset"):
                self._parent.add_dataset(dataset)
            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(
                    f"Generated clock demo: {dataset.name}", "info"
                )
            self.refresh_datasets()
            idx = self._dataset_combo.findText(dataset.name)
            if idx >= 0:
                self._dataset_combo.setCurrentIndex(idx)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Demo Generation Error",
                f"Failed to generate clock demo:\n{exc}",
            )

    def _on_analyze(self) -> None:
        """Run jitter analysis on the selected dataset."""
        ds_name = self._dataset_combo.currentText()
        if not ds_name:
            QMessageBox.warning(
                self, "No Dataset", "Please select a dataset first."
            )
            return

        if not self._parent or not hasattr(self._parent, "datasets"):
            QMessageBox.warning(self, "Error", "Parent window not available.")
            return

        dataset = self._parent.datasets.get(ds_name)
        if dataset is None:
            QMessageBox.warning(
                self, "Dataset Not Found", f"Dataset '{ds_name}' not found."
            )
            return

        try:
            from analysis.jitter_analysis import analyze_jitter

            threshold = self._threshold_spin.value()
            expected_period = self._period_spin.value()
            edge_type = self._edge_combo.currentText()

            result = analyze_jitter(
                dataset=dataset,
                threshold=threshold,
                expected_period=expected_period if expected_period > 0 else None,
                crossing_direction=edge_type,
            )
            self._result = result
            self._update_results(result)
            self._update_plots(result)

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(result.description, "info")

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Analysis Error",
                f"Jitter analysis failed:\n{exc}\n\n"
                f"{traceback.format_exc()}",
            )

    # ------------------------------------------------------------------
    #  Result display
    # ------------------------------------------------------------------

    @staticmethod
    def _format_time(value: float) -> str:
        """Format a time value with appropriate SI prefix."""
        if np.isnan(value):
            return "N/A"
        abs_val = abs(value)
        if abs_val == 0:
            return "0 s"
        if abs_val < 1e-12:
            return f"{value * 1e15:.3f} fs"
        if abs_val < 1e-9:
            return f"{value * 1e12:.3f} ps"
        if abs_val < 1e-6:
            return f"{value * 1e9:.3f} ns"
        if abs_val < 1e-3:
            return f"{value * 1e6:.3f} us"
        if abs_val < 1.0:
            return f"{value * 1e3:.3f} ms"
        return f"{value:.6f} s"

    def _update_results(self, result: AnalysisResult) -> None:
        """Populate right-panel labels from analysis result."""
        m = result.metrics

        period_mean = m.get("period_mean", float("nan"))
        pj_rms = m.get("period_jitter_rms", float("nan"))
        pj_pp = m.get("period_jitter_pp", float("nan"))
        cc_rms = m.get("cc_jitter_rms", float("nan"))
        tie_rms = m.get("tie_rms", float("nan"))
        tie_pp = m.get("tie_pp", float("nan"))
        n_crossings = m.get("num_crossings", 0)

        self._lbl_period_mean.setText(self._format_time(period_mean))
        self._lbl_period_jitter_rms.setText(self._format_time(pj_rms))
        self._lbl_period_jitter_pp.setText(self._format_time(pj_pp))
        self._lbl_cc_jitter_rms.setText(self._format_time(cc_rms))
        self._lbl_tie_rms.setText(self._format_time(tie_rms))
        self._lbl_tie_pp.setText(self._format_time(tie_pp))
        self._lbl_num_crossings.setText(str(n_crossings))

    def _update_plots(self, result: AnalysisResult) -> None:
        """Draw 3 subplots: TIE, period histogram, period vs index."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        pd = result.plots_data
        crossings = pd.get("crossings", np.array([]))
        periods = pd.get("periods", np.array([]))
        tie = pd.get("tie", np.array([]))
        hist_counts = pd.get("histogram_counts", np.array([]))
        hist_edges = pd.get("histogram_edges", np.array([]))

        m = result.metrics
        n_crossings = m.get("num_crossings", 0)

        color_measured = COLORS.get("measured", "#1f77b4")
        color_signal = COLORS.get("signal", "#2ca02c")
        color_annotation = COLORS.get("annotation", "#ff7f0e")

        # Check for insufficient data
        if n_crossings < 2 or tie.size == 0:
            ax = fig.add_subplot(1, 1, 1)
            warning_msg = (
                "Insufficient data for jitter analysis.\n\n"
                f"Crossings detected: {n_crossings}\n"
                "At least 2 crossings are required.\n\n"
                "Try adjusting the threshold or edge type,\n"
                "or ensure the signal is periodic."
            )
            ax.text(
                0.5, 0.5, warning_msg,
                ha="center", va="center", fontsize=12,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff3cd",
                          edgecolor="#ffc107", alpha=0.9),
            )
            ax.set_title(
                "Jitter Analysis - Warning",
                fontsize=13, fontweight="bold", color="#856404",
            )
            ax.set_axis_off()
            self._plot_widget.refresh()
            return

        # Determine time scale for display
        period_mean = m.get("period_mean", 0)
        if period_mean > 0:
            if period_mean < 1e-9:
                t_scale = 1e12
                t_unit = "ps"
            elif period_mean < 1e-6:
                t_scale = 1e9
                t_unit = "ns"
            elif period_mean < 1e-3:
                t_scale = 1e6
                t_unit = "us"
            else:
                t_scale = 1e3
                t_unit = "ms"
        else:
            t_scale = 1e9
            t_unit = "ns"

        # Jitter values scale (usually much smaller than period)
        pj_rms = m.get("period_jitter_rms", 0)
        if pj_rms > 0:
            if pj_rms < 1e-12:
                j_scale = 1e15
                j_unit = "fs"
            elif pj_rms < 1e-9:
                j_scale = 1e12
                j_unit = "ps"
            elif pj_rms < 1e-6:
                j_scale = 1e9
                j_unit = "ns"
            else:
                j_scale = 1e6
                j_unit = "us"
        else:
            j_scale = 1e12
            j_unit = "ps"

        # -- Subplot 1: TIE vs crossing index ------------------------------
        ax1 = fig.add_subplot(3, 1, 1)
        ax1.plot(
            np.arange(len(tie)), tie * j_scale,
            color=color_measured, linewidth=0.6,
            label="TIE",
        )
        ax1.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax1.set_title(
            "Time Interval Error (TIE)", fontsize=11, fontweight="bold"
        )
        ax1.set_xlabel("Crossing Index")
        ax1.set_ylabel(f"TIE ({j_unit})")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=7, loc="upper right")

        # -- Subplot 2: Period Jitter Histogram ----------------------------
        ax2 = fig.add_subplot(3, 1, 2)
        if hist_counts.size > 0 and hist_edges.size > 1:
            # Compute bin centers
            bin_centers = (hist_edges[:-1] + hist_edges[1:]) / 2.0
            bin_widths = np.diff(hist_edges) * t_scale
            ax2.bar(
                bin_centers * t_scale, hist_counts,
                width=bin_widths,
                color=color_signal, alpha=0.7, edgecolor="none",
            )
            # Mark mean period
            if not np.isnan(period_mean):
                ax2.axvline(
                    period_mean * t_scale, color=color_annotation,
                    linestyle="--", linewidth=1.0, alpha=0.8,
                    label=f"Mean: {period_mean * t_scale:.4f} {t_unit}",
                )
                ax2.legend(fontsize=7, loc="upper right")
        else:
            ax2.text(
                0.5, 0.5, "Insufficient data for histogram",
                ha="center", va="center", fontsize=10,
                transform=ax2.transAxes,
            )
        ax2.set_title(
            "Period Jitter Histogram", fontsize=11, fontweight="bold"
        )
        ax2.set_xlabel(f"Period ({t_unit})")
        ax2.set_ylabel("Count")
        ax2.grid(True, linestyle="--", alpha=0.35)

        # -- Subplot 3: Period vs Index ------------------------------------
        ax3 = fig.add_subplot(3, 1, 3)
        if periods.size > 0:
            ax3.plot(
                np.arange(len(periods)), periods * t_scale,
                color=color_measured, linewidth=0.5,
                label="Period",
            )
            if not np.isnan(period_mean):
                ax3.axhline(
                    period_mean * t_scale, color=color_annotation,
                    linestyle="--", linewidth=1.0, alpha=0.7,
                    label=f"Mean: {period_mean * t_scale:.4f} {t_unit}",
                )
            ax3.legend(fontsize=7, loc="upper right")
        else:
            ax3.text(
                0.5, 0.5, "Insufficient data",
                ha="center", va="center", fontsize=10,
                transform=ax3.transAxes,
            )
        ax3.set_title(
            "Period vs Index", fontsize=11, fontweight="bold"
        )
        ax3.set_xlabel("Period Index")
        ax3.set_ylabel(f"Period ({t_unit})")
        ax3.grid(True, linestyle="--", alpha=0.35)

        self._plot_widget.refresh()
