"""Curve Fitting analysis tab for the ADC/DAC Analysis Toolbox.

Provides linear and polynomial curve fitting with residual analysis,
interactive parameter controls, and a metrics summary panel.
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
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.config import COLORS, PLOT_STYLE
from core.data_model import AnalysisResult
from analysis.curve_fitting import fit_linear, fit_polynomial
from gui.widgets.plot_widget import PlotWidget


class CurveFitTab(QWidget):
    """Tab widget for linear and polynomial curve fitting.

    Parameters
    ----------
    parent : QWidget
        The main window, expected to expose ``datasets`` (dict),
        ``results`` (list), ``add_dataset()``, and ``log()``.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent
        self._last_result: Optional[AnalysisResult] = None

        self._build_ui()
        self._connect_signals()

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # --- LEFT panel ---------------------------------------------------
        left_panel = self._build_left_panel()
        left_panel.setFixedWidth(260)
        main_layout.addWidget(left_panel)

        # --- CENTER panel (plot) ------------------------------------------
        self.plot_widget = PlotWidget(self)
        self.plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.plot_widget, stretch=1)

        # --- RIGHT panel (metrics) ----------------------------------------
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
        ds_group = QGroupBox("Dataset")
        ds_layout = QVBoxLayout(ds_group)
        self.dataset_combo = QComboBox()
        self.dataset_combo.setToolTip("Select dataset for curve fitting")
        ds_layout.addWidget(self.dataset_combo)
        layout.addWidget(ds_group)

        # Fit settings
        fit_group = QGroupBox("Fit Settings")
        fit_layout = QFormLayout(fit_group)
        fit_layout.setLabelAlignment(Qt.AlignRight)

        self.fit_type_combo = QComboBox()
        self.fit_type_combo.addItems(["Linear", "Polynomial"])
        fit_layout.addRow("Fit Type:", self.fit_type_combo)

        self.degree_spin = QSpinBox()
        self.degree_spin.setRange(1, 20)
        self.degree_spin.setValue(3)
        self.degree_spin.setEnabled(False)
        self.degree_spin.setToolTip("Polynomial degree (1-20)")
        fit_layout.addRow("Degree:", self.degree_spin)

        layout.addWidget(fit_group)

        # Fit range
        range_group = QGroupBox("Fit Range")
        range_layout = QFormLayout(range_group)
        range_layout.setLabelAlignment(Qt.AlignRight)

        self.start_idx_spin = QSpinBox()
        self.start_idx_spin.setRange(0, 0)
        self.start_idx_spin.setValue(0)
        self.start_idx_spin.setToolTip("Start index (0 = beginning)")
        range_layout.addRow("Start Index:", self.start_idx_spin)

        self.end_idx_spin = QSpinBox()
        self.end_idx_spin.setRange(0, 0)
        self.end_idx_spin.setValue(0)
        self.end_idx_spin.setToolTip("End index (0 = full range)")
        range_layout.addRow("End Index:", self.end_idx_spin)

        layout.addWidget(range_group)

        # X-axis source
        xaxis_group = QGroupBox("X-Axis Source")
        xaxis_layout = QVBoxLayout(xaxis_group)
        self.xaxis_combo = QComboBox()
        self.xaxis_combo.addItems(["Sample Index", "Time Axis"])
        self.xaxis_combo.setToolTip(
            "Sample Index uses integer indices; Time Axis uses dataset time axis"
        )
        xaxis_layout.addWidget(self.xaxis_combo)
        layout.addWidget(xaxis_group)

        # Fit button
        self.fit_button = QPushButton("Fit")
        self.fit_button.setMinimumHeight(36)
        self.fit_button.setStyleSheet(
            "QPushButton { background-color: #1a3c5e; color: white; "
            "font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #2d6a9f; }"
            "QPushButton:disabled { background-color: #aaaaaa; }"
        )
        layout.addWidget(self.fit_button)

        layout.addStretch()
        return panel

    # -- Right panel -------------------------------------------------------

    def _build_right_panel(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        container = QWidget()
        self._metrics_layout = QVBoxLayout(container)
        self._metrics_layout.setContentsMargins(4, 4, 4, 4)
        self._metrics_layout.setSpacing(8)

        # Metrics group
        self.metrics_group = QGroupBox("Fit Metrics")
        self._metrics_form = QFormLayout(self.metrics_group)
        self._metrics_form.setLabelAlignment(Qt.AlignRight)

        # Placeholder labels (populated after fitting)
        self._metric_labels: dict[str, QLabel] = {}
        self._metrics_layout.addWidget(self.metrics_group)

        # Description
        self.description_label = QLabel("")
        self.description_label.setWordWrap(True)
        self.description_label.setStyleSheet(
            "QLabel { color: #6c757d; font-size: 11px; padding: 4px; }"
        )
        self._metrics_layout.addWidget(self.description_label)

        self._metrics_layout.addStretch()
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------
    #  Signals
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.fit_type_combo.currentTextChanged.connect(self._on_fit_type_changed)
        self.dataset_combo.currentTextChanged.connect(self._on_dataset_changed)
        self.fit_button.clicked.connect(self._run_fit)

    def _on_fit_type_changed(self, text: str) -> None:
        """Enable/disable degree spin box based on fit type."""
        self.degree_spin.setEnabled(text == "Polynomial")

    def _on_dataset_changed(self, name: str) -> None:
        """Update spin box ranges when a different dataset is selected."""
        ds = self._parent.datasets.get(name)
        if ds is None:
            return
        n = ds.num_samples
        self.start_idx_spin.setRange(0, max(0, n - 1))
        self.end_idx_spin.setRange(0, max(0, n))
        self.end_idx_spin.setValue(0)
        self.start_idx_spin.setValue(0)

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
        # Trigger range update for current selection
        if self.dataset_combo.currentText():
            self._on_dataset_changed(self.dataset_combo.currentText())

    # ------------------------------------------------------------------
    #  Core logic
    # ------------------------------------------------------------------

    def _run_fit(self) -> None:
        """Execute the selected curve fit and update plots + metrics."""
        name = self.dataset_combo.currentText()
        if not name:
            self._parent.log("Curve Fit: no dataset selected.", "warning")
            return

        ds = self._parent.datasets.get(name)
        if ds is None:
            self._parent.log(f"Curve Fit: dataset '{name}' not found.", "error")
            return

        y = ds.data.astype(np.float64)

        # Build x-axis
        if self.xaxis_combo.currentText() == "Time Axis":
            x = ds.time_axis.astype(np.float64)
        else:
            x = np.arange(len(y), dtype=np.float64)

        # Determine fit range
        start = self.start_idx_spin.value()
        end = self.end_idx_spin.value()
        fit_range = None
        if start > 0 or end > 0:
            x_min = x[start] if start < len(x) else x[0]
            x_max = x[end - 1] if 0 < end <= len(x) else x[-1]
            if x_min < x_max:
                fit_range = (x_min, x_max)

        fit_type = self.fit_type_combo.currentText()

        try:
            if fit_type == "Linear":
                result = fit_linear(x, y, fit_range=fit_range)
            else:
                degree = self.degree_spin.value()
                result = fit_polynomial(x, y, degree=degree, fit_range=fit_range)
        except Exception as exc:
            self._parent.log(f"Curve Fit error: {exc}", "error")
            return

        self._last_result = result
        self._parent.results.append(result)
        self._parent.log(
            f"Curve Fit: {result.name} completed on '{name}'.", "info"
        )

        self._update_plots(result, fit_type)
        self._update_metrics(result, fit_type)

    # ------------------------------------------------------------------
    #  Plot update
    # ------------------------------------------------------------------

    def _update_plots(self, result: AnalysisResult, fit_type: str) -> None:
        """Redraw the two-subplot figure: data + fit, and residuals."""
        pd = result.plots_data
        x = pd["x"]
        y = pd["y"]
        fit_key = "fit_line" if fit_type == "Linear" else "fit_curve"
        fit_y = pd[fit_key]
        residuals = pd["residuals"]

        x_label = (
            "Time (s)" if self.xaxis_combo.currentText() == "Time Axis"
            else "Sample Index"
        )

        fig = self.plot_widget.get_figure()
        fig.clear()

        lw = PLOT_STYLE.get("line_width", 1.2)
        font_size = PLOT_STYLE.get("font_size", 10)
        title_size = PLOT_STYLE.get("title_size", 13)
        label_size = PLOT_STYLE.get("label_size", 11)

        # --- Top subplot: data + fit overlay ---
        ax1 = fig.add_subplot(2, 1, 1)
        ax1.plot(
            x, y,
            color=COLORS.get("measured", "#1f77b4"),
            linewidth=lw * 0.8,
            alpha=0.7,
            label="Data",
        )
        ax1.plot(
            x, fit_y,
            color=COLORS.get("annotation", "#ff7f0e"),
            linewidth=lw * 1.2,
            label=fit_type + " Fit",
        )
        ax1.set_title(f"{result.name}", fontsize=title_size)
        ax1.set_xlabel(x_label, fontsize=label_size)
        ax1.set_ylabel("Amplitude", fontsize=label_size)
        ax1.legend(fontsize=PLOT_STYLE.get("legend_size", 9))
        ax1.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )

        # --- Bottom subplot: residual error ---
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(
            x, residuals,
            color=COLORS.get("harmonics", "#d62728"),
            linewidth=lw,
            alpha=0.8,
        )
        ax2.axhline(0, color="#888888", linewidth=0.8, linestyle="--")

        # Show RMS band
        rms = result.metrics.get("residual_rms", 0.0)
        if rms > 0:
            ax2.axhline(rms, color=COLORS.get("signal", "#2ca02c"),
                         linewidth=0.7, linestyle=":", label=f"+RMS ({rms:.4g})")
            ax2.axhline(-rms, color=COLORS.get("signal", "#2ca02c"),
                         linewidth=0.7, linestyle=":", label=f"-RMS")
            ax2.legend(fontsize=PLOT_STYLE.get("legend_size", 9))

        ax2.set_title("Residual Error", fontsize=title_size)
        ax2.set_xlabel(x_label, fontsize=label_size)
        ax2.set_ylabel("Residual", fontsize=label_size)
        ax2.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )

        self.plot_widget.refresh()

    # ------------------------------------------------------------------
    #  Metrics update
    # ------------------------------------------------------------------

    def _update_metrics(self, result: AnalysisResult, fit_type: str) -> None:
        """Populate the right-panel metrics form."""
        # Clear existing metric labels
        for lbl in self._metric_labels.values():
            self._metrics_form.removeRow(lbl)
        self._metric_labels.clear()

        if fit_type == "Linear":
            display_order = [
                ("Slope", "slope"),
                ("Intercept", "intercept"),
                ("R-squared", "R_squared"),
                ("Residual RMS", "residual_rms"),
                ("Max Residual", "max_residual"),
            ]
        else:
            display_order = [
                ("Degree", "degree"),
                ("R-squared", "R_squared"),
                ("Residual RMS", "residual_rms"),
                ("Max Residual", "max_residual"),
            ]

        for label_text, key in display_order:
            value = result.metrics.get(key, "N/A")
            value_str = self._format_metric(value)
            lbl = QLabel(value_str)
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl.setStyleSheet(
                "QLabel { font-family: 'Consolas', 'Courier New', monospace; "
                "font-size: 12px; color: #1a3c5e; }"
            )
            self._metrics_form.addRow(f"{label_text}:", lbl)
            self._metric_labels[key] = lbl

        # For polynomial, show coefficients in a separate block
        if fit_type == "Polynomial":
            coeffs = result.metrics.get("coefficients", [])
            if coeffs:
                degree = result.metrics.get("degree", len(coeffs) - 1)
                header = QLabel("Coefficients (highest degree first):")
                header.setStyleSheet(
                    "QLabel { font-weight: bold; font-size: 11px; "
                    "margin-top: 8px; color: #333; }"
                )
                self._metrics_form.addRow(header)
                self._metric_labels["_coeff_header"] = header

                for i, c in enumerate(coeffs):
                    power = degree - i
                    clbl = QLabel(f"{c:.6g}")
                    clbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    clbl.setStyleSheet(
                        "QLabel { font-family: 'Consolas', 'Courier New', "
                        "monospace; font-size: 11px; color: #2d6a9f; }"
                    )
                    self._metrics_form.addRow(f"  x^{power}:", clbl)
                    self._metric_labels[f"_coeff_{i}"] = clbl

        # Description
        self.description_label.setText(result.description)

    @staticmethod
    def _format_metric(value) -> str:
        """Format a metric value for display."""
        if isinstance(value, float):
            if abs(value) == 0:
                return "0"
            if abs(value) >= 1e6 or (abs(value) < 1e-3 and abs(value) > 0):
                return f"{value:.6e}"
            return f"{value:.6g}"
        if isinstance(value, (list, tuple)):
            if len(value) <= 6:
                return ", ".join(f"{v:.4g}" for v in value)
            return f"[{len(value)} coefficients]"
        return str(value)
