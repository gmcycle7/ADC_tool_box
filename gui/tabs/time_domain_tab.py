"""Time-domain analysis tab for the ADC/DAC Analysis Toolbox.

Displays waveform plots, amplitude histograms, and a comprehensive set
of time-domain metrics (statistics, crest factor, zero crossings, slew
rate, clipping detection).
"""

from __future__ import annotations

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
    QPushButton,
    QComboBox,
    QSpinBox,
    QCheckBox,
    QGroupBox,
    QSplitter,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
)

from core.config import COLORS, PLOT_STYLE
from gui.widgets import PlotWidget
from analysis.time_domain import analyze_time_domain
from utils.helpers import format_engineering


class TimeDomainTab(QWidget):
    """Time-domain waveform analysis tab.

    Parameters
    ----------
    parent : QWidget
        The main window (must expose ``datasets``, ``add_dataset``, ``log``).
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent
        self._last_result = None

        # ---- Top-level splitter: left | centre | right -----------------------
        splitter = QSplitter(Qt.Horizontal, self)
        splitter.setHandleWidth(4)

        # =====================================================================
        #  LEFT PANEL -- controls
        # =====================================================================
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setMinimumWidth(230)
        left_scroll.setMaximumWidth(310)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(10)
        left_layout.setContentsMargins(10, 10, 10, 10)

        # -- Dataset selector --------------------------------------------------
        ds_box = QGroupBox("Dataset")
        ds_box.setStyleSheet(self._group_style())
        ds_inner = QVBoxLayout(ds_box)
        ds_inner.setSpacing(6)

        self.dataset_combo = QComboBox()
        self.dataset_combo.setPlaceholderText("No datasets loaded")
        self.dataset_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        ds_inner.addWidget(self.dataset_combo)

        left_layout.addWidget(ds_box)

        # -- Analysis range ----------------------------------------------------
        range_box = QGroupBox("Analysis Range")
        range_box.setStyleSheet(self._group_style())
        range_form = QFormLayout(range_box)
        range_form.setSpacing(6)

        self._start_spin = QSpinBox()
        self._start_spin.setRange(0, 0)
        self._start_spin.setValue(0)
        range_form.addRow("Start sample:", self._start_spin)

        self._end_spin = QSpinBox()
        self._end_spin.setRange(0, 0)
        self._end_spin.setValue(0)
        self._end_spin.setSpecialValueText("End (all)")
        range_form.addRow("End sample:", self._end_spin)

        left_layout.addWidget(range_box)

        # -- Options -----------------------------------------------------------
        opts_box = QGroupBox("Options")
        opts_box.setStyleSheet(self._group_style())
        opts_layout = QVBoxLayout(opts_box)
        opts_layout.setSpacing(6)

        self._remove_dc_check = QCheckBox("Remove DC offset")
        opts_layout.addWidget(self._remove_dc_check)

        left_layout.addWidget(opts_box)

        # -- Analyse button ----------------------------------------------------
        self._analyze_btn = QPushButton("Analyse")
        self._analyze_btn.setMinimumHeight(36)
        self._analyze_btn.setStyleSheet(
            "QPushButton { background-color: #2980b9; color: white; "
            "font-weight: bold; font-size: 11pt; border: none; "
            "border-radius: 5px; padding: 6px 16px; }"
            "QPushButton:hover { background-color: #3498db; }"
            "QPushButton:pressed { background-color: #1f6fa5; }"
        )
        self._analyze_btn.clicked.connect(self._on_analyze)
        left_layout.addWidget(self._analyze_btn)

        left_layout.addStretch(1)

        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # =====================================================================
        #  CENTRE PANEL -- plots (waveform + histogram)
        # =====================================================================
        self._plot_widget = PlotWidget(tight_layout=True)
        self._plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        splitter.addWidget(self._plot_widget)

        # =====================================================================
        #  RIGHT PANEL -- results table
        # =====================================================================
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setMinimumWidth(240)
        right_scroll.setMaximumWidth(340)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(10, 10, 10, 10)

        results_label = QLabel("Analysis Results")
        results_label.setStyleSheet(
            "font-weight: bold; font-size: 12pt; color: #2c3e50;"
        )
        results_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(results_label)

        # -- Metrics grid ------------------------------------------------------
        metrics_box = QGroupBox("Waveform Metrics")
        metrics_box.setStyleSheet(self._group_style())
        metrics_grid = QGridLayout(metrics_box)
        metrics_grid.setSpacing(6)
        metrics_grid.setContentsMargins(10, 10, 10, 10)

        self._metric_labels: dict[str, QLabel] = {}

        metrics_defs = [
            ("max",                 "Max",                  ""),
            ("min",                 "Min",                  ""),
            ("mean",                "Mean",                 ""),
            ("rms",                 "RMS",                  ""),
            ("peak_to_peak",        "Peak-to-Peak",         ""),
            ("std",                 "Std Dev",              ""),
            ("crest_factor",        "Crest Factor",         ""),
            ("crest_factor_dB",     "Crest Factor",         "dB"),
            ("zero_crossing_count", "Zero Crossings",       ""),
            ("zero_crossing_rate",  "ZC Rate",              "Hz"),
            ("slew_rate_max",       "Max Slew Rate",        "V/s"),
            ("clipping_detected",   "Clipping",             ""),
        ]

        for row_idx, (key, name, unit) in enumerate(metrics_defs):
            name_label = QLabel(name)
            name_label.setStyleSheet("font-size: 10pt; color: #555;")
            metrics_grid.addWidget(name_label, row_idx, 0)

            val_label = QLabel("--")
            val_label.setStyleSheet("font-weight: bold; font-size: 10pt;")
            val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            metrics_grid.addWidget(val_label, row_idx, 1)
            self._metric_labels[key] = val_label

            unit_label = QLabel(unit)
            unit_label.setStyleSheet("font-size: 9pt; color: #888;")
            unit_label.setFixedWidth(40)
            metrics_grid.addWidget(unit_label, row_idx, 2)

        right_layout.addWidget(metrics_box)

        right_layout.addStretch(1)

        right_scroll.setWidget(right_widget)
        splitter.addWidget(right_scroll)

        # ---- Splitter proportions --------------------------------------------
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(splitter)
        self.setLayout(outer_layout)

        # Update range spinboxes when dataset changes
        self.dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Repopulate the dataset combo from ``parent.datasets``."""
        current = self.dataset_combo.currentText()
        self.dataset_combo.blockSignals(True)
        self.dataset_combo.clear()
        datasets = getattr(self._parent, "datasets", {})
        for name in datasets:
            self.dataset_combo.addItem(name)
        # Restore previous selection if still available
        idx = self.dataset_combo.findText(current)
        if idx >= 0:
            self.dataset_combo.setCurrentIndex(idx)
        self.dataset_combo.blockSignals(False)
        self._on_dataset_changed()

    # ------------------------------------------------------------------
    #  Slots
    # ------------------------------------------------------------------

    def _on_dataset_changed(self) -> None:
        """Update range spinboxes when the selected dataset changes."""
        ds = self._get_current_dataset()
        if ds is None:
            self._start_spin.setRange(0, 0)
            self._end_spin.setRange(0, 0)
            return
        n = ds.num_samples
        self._start_spin.setRange(0, max(0, n - 1))
        self._end_spin.setRange(0, n)
        self._end_spin.setValue(0)  # special value = "all"

    def _on_analyze(self) -> None:
        """Run time-domain analysis and update plots and metrics."""
        ds = self._get_current_dataset()
        if ds is None:
            self._log("No dataset selected.", "warning")
            return

        try:
            start = self._start_spin.value()
            end = self._end_spin.value() if self._end_spin.value() > 0 else None
            remove_dc = self._remove_dc_check.isChecked()

            result = analyze_time_domain(
                ds,
                start_idx=start if start > 0 else None,
                end_idx=end,
                remove_dc=remove_dc,
            )
            self._last_result = result

            self._plot_results(result, ds.name)
            self._update_metrics(result)

            self._log(result.description, "success")

        except Exception as exc:
            self._log(f"Analysis failed: {exc}", "error")
            QMessageBox.critical(self, "Analysis Error", str(exc))

    # ------------------------------------------------------------------
    #  Plotting
    # ------------------------------------------------------------------

    def _plot_results(self, result, dataset_name: str) -> None:
        """Draw waveform and histogram subplots."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        m = result.metrics
        pd = result.plots_data

        # ---- Waveform subplot ------------------------------------------------
        ax_wave = fig.add_subplot(2, 1, 1)
        time_arr, data_arr = pd["waveform"]

        ax_wave.plot(
            time_arr, data_arr,
            color=COLORS["signal"],
            linewidth=PLOT_STYLE.get("line_width", 1.2),
            label="Signal",
        )

        # Horizontal reference lines
        mean_val = m["mean"]
        max_val = m["max"]
        min_val = m["min"]

        ax_wave.axhline(
            mean_val, color=COLORS["annotation"], linestyle="--",
            linewidth=0.9, alpha=0.8, label=f"Mean = {mean_val:.4g}",
        )
        ax_wave.axhline(
            max_val, color=COLORS["harmonics"], linestyle=":",
            linewidth=0.8, alpha=0.7, label=f"Max = {max_val:.4g}",
        )
        ax_wave.axhline(
            min_val, color=COLORS["harmonics"], linestyle=":",
            linewidth=0.8, alpha=0.7, label=f"Min = {min_val:.4g}",
        )

        ax_wave.set_title(
            f"Waveform - {dataset_name}",
            fontsize=PLOT_STYLE.get("title_size", 13),
            fontweight="bold",
        )
        ax_wave.set_xlabel("Time (s)", fontsize=PLOT_STYLE.get("label_size", 11))
        ax_wave.set_ylabel("Amplitude", fontsize=PLOT_STYLE.get("label_size", 11))
        ax_wave.legend(
            fontsize=PLOT_STYLE.get("legend_size", 9),
            loc="upper right",
        )
        ax_wave.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )
        ax_wave.tick_params(labelsize=PLOT_STYLE.get("tick_size", 9))

        # ---- Histogram subplot -----------------------------------------------
        ax_hist = fig.add_subplot(2, 1, 2)
        bin_edges, counts = pd["histogram"]

        # Compute bin centres for a bar plot
        bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_width = bin_edges[1] - bin_edges[0]

        ax_hist.bar(
            bin_centres, counts,
            width=bin_width * 0.9,
            color=COLORS["fundamental"],
            alpha=0.75,
            edgecolor="none",
        )
        ax_hist.set_title(
            "Amplitude Histogram",
            fontsize=PLOT_STYLE.get("title_size", 13),
            fontweight="bold",
        )
        ax_hist.set_xlabel("Amplitude", fontsize=PLOT_STYLE.get("label_size", 11))
        ax_hist.set_ylabel("Count", fontsize=PLOT_STYLE.get("label_size", 11))
        ax_hist.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )
        ax_hist.tick_params(labelsize=PLOT_STYLE.get("tick_size", 9))

        self._plot_widget.refresh()

    # ------------------------------------------------------------------
    #  Metrics display
    # ------------------------------------------------------------------

    def _update_metrics(self, result) -> None:
        """Populate the right-panel metric labels from the analysis result."""
        m = result.metrics

        def fmt(val, decimals=4):
            if val is None:
                return "--"
            if isinstance(val, bool):
                return "Yes" if val else "No"
            if isinstance(val, int):
                return f"{val:,}"
            if isinstance(val, float):
                if abs(val) == float("inf") or val != val:
                    return "--"
                return f"{val:.{decimals}g}"
            return str(val)

        mapping = {
            "max":                  fmt(m.get("max")),
            "min":                  fmt(m.get("min")),
            "mean":                 fmt(m.get("mean")),
            "rms":                  fmt(m.get("rms")),
            "peak_to_peak":         fmt(m.get("peak_to_peak")),
            "std":                  fmt(m.get("std")),
            "crest_factor":         fmt(m.get("crest_factor"), 3),
            "crest_factor_dB":      fmt(m.get("crest_factor_dB"), 2),
            "zero_crossing_count":  fmt(m.get("zero_crossing_count")),
            "zero_crossing_rate":   fmt(m.get("zero_crossing_rate"), 2),
            "slew_rate_max":        format_engineering(m.get("slew_rate_max", 0), "V/s"),
            "clipping_detected":    fmt(m.get("clipping_detected")),
        }

        for key, text in mapping.items():
            if key in self._metric_labels:
                self._metric_labels[key].setText(text)

    # ------------------------------------------------------------------
    #  Helpers
    # ------------------------------------------------------------------

    def _get_current_dataset(self):
        """Return the currently selected DataSet, or None."""
        name = self.dataset_combo.currentText()
        if not name:
            return None
        datasets = getattr(self._parent, "datasets", {})
        return datasets.get(name)

    def _log(self, message: str, level: str = "info") -> None:
        if hasattr(self._parent, "log"):
            self._parent.log(message, level)

    @staticmethod
    def _group_style() -> str:
        return (
            "QGroupBox { font-weight: bold; font-size: 10pt; "
            "border: 1px solid #d5d8dc; border-radius: 5px; "
            "margin-top: 10px; padding-top: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 8px; }"
        )
