"""Noise Analysis tab for the ADC/DAC Analysis Toolbox.

Provides PSD-based noise characterisation including RMS noise, peak-to-peak
noise, integrated noise, white-noise floor estimation, and 1/f corner
frequency detection.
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


class NoiseTab(QWidget):
    """Noise analysis tab."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._parent = parent
        self._result: Optional[AnalysisResult] = None
        self._dataset_for_plot = None  # Keep reference for time-domain plot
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
        self._dataset_combo.setToolTip("Select a noise dataset for analysis")
        ds_layout.addWidget(self._dataset_combo)
        btn_refresh = QPushButton("Refresh List")
        btn_refresh.clicked.connect(self.refresh_datasets)
        ds_layout.addWidget(btn_refresh)
        layout.addWidget(ds_group)

        # Parameters
        param_group = QGroupBox("Bandwidth")
        param_form = QFormLayout(param_group)

        self._bw_low_spin = QDoubleSpinBox()
        self._bw_low_spin.setRange(0.0, 1e9)
        self._bw_low_spin.setValue(0.0)
        self._bw_low_spin.setDecimals(1)
        self._bw_low_spin.setSuffix(" Hz")
        self._bw_low_spin.setSpecialValueText("DC (auto)")
        self._bw_low_spin.setToolTip(
            "Lower bandwidth limit for integration (0 = use lowest PSD bin)"
        )
        param_form.addRow("BW Low:", self._bw_low_spin)

        self._bw_high_spin = QDoubleSpinBox()
        self._bw_high_spin.setRange(0.0, 1e9)
        self._bw_high_spin.setValue(0.0)
        self._bw_high_spin.setDecimals(1)
        self._bw_high_spin.setSuffix(" Hz")
        self._bw_high_spin.setSpecialValueText("Nyquist (auto)")
        self._bw_high_spin.setToolTip(
            "Upper bandwidth limit for integration (0 = Nyquist)"
        )
        param_form.addRow("BW High:", self._bw_high_spin)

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

        btn_demo = QPushButton("Generate Noise Demo")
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

        self._lbl_rms_noise = QLabel("--")
        self._lbl_pp_noise = QLabel("--")
        self._lbl_integrated = QLabel("--")
        self._lbl_white_floor = QLabel("--")
        self._lbl_corner_1f = QLabel("--")
        self._lbl_density = QLabel("--")

        results_form.addRow("RMS Noise (V):", self._lbl_rms_noise)
        results_form.addRow("P-P Noise (V):", self._lbl_pp_noise)
        results_form.addRow("Integrated Noise (V):", self._lbl_integrated)
        results_form.addRow("White Floor (V^2/Hz):", self._lbl_white_floor)
        results_form.addRow("1/f Corner (Hz):", self._lbl_corner_1f)
        results_form.addRow("Noise Density\n(V/sqrt(Hz)):", self._lbl_density)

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
        """Generate a noise demo dataset and add to parent datasets."""
        try:
            from demo.generators import generate_noise_signal

            dataset = generate_noise_signal(
                fs=1e6,
                duration=0.01,
                white_noise_rms=1e-3,
                flicker_corner=1e3,
                flicker_amplitude=1e-3,
            )
            if self._parent and hasattr(self._parent, "add_dataset"):
                self._parent.add_dataset(dataset)
            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(
                    f"Generated noise demo: {dataset.name}", "info"
                )
            self.refresh_datasets()
            idx = self._dataset_combo.findText(dataset.name)
            if idx >= 0:
                self._dataset_combo.setCurrentIndex(idx)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Demo Generation Error",
                f"Failed to generate noise demo:\n{exc}",
            )

    def _on_analyze(self) -> None:
        """Run noise analysis on the selected dataset."""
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
            from analysis.noise_analysis import analyze_noise

            bw_low = self._bw_low_spin.value()
            bw_high = self._bw_high_spin.value()

            result = analyze_noise(
                dataset=dataset,
                bandwidth_low=bw_low if bw_low > 0 else None,
                bandwidth_high=bw_high if bw_high > 0 else None,
            )
            self._result = result
            self._dataset_for_plot = dataset
            self._update_results(result)
            self._update_plots(result, dataset)

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(result.description, "info")

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Analysis Error",
                f"Noise analysis failed:\n{exc}\n\n"
                f"{traceback.format_exc()}",
            )

    # ------------------------------------------------------------------
    #  Result display
    # ------------------------------------------------------------------

    def _update_results(self, result: AnalysisResult) -> None:
        """Populate right-panel labels from analysis result."""
        m = result.metrics

        rms = m.get("rms_noise", 0)
        pp = m.get("pp_noise", 0)
        integ = m.get("integrated_noise", 0)
        floor = m.get("white_noise_floor", 0)
        corner = m.get("corner_freq_1f", float("nan"))
        density = m.get("noise_density", 0)

        self._lbl_rms_noise.setText(f"{rms:.6g}")
        self._lbl_pp_noise.setText(f"{pp:.6g}")
        self._lbl_integrated.setText(f"{integ:.6g}")
        self._lbl_white_floor.setText(f"{floor:.4g}")

        if np.isnan(corner):
            self._lbl_corner_1f.setText("Not detected")
        else:
            self._lbl_corner_1f.setText(f"{corner:.2f}")

        self._lbl_density.setText(f"{density:.6g}")

    def _update_plots(self, result: AnalysisResult, dataset) -> None:
        """Draw 2 subplots: PSD and time-domain noise waveform."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        pd = result.plots_data
        freq_psd = pd.get("freq_psd", np.array([]))
        psd_values = pd.get("psd_values", np.array([]))
        band_low = pd.get("integration_band_low", 0)
        band_high = pd.get("integration_band_high", 0)

        m = result.metrics
        white_floor = m.get("white_noise_floor", 0)
        corner_1f = m.get("corner_freq_1f", float("nan"))

        color_measured = COLORS.get("measured", "#1f77b4")
        color_annotation = COLORS.get("annotation", "#ff7f0e")
        color_ideal = COLORS.get("ideal", "#9467bd")
        color_signal = COLORS.get("signal", "#2ca02c")

        # -- Subplot 1: PSD (log-log) --------------------------------------
        ax1 = fig.add_subplot(2, 1, 1)

        if freq_psd.size > 0 and psd_values.size > 0:
            # Filter out DC bin (freq=0) for log scale
            valid = freq_psd > 0
            f_plot = freq_psd[valid]
            p_plot = psd_values[valid]

            ax1.loglog(
                f_plot, p_plot, color=color_measured, linewidth=0.7,
                label="PSD",
            )

            # Integration band as shaded region
            band_mask = (f_plot >= band_low) & (f_plot <= band_high)
            if np.any(band_mask):
                ax1.fill_between(
                    f_plot[band_mask], p_plot[band_mask],
                    alpha=0.2, color=color_signal,
                    label=f"Integration band [{band_low:.0f} - {band_high:.0f}] Hz",
                )

            # White noise floor horizontal line
            if white_floor > 0:
                ax1.axhline(
                    white_floor, color=color_ideal, linestyle="--",
                    linewidth=1.0, alpha=0.8,
                    label=f"White floor: {white_floor:.2e} V^2/Hz",
                )

            # 1/f line if corner frequency detected
            if not np.isnan(corner_1f) and corner_1f > 0 and white_floor > 0:
                # Draw 1/f reference line: PSD = white_floor * (corner / f)
                f_1f = f_plot[f_plot <= corner_1f * 3]
                if f_1f.size > 1:
                    psd_1f = white_floor * (corner_1f / f_1f)
                    ax1.loglog(
                        f_1f, psd_1f, color=color_annotation,
                        linestyle=":", linewidth=1.2, alpha=0.8,
                        label=f"1/f line (corner: {corner_1f:.0f} Hz)",
                    )
                # Mark corner frequency
                ax1.axvline(
                    corner_1f, color=color_annotation, linestyle="-.",
                    linewidth=0.8, alpha=0.5,
                )

            ax1.legend(fontsize=7, loc="upper right")
        else:
            ax1.text(
                0.5, 0.5, "No PSD data available",
                ha="center", va="center", fontsize=12, transform=ax1.transAxes,
            )

        ax1.set_title("Power Spectral Density", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel("PSD (V^2/Hz)")
        ax1.grid(True, which="both", linestyle="--", alpha=0.25)

        # -- Subplot 2: Time-domain noise waveform --------------------------
        ax2 = fig.add_subplot(2, 1, 2)

        if dataset is not None and hasattr(dataset, "data"):
            data = np.asarray(dataset.data, dtype=np.float64)
            data_ac = data - np.mean(data)
            t = dataset.time_axis

            # Show up to 5000 samples for readability
            n_show = min(5000, len(data_ac))
            ax2.plot(
                t[:n_show] * 1e3, data_ac[:n_show] * 1e3,
                color=color_signal, linewidth=0.4,
            )
            ax2.set_xlabel("Time (ms)")
            ax2.set_ylabel("Amplitude (mV)")
        else:
            ax2.text(
                0.5, 0.5, "No time-domain data",
                ha="center", va="center", fontsize=12, transform=ax2.transAxes,
            )

        ax2.set_title(
            "Time-Domain Noise Waveform (AC coupled)",
            fontsize=11, fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.35)

        self._plot_widget.refresh()
