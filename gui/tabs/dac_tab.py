"""DAC Analysis tab for the ADC/DAC Analysis Toolbox.

Provides static transfer-curve analysis (DNL, INL, gain/offset error,
monotonicity) and dynamic waveform analysis (SFDR, SNR, THD) for DACs.
"""

from __future__ import annotations

import os
import traceback
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core.config import COLORS
from core.data_model import AnalysisResult, DataSet
from gui.widgets.plot_widget import PlotWidget


class DACTab(QWidget):
    """DAC static and dynamic analysis tab."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._parent = parent
        self._result: Optional[AnalysisResult] = None
        # Static transfer data loaded from CSV
        self._static_codes: Optional[np.ndarray] = None
        self._static_voltages: Optional[np.ndarray] = None
        self._last_mode: str = ""  # "static" or "dynamic"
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

        # Dataset selector (for dynamic analysis)
        ds_group = QGroupBox("Dataset (Dynamic)")
        ds_layout = QVBoxLayout(ds_group)
        self._dataset_combo = QComboBox()
        self._dataset_combo.setToolTip(
            "Select a dataset for dynamic DAC analysis"
        )
        ds_layout.addWidget(self._dataset_combo)
        btn_refresh = QPushButton("Refresh List")
        btn_refresh.clicked.connect(self.refresh_datasets)
        ds_layout.addWidget(btn_refresh)
        layout.addWidget(ds_group)

        # Import static data
        import_group = QGroupBox("Static Transfer Data")
        import_layout = QVBoxLayout(import_group)
        btn_import = QPushButton("Import DAC Transfer Data")
        btn_import.setToolTip("Load CSV with code,voltage columns")
        btn_import.clicked.connect(self._on_import_transfer)
        import_layout.addWidget(btn_import)
        self._lbl_import_status = QLabel("No data loaded")
        self._lbl_import_status.setWordWrap(True)
        self._lbl_import_status.setStyleSheet("color: gray; font-size: 10px;")
        import_layout.addWidget(self._lbl_import_status)
        layout.addWidget(import_group)

        # Parameters
        param_group = QGroupBox("Parameters")
        param_form = QFormLayout(param_group)

        self._nbits_spin = QSpinBox()
        self._nbits_spin.setRange(1, 24)
        self._nbits_spin.setValue(10)
        self._nbits_spin.setToolTip("DAC resolution in bits")
        param_form.addRow("DAC Bits:", self._nbits_spin)

        self._full_scale_spin = QDoubleSpinBox()
        self._full_scale_spin.setRange(0.001, 100.0)
        self._full_scale_spin.setValue(2.0)
        self._full_scale_spin.setDecimals(3)
        self._full_scale_spin.setSuffix(" V")
        self._full_scale_spin.setToolTip("DAC full-scale output range")
        param_form.addRow("Full Scale:", self._full_scale_spin)

        layout.addWidget(param_group)

        # Action buttons
        btn_group = QGroupBox("Actions")
        btn_layout = QVBoxLayout(btn_group)

        btn_static = QPushButton("Analyze Static")
        btn_static.setStyleSheet(
            "QPushButton { font-weight: bold; padding: 6px; }"
        )
        btn_static.clicked.connect(self._on_analyze_static)
        btn_layout.addWidget(btn_static)

        btn_dynamic = QPushButton("Analyze Dynamic")
        btn_dynamic.setStyleSheet(
            "QPushButton { font-weight: bold; padding: 6px; }"
        )
        btn_dynamic.clicked.connect(self._on_analyze_dynamic)
        btn_layout.addWidget(btn_dynamic)

        btn_demo = QPushButton("Generate DAC Demo")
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

        # Static metrics
        self._lbl_static_header = QLabel("Static Metrics")
        self._lbl_static_header.setStyleSheet(
            "font-weight: bold; font-size: 11px; color: #333;"
        )
        results_form.addRow(self._lbl_static_header)

        self._lbl_max_dnl = QLabel("--")
        self._lbl_min_dnl = QLabel("--")
        self._lbl_max_inl = QLabel("--")
        self._lbl_min_inl = QLabel("--")
        self._lbl_gain_error = QLabel("--")
        self._lbl_offset_error = QLabel("--")
        self._lbl_monotonic = QLabel("--")
        self._lbl_non_mono_codes = QLabel("--")

        results_form.addRow("Max DNL (LSB):", self._lbl_max_dnl)
        results_form.addRow("Min DNL (LSB):", self._lbl_min_dnl)
        results_form.addRow("Max INL (LSB):", self._lbl_max_inl)
        results_form.addRow("Min INL (LSB):", self._lbl_min_inl)
        results_form.addRow("Gain Error:", self._lbl_gain_error)
        results_form.addRow("Offset Error (V):", self._lbl_offset_error)
        results_form.addRow("Monotonic:", self._lbl_monotonic)
        results_form.addRow("Non-Mono Codes:", self._lbl_non_mono_codes)

        # Dynamic metrics
        self._lbl_dynamic_header = QLabel("Dynamic Metrics")
        self._lbl_dynamic_header.setStyleSheet(
            "font-weight: bold; font-size: 11px; color: #333;"
        )
        results_form.addRow(self._lbl_dynamic_header)

        self._lbl_sfdr = QLabel("--")
        self._lbl_snr = QLabel("--")
        self._lbl_thd = QLabel("--")
        self._lbl_sinad = QLabel("--")

        results_form.addRow("SFDR (dB):", self._lbl_sfdr)
        results_form.addRow("SNR (dB):", self._lbl_snr)
        results_form.addRow("THD (dB):", self._lbl_thd)
        results_form.addRow("SINAD (dB):", self._lbl_sinad)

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

    def _on_import_transfer(self) -> None:
        """Import a CSV file with (code, voltage) columns."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import DAC Transfer Data",
            "",
            "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)",
        )
        if not file_path:
            return

        try:
            data = np.loadtxt(file_path, delimiter=",", skiprows=0)
            # Try to detect if first row is a header
            try:
                float(open(file_path, "r").readline().split(",")[0])
            except ValueError:
                data = np.loadtxt(file_path, delimiter=",", skiprows=1)

            if data.ndim != 2 or data.shape[1] < 2:
                QMessageBox.warning(
                    self,
                    "Import Error",
                    "File must have at least 2 columns (code, voltage).",
                )
                return

            self._static_codes = data[:, 0].astype(np.int64)
            self._static_voltages = data[:, 1].astype(np.float64)

            basename = os.path.basename(file_path)
            n_pts = len(self._static_codes)
            self._lbl_import_status.setText(
                f"Loaded: {basename}\n{n_pts} points"
            )
            self._lbl_import_status.setStyleSheet(
                "color: green; font-size: 10px;"
            )

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(
                    f"Imported DAC transfer data: {n_pts} points from {basename}",
                    "info",
                )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Import Error",
                f"Failed to import file:\n{exc}",
            )

    def _on_generate_demo(self) -> None:
        """Generate DAC demo data (both static transfer and a waveform dataset)."""
        try:
            from demo.generators import generate_dac_transfer, generate_sine_wave

            nbits = self._nbits_spin.value()
            full_scale = self._full_scale_spin.value()

            # Generate static transfer data
            codes, voltages = generate_dac_transfer(
                nbits=nbits, full_scale=full_scale,
            )
            self._static_codes = codes
            self._static_voltages = voltages
            self._lbl_import_status.setText(
                f"Demo: {len(codes)} codes ({nbits}-bit)"
            )
            self._lbl_import_status.setStyleSheet(
                "color: green; font-size: 10px;"
            )

            # Also generate a dynamic waveform dataset for dynamic analysis
            dac_waveform_ds = generate_sine_wave(
                fs=1e6,
                freq=10e3,
                amplitude=0.9,
                num_samples=8192,
                noise_rms=0.001,
                num_harmonics=3,
                nbits=nbits,
                full_scale=full_scale,
            )
            dac_waveform_ds.name = f"DAC Waveform {nbits}-bit Demo"
            if self._parent and hasattr(self._parent, "add_dataset"):
                self._parent.add_dataset(dac_waveform_ds)

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(
                    f"Generated DAC demo: static ({len(codes)} codes) "
                    f"+ dynamic waveform ({dac_waveform_ds.name})",
                    "info",
                )

            self.refresh_datasets()
            idx = self._dataset_combo.findText(dac_waveform_ds.name)
            if idx >= 0:
                self._dataset_combo.setCurrentIndex(idx)

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Demo Generation Error",
                f"Failed to generate demo:\n{exc}",
            )

    def _on_analyze_static(self) -> None:
        """Run DAC static analysis on imported transfer data."""
        if self._static_codes is None or self._static_voltages is None:
            QMessageBox.warning(
                self,
                "No Static Data",
                "Please import DAC transfer data or generate a demo first.",
            )
            return

        try:
            from analysis.dac_analysis import analyze_dac_static

            nbits = self._nbits_spin.value()
            full_scale = self._full_scale_spin.value()

            result = analyze_dac_static(
                codes=self._static_codes,
                voltages=self._static_voltages,
                nbits=nbits,
                full_scale=full_scale,
            )
            self._result = result
            self._last_mode = "static"
            self._update_static_results(result)
            self._update_static_plots(result)

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(result.description, "info")

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Analysis Error",
                f"DAC static analysis failed:\n{exc}\n\n"
                f"{traceback.format_exc()}",
            )

    def _on_analyze_dynamic(self) -> None:
        """Run DAC dynamic analysis on the selected dataset."""
        ds_name = self._dataset_combo.currentText()
        if not ds_name:
            QMessageBox.warning(
                self, "No Dataset", "Please select a dataset for dynamic analysis."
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
            from analysis.dac_analysis import analyze_dac_dynamic

            result = analyze_dac_dynamic(dataset)
            self._result = result
            self._last_mode = "dynamic"
            self._update_dynamic_results(result)
            self._update_dynamic_plots(result)

            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(result.description, "info")

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Analysis Error",
                f"DAC dynamic analysis failed:\n{exc}\n\n"
                f"{traceback.format_exc()}",
            )

    # ------------------------------------------------------------------
    #  Result display -- Static
    # ------------------------------------------------------------------

    def _update_static_results(self, result: AnalysisResult) -> None:
        """Populate right-panel labels with static analysis results."""
        m = result.metrics

        self._lbl_max_dnl.setText(f"{m.get('max_dnl', 0):.4f}")
        self._lbl_min_dnl.setText(f"{m.get('min_dnl', 0):.4f}")
        self._lbl_max_inl.setText(f"{m.get('max_inl', 0):.4f}")
        self._lbl_min_inl.setText(f"{m.get('min_inl', 0):.4f}")
        self._lbl_gain_error.setText(f"{m.get('gain_error', 0):.6f}")
        self._lbl_offset_error.setText(f"{m.get('offset_error', 0):.6f}")

        is_mono = m.get("is_monotonic", True)
        self._lbl_monotonic.setText("Yes" if is_mono else "NO")
        if not is_mono:
            self._lbl_monotonic.setStyleSheet("color: red; font-weight: bold;")
        else:
            self._lbl_monotonic.setStyleSheet("color: green; font-weight: bold;")

        non_mono = m.get("non_monotonic_codes", [])
        if non_mono:
            display = ", ".join(str(c) for c in non_mono[:20])
            if len(non_mono) > 20:
                display += f" ... ({len(non_mono)} total)"
            self._lbl_non_mono_codes.setText(display)
        else:
            self._lbl_non_mono_codes.setText("None")

        # Clear dynamic fields
        self._lbl_sfdr.setText("--")
        self._lbl_snr.setText("--")
        self._lbl_thd.setText("--")
        self._lbl_sinad.setText("--")

    def _update_static_plots(self, result: AnalysisResult) -> None:
        """Draw 3 subplots: transfer curve, DNL, INL."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        pd = result.plots_data
        codes = pd.get("codes", np.array([]))
        voltages = pd.get("voltages", np.array([]))
        ideal_curve = pd.get("ideal_curve", np.array([]))
        dnl = pd.get("dnl", np.array([]))
        inl = pd.get("inl", np.array([]))
        nm_codes = pd.get("non_monotonic_points_codes", np.array([]))
        nm_volts = pd.get("non_monotonic_points_voltages", np.array([]))

        if codes.size == 0:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(
                0.5, 0.5, "No data to plot",
                ha="center", va="center", fontsize=14, transform=ax.transAxes,
            )
            self._plot_widget.refresh()
            return

        color_measured = COLORS.get("measured", "#1f77b4")
        color_ideal = COLORS.get("ideal", "#9467bd")
        color_annotation = COLORS.get("annotation", "#ff7f0e")
        color_highlight = COLORS.get("highlight", "#e377c2")

        # DNL code axis is one element shorter than codes
        dnl_codes = codes[:-1] if dnl.size == codes.size - 1 else codes

        # -- Subplot 1: Transfer Curve ------------------------------------
        ax1 = fig.add_subplot(3, 1, 1)
        ax1.plot(
            codes, voltages, color=color_measured, linewidth=0.8,
            label="Measured",
        )
        ax1.plot(
            codes, ideal_curve, color=color_ideal, linewidth=0.8,
            linestyle="--", label="Ideal (Endpoint)",
        )
        if nm_codes.size > 0:
            ax1.scatter(
                nm_codes, nm_volts, color=color_highlight, s=12,
                zorder=5, label="Non-Monotonic",
            )
        ax1.set_title("DAC Transfer Curve", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Code")
        ax1.set_ylabel("Voltage (V)")
        ax1.legend(fontsize=7, loc="upper left")
        ax1.grid(True, linestyle="--", alpha=0.35)

        # -- Subplot 2: DNL -----------------------------------------------
        ax2 = fig.add_subplot(3, 1, 2)
        ax2.plot(
            dnl_codes, dnl, color=color_measured, linewidth=0.6,
            label="DNL",
        )
        for level, style, lbl in [
            (0.5, "--", "+0.5 LSB"),
            (-0.5, "--", "-0.5 LSB"),
            (1.0, ":", "+1.0 LSB"),
            (-1.0, ":", "-1.0 LSB"),
        ]:
            ax2.axhline(
                level, color=color_annotation, linestyle=style,
                linewidth=0.8, alpha=0.6, label=lbl,
            )
        ax2.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax2.set_title("DNL vs Code", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Code")
        ax2.set_ylabel("DNL (LSB)")
        ax2.legend(fontsize=7, loc="upper right", ncol=3)
        ax2.grid(True, linestyle="--", alpha=0.35)

        # -- Subplot 3: INL -----------------------------------------------
        ax3 = fig.add_subplot(3, 1, 3)
        ax3.plot(
            codes, inl, color=color_measured, linewidth=0.8,
            label="INL (Endpoint)",
        )
        for level, style, lbl in [
            (0.5, "--", "+0.5 LSB"),
            (-0.5, "--", "-0.5 LSB"),
            (1.0, ":", "+1.0 LSB"),
            (-1.0, ":", "-1.0 LSB"),
        ]:
            ax3.axhline(
                level, color=color_annotation, linestyle=style,
                linewidth=0.8, alpha=0.6, label=lbl,
            )
        ax3.axhline(0, color="black", linewidth=0.5, alpha=0.4)
        ax3.set_title("INL vs Code", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Code")
        ax3.set_ylabel("INL (LSB)")
        ax3.legend(fontsize=7, loc="upper right", ncol=3)
        ax3.grid(True, linestyle="--", alpha=0.35)

        self._plot_widget.refresh()

    # ------------------------------------------------------------------
    #  Result display -- Dynamic
    # ------------------------------------------------------------------

    def _update_dynamic_results(self, result: AnalysisResult) -> None:
        """Populate right-panel labels with dynamic analysis results."""
        m = result.metrics

        self._lbl_sfdr.setText(f"{m.get('sfdr_db', 0):.2f}")
        self._lbl_snr.setText(f"{m.get('snr_db', 0):.2f}")
        self._lbl_thd.setText(f"{m.get('thd_db', 0):.2f}")
        self._lbl_sinad.setText(f"{m.get('sinad_db', 0):.2f}")

        # Clear static fields
        self._lbl_max_dnl.setText("--")
        self._lbl_min_dnl.setText("--")
        self._lbl_max_inl.setText("--")
        self._lbl_min_inl.setText("--")
        self._lbl_gain_error.setText("--")
        self._lbl_offset_error.setText("--")
        self._lbl_monotonic.setText("--")
        self._lbl_monotonic.setStyleSheet("")
        self._lbl_non_mono_codes.setText("--")

    def _update_dynamic_plots(self, result: AnalysisResult) -> None:
        """Draw 2 subplots: waveform and spectrum."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        pd = result.plots_data
        time_arr = pd.get("time", np.array([]))
        waveform = pd.get("waveform", np.array([]))
        freq_axis = pd.get("freq_axis", np.array([]))
        mag_db = pd.get("magnitude_db", np.array([]))

        if time_arr.size == 0:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(
                0.5, 0.5, "No data to plot",
                ha="center", va="center", fontsize=14, transform=ax.transAxes,
            )
            self._plot_widget.refresh()
            return

        color_signal = COLORS.get("signal", "#2ca02c")
        color_measured = COLORS.get("measured", "#1f77b4")

        # -- Subplot 1: Time-domain waveform ------------------------------
        ax1 = fig.add_subplot(2, 1, 1)
        # Show first 2000 samples or all if less
        n_show = min(2000, len(time_arr))
        ax1.plot(
            time_arr[:n_show] * 1e6, waveform[:n_show],
            color=color_signal, linewidth=0.6,
        )
        ax1.set_title("DAC Output Waveform", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Time (us)")
        ax1.set_ylabel("Voltage (V)")
        ax1.grid(True, linestyle="--", alpha=0.35)

        # -- Subplot 2: Frequency spectrum --------------------------------
        ax2 = fig.add_subplot(2, 1, 2)
        ax2.plot(
            freq_axis / 1e3, mag_db, color=color_measured, linewidth=0.6,
        )
        ax2.set_title("Output Spectrum", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Frequency (kHz)")
        ax2.set_ylabel("Magnitude (dB)")
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.set_ylim(bottom=max(-150, np.min(mag_db[mag_db > -300]) - 10) if np.any(mag_db > -300) else -150)

        self._plot_widget.refresh()
