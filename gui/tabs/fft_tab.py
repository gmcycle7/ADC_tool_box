"""FFT spectral-analysis tab for the ADC/DAC Analysis Toolbox.

This is the primary dynamic-performance characterisation tab.  It
computes and displays the FFT spectrum of a sampled waveform together
with the key ADC/DAC metrics: **SNR**, **THD**, **SINAD**, **SFDR**,
**ENOB**, and noise floor.  Harmonic markers, a noise-floor line, and
expandable formula references are provided.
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
    QDoubleSpinBox,
    QGroupBox,
    QSplitter,
    QFrame,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
)

from core.config import COLORS, PLOT_STYLE, WINDOW_TYPES
from gui.widgets import PlotWidget
from analysis.fft_analysis import analyze_fft
from utils.helpers import format_engineering


# ======================================================================
#  Styling constants
# ======================================================================

_KEY_METRIC_STYLE = (
    "QLabel { font-size: 16pt; font-weight: bold; color: #1a5276; }"
)
_KEY_METRIC_NAME_STYLE = (
    "QLabel { font-size: 10pt; color: #555; }"
)
_KEY_METRIC_UNIT_STYLE = (
    "QLabel { font-size: 9pt; color: #888; }"
)
_METRIC_CARD_STYLE = (
    "QFrame { background-color: %s; border: 1px solid #d5d8dc; "
    "border-radius: 6px; padding: 8px; }"
)


def _metric_card(name: str, unit: str, bg_color: str = "#f0f4f8"):
    """Create a framed metric card and return (frame, value_label)."""
    frame = QFrame()
    frame.setStyleSheet(_METRIC_CARD_STYLE % bg_color)
    layout = QVBoxLayout(frame)
    layout.setSpacing(2)
    layout.setContentsMargins(10, 6, 10, 6)

    name_label = QLabel(name)
    name_label.setStyleSheet(_KEY_METRIC_NAME_STYLE)
    name_label.setAlignment(Qt.AlignCenter)
    layout.addWidget(name_label)

    val_label = QLabel("--")
    val_label.setStyleSheet(_KEY_METRIC_STYLE)
    val_label.setAlignment(Qt.AlignCenter)
    layout.addWidget(val_label)

    unit_label = QLabel(unit)
    unit_label.setStyleSheet(_KEY_METRIC_UNIT_STYLE)
    unit_label.setAlignment(Qt.AlignCenter)
    layout.addWidget(unit_label)

    return frame, val_label


# ======================================================================
#  FFTTab
# ======================================================================

class FFTTab(QWidget):
    """FFT spectral-analysis tab.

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
        left_scroll.setMinimumWidth(240)
        left_scroll.setMaximumWidth(330)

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

        # -- FFT parameters ----------------------------------------------------
        params_box = QGroupBox("FFT Parameters")
        params_box.setStyleSheet(self._group_style())
        params_form = QFormLayout(params_box)
        params_form.setSpacing(6)

        self._window_combo = QComboBox()
        self._window_combo.addItems(WINDOW_TYPES)
        self._window_combo.setCurrentText("hann")
        params_form.addRow("Window:", self._window_combo)

        self._num_harmonics_spin = QSpinBox()
        self._num_harmonics_spin.setRange(1, 20)
        self._num_harmonics_spin.setValue(7)
        params_form.addRow("Harmonics:", self._num_harmonics_spin)

        self._exclude_dc_spin = QSpinBox()
        self._exclude_dc_spin.setRange(1, 50)
        self._exclude_dc_spin.setValue(5)
        params_form.addRow("Exclude DC bins:", self._exclude_dc_spin)

        self._tone_freq_spin = QDoubleSpinBox()
        self._tone_freq_spin.setRange(0.0, 50e9)
        self._tone_freq_spin.setDecimals(1)
        self._tone_freq_spin.setValue(0.0)
        self._tone_freq_spin.setSuffix(" Hz")
        self._tone_freq_spin.setSpecialValueText("0 (auto-detect)")
        self._tone_freq_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        params_form.addRow("Tone freq hint:", self._tone_freq_spin)

        self._search_low_spin = QDoubleSpinBox()
        self._search_low_spin.setRange(0.0, 50e9)
        self._search_low_spin.setDecimals(1)
        self._search_low_spin.setValue(0.0)
        self._search_low_spin.setSuffix(" Hz")
        self._search_low_spin.setSpecialValueText("0 (full range)")
        self._search_low_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        params_form.addRow("Search range low:", self._search_low_spin)

        self._search_high_spin = QDoubleSpinBox()
        self._search_high_spin.setRange(0.0, 50e9)
        self._search_high_spin.setDecimals(1)
        self._search_high_spin.setValue(0.0)
        self._search_high_spin.setSuffix(" Hz")
        self._search_high_spin.setSpecialValueText("0 (full range)")
        self._search_high_spin.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        params_form.addRow("Search range high:", self._search_high_spin)

        left_layout.addWidget(params_box)

        # -- Display options ---------------------------------------------------
        disp_box = QGroupBox("Display")
        disp_box.setStyleSheet(self._group_style())
        disp_form = QFormLayout(disp_box)
        disp_form.setSpacing(6)

        self._scale_combo = QComboBox()
        self._scale_combo.addItems(["dBFS", "dBc", "Linear"])
        self._scale_combo.setCurrentText("dBFS")
        self._scale_combo.currentTextChanged.connect(self._on_scale_changed)
        disp_form.addRow("Y-axis scale:", self._scale_combo)

        left_layout.addWidget(disp_box)

        # -- Analyse button ----------------------------------------------------
        self._analyze_btn = QPushButton("Analyse")
        self._analyze_btn.setMinimumHeight(40)
        self._analyze_btn.setStyleSheet(
            "QPushButton { background-color: #2980b9; color: white; "
            "font-weight: bold; font-size: 12pt; border: none; "
            "border-radius: 5px; padding: 8px 16px; }"
            "QPushButton:hover { background-color: #3498db; }"
            "QPushButton:pressed { background-color: #1f6fa5; }"
        )
        self._analyze_btn.clicked.connect(self._on_analyze)
        left_layout.addWidget(self._analyze_btn)

        left_layout.addStretch(1)

        left_scroll.setWidget(left_widget)
        splitter.addWidget(left_scroll)

        # =====================================================================
        #  CENTRE PANEL -- FFT spectrum plot
        # =====================================================================
        self._plot_widget = PlotWidget(tight_layout=True)
        self._plot_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        splitter.addWidget(self._plot_widget)

        # =====================================================================
        #  RIGHT PANEL -- key metrics + formulas
        # =====================================================================
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setMinimumWidth(280)
        right_scroll.setMaximumWidth(400)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setSpacing(8)
        right_layout.setContentsMargins(10, 10, 10, 10)

        results_title = QLabel("Key Metrics")
        results_title.setStyleSheet(
            "font-weight: bold; font-size: 13pt; color: #1a5276;"
        )
        results_title.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(results_title)

        # -- Key metric cards (2-column grid) ----------------------------------
        cards_grid = QGridLayout()
        cards_grid.setSpacing(6)

        self._key_labels: dict[str, QLabel] = {}

        card_defs = [
            ("SNR",              "dB",    "#eaf2f8", 0, 0),
            ("THD",              "dB",    "#fdf2e9", 0, 1),
            ("SINAD",            "dB",    "#eafaf1", 1, 0),
            ("SFDR",             "dBc",   "#f9ebea", 1, 1),
            ("ENOB",             "bits",  "#f4ecf7", 2, 0),
            ("Noise Floor",      "dBFS",  "#f2f3f4", 2, 1),
        ]

        for name, unit, bg, row, col in card_defs:
            frame, val_label = _metric_card(name, unit, bg)
            cards_grid.addWidget(frame, row, col)
            self._key_labels[name] = val_label

        right_layout.addLayout(cards_grid)

        # -- Secondary metrics -------------------------------------------------
        sec_box = QGroupBox("Signal Details")
        sec_box.setStyleSheet(self._group_style())
        sec_form = QFormLayout(sec_box)
        sec_form.setSpacing(6)
        sec_form.setContentsMargins(10, 10, 10, 10)

        self._sec_labels: dict[str, QLabel] = {}
        sec_fields = [
            ("fund_freq",  "Fundamental Freq:"),
            ("fund_amp",   "Fund. Amplitude:"),
            ("fund_dBFS",  "Fund. Amplitude:"),
            ("spur_freq",  "Largest Spur Freq:"),
            ("spur_amp",   "Largest Spur Amp:"),
            ("num_samples", "FFT Length:"),
        ]
        for key, label_text in sec_fields:
            val = QLabel("--")
            val.setStyleSheet("font-weight: bold; font-size: 10pt;")
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self._sec_labels[key] = val
            row_lbl = QLabel(label_text)
            row_lbl.setStyleSheet("font-size: 10pt; color: #555;")
            sec_form.addRow(row_lbl, val)

        right_layout.addWidget(sec_box)

        # -- Harmonics table ---------------------------------------------------
        self._harmonics_box = QGroupBox("Harmonics")
        self._harmonics_box.setStyleSheet(self._group_style())
        self._harmonics_layout = QGridLayout(self._harmonics_box)
        self._harmonics_layout.setSpacing(4)
        self._harmonics_layout.setContentsMargins(8, 8, 8, 8)

        # Header row
        for col_idx, header in enumerate(["#", "Freq (Hz)", "Amp (dB)"]):
            lbl = QLabel(header)
            lbl.setStyleSheet(
                "font-weight: bold; font-size: 9pt; color: #2c3e50;"
            )
            lbl.setAlignment(Qt.AlignCenter)
            self._harmonics_layout.addWidget(lbl, 0, col_idx)

        self._harmonic_value_labels: list[tuple[QLabel, QLabel, QLabel]] = []

        right_layout.addWidget(self._harmonics_box)

        # -- Formulas section (collapsible) ------------------------------------
        self._formulas_box = QGroupBox("Formulas (click to expand)")
        self._formulas_box.setCheckable(True)
        self._formulas_box.setChecked(False)
        self._formulas_box.setStyleSheet(
            "QGroupBox { font-weight: bold; font-size: 10pt; "
            "border: 1px solid #d5d8dc; border-radius: 5px; "
            "margin-top: 10px; padding-top: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 8px; }"
            "QGroupBox::indicator { width: 13px; height: 13px; }"
        )
        formulas_inner = QVBoxLayout(self._formulas_box)
        formulas_inner.setSpacing(10)
        formulas_inner.setContentsMargins(10, 6, 10, 10)

        formula_defs = [
            ("SNR (Signal-to-Noise Ratio)",
             "SNR = 10 * log10( P_signal / P_noise )  [dB]\n"
             "P_signal = power in bins around the fundamental\n"
             "P_noise  = P_total - P_signal - P_harmonic"),
            ("THD (Total Harmonic Distortion)",
             "THD = 10 * log10( P_harmonic / P_signal )  [dB]\n"
             "P_harmonic = sum of power in harmonic bins H2..HK"),
            ("SINAD (Signal-to-Noise-and-Distortion)",
             "SINAD = 10 * log10( P_signal / (P_noise + P_harmonic) )  [dB]\n"
             "Also known as SNDR."),
            ("SFDR (Spurious-Free Dynamic Range)",
             "SFDR = 20 * log10( V_fund / V_spur )  [dBc]\n"
             "V_spur = amplitude of the largest non-fundamental component"),
            ("ENOB (Effective Number of Bits)",
             "ENOB = (SINAD - 1.76) / 6.02  [bits]\n"
             "From ideal: SINAD_ideal = 6.02*N + 1.76 dB"),
        ]

        self._formula_labels: list[QLabel] = []
        for title, text in formula_defs:
            title_lbl = QLabel(title)
            title_lbl.setStyleSheet(
                "font-weight: bold; font-size: 9pt; color: #2c3e50;"
            )
            formulas_inner.addWidget(title_lbl)

            text_lbl = QLabel(text)
            text_lbl.setWordWrap(True)
            text_lbl.setStyleSheet(
                "font-family: 'Consolas', 'Courier New', monospace; "
                "font-size: 9pt; color: #444; background-color: #f9f9f9; "
                "border: 1px solid #eee; border-radius: 3px; padding: 4px;"
            )
            formulas_inner.addWidget(text_lbl)
            self._formula_labels.append(text_lbl)

        # Connect toggle to show/hide formula content
        self._formulas_box.toggled.connect(self._on_formulas_toggled)
        # Initially hide formula content
        for lbl in self._formula_labels:
            lbl.setVisible(False)
        for child in self._formulas_box.findChildren(QLabel):
            if child not in self._formula_labels:
                # title labels
                if child.styleSheet() and "font-weight: bold" in child.styleSheet():
                    child.setVisible(False)

        right_layout.addWidget(self._formulas_box)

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

        # Connect dataset combo changes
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
        idx = self.dataset_combo.findText(current)
        if idx >= 0:
            self.dataset_combo.setCurrentIndex(idx)
        self.dataset_combo.blockSignals(False)

    # ------------------------------------------------------------------
    #  Slots
    # ------------------------------------------------------------------

    def _on_dataset_changed(self) -> None:
        """Update tone-freq hint when dataset changes."""
        ds = self._get_current_dataset()
        if ds is None:
            return
        if ds.tone_freq > 0:
            self._tone_freq_spin.setValue(ds.tone_freq)
        # Update window to dataset default
        idx = self._window_combo.findText(ds.window_type)
        if idx >= 0:
            self._window_combo.setCurrentIndex(idx)

    def _on_analyze(self) -> None:
        """Run FFT analysis and update the plot and metrics."""
        ds = self._get_current_dataset()
        if ds is None:
            self._log("No dataset selected.", "warning")
            return

        try:
            window_type = self._window_combo.currentText()
            num_harmonics = self._num_harmonics_spin.value()
            exclude_dc = self._exclude_dc_spin.value()

            tone_freq = self._tone_freq_spin.value()
            if tone_freq <= 0:
                tone_freq = None

            search_low = self._search_low_spin.value()
            search_high = self._search_high_spin.value()
            search_range = None
            if search_low > 0 and search_high > search_low:
                search_range = (search_low, search_high)

            result = analyze_fft(
                ds,
                window_type=window_type,
                num_harmonics=num_harmonics,
                exclude_dc_bins=exclude_dc,
                tone_freq=tone_freq,
                search_range=search_range,
            )
            self._last_result = result

            self._plot_spectrum(result, ds.name)
            self._update_key_metrics(result)
            self._update_secondary_metrics(result)
            self._update_harmonics_table(result)

            self._log(result.description, "success")

        except Exception as exc:
            self._log(f"FFT analysis failed: {exc}", "error")
            QMessageBox.critical(self, "FFT Analysis Error", str(exc))

    def _on_scale_changed(self) -> None:
        """Re-plot when the Y-axis scale selector changes."""
        if self._last_result is not None:
            ds = self._get_current_dataset()
            ds_name = ds.name if ds else "Unknown"
            self._plot_spectrum(self._last_result, ds_name)

    def _on_formulas_toggled(self, checked: bool) -> None:
        """Show or hide formula content labels."""
        for child in self._formulas_box.findChildren(QLabel):
            child.setVisible(checked)

    # ------------------------------------------------------------------
    #  Plotting
    # ------------------------------------------------------------------

    def _plot_spectrum(self, result, dataset_name: str) -> None:
        """Draw the FFT spectrum with fundamental/harmonic markers."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()
        ax = fig.add_subplot(1, 1, 1)

        m = result.metrics
        pd = result.plots_data

        freq_axis = pd["freq_axis"]
        spectrum_dB = pd["spectrum_dB"]
        noise_floor = pd["noise_floor_level"]

        scale = self._scale_combo.currentText()

        # Determine Y-axis data and label
        if scale == "dBFS":
            y_data = spectrum_dB
            y_label = "Amplitude (dBFS)"
        elif scale == "dBc":
            # Shift so fundamental = 0 dBc
            fund_dBFS = m.get("fundamental_amplitude_dBFS", 0.0)
            if np.isfinite(fund_dBFS):
                y_data = spectrum_dB - fund_dBFS
            else:
                y_data = spectrum_dB
            y_label = "Amplitude (dBc)"
        else:
            # Linear: use the magnitude from dBFS -> linear
            y_data = 10.0 ** (spectrum_dB / 20.0)
            y_label = "Amplitude (linear)"

        # ---- Plot the spectrum -----------------------------------------------
        ax.plot(
            freq_axis, y_data,
            color=COLORS["fundamental"],
            linewidth=PLOT_STYLE.get("line_width", 1.2),
            alpha=0.85,
            label="Spectrum",
        )

        # ---- Noise floor line ------------------------------------------------
        if scale == "dBFS":
            nf_line = noise_floor
        elif scale == "dBc":
            fund_dBFS = m.get("fundamental_amplitude_dBFS", 0.0)
            nf_line = noise_floor - fund_dBFS if np.isfinite(fund_dBFS) else noise_floor
        else:
            nf_line = 10.0 ** (noise_floor / 20.0)

        ax.plot(
            freq_axis, nf_line,
            color=COLORS["noise"],
            linewidth=0.9,
            linestyle="--",
            alpha=0.7,
            label="Noise floor",
        )

        # ---- Mark fundamental ------------------------------------------------
        fund_info = pd.get("fundamental_info", {})
        fund_bin = fund_info.get("bin")
        fund_freq = fund_info.get("freq", 0)
        if fund_bin is not None and fund_bin < len(y_data):
            ax.plot(
                freq_axis[fund_bin], y_data[fund_bin],
                marker="v", markersize=10,
                color="#d62728",  # red
                zorder=10,
                label=f"Fund: {format_engineering(fund_freq, 'Hz')}",
            )
            ax.annotate(
                f"f0 = {format_engineering(fund_freq, 'Hz')}",
                xy=(freq_axis[fund_bin], y_data[fund_bin]),
                xytext=(8, 12),
                textcoords="offset points",
                fontsize=PLOT_STYLE.get("legend_size", 9),
                fontweight="bold",
                color="#d62728",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8),
            )

        # ---- Mark harmonics --------------------------------------------------
        harmonics_info = pd.get("harmonics_info", [])
        for h_info in harmonics_info:
            h_bin = h_info.get("bin")
            h_num = h_info.get("harmonic", 0)
            h_freq = h_info.get("frequency", 0)
            if h_bin is not None and h_bin < len(y_data) and h_info.get("amplitude", 0) > 0:
                ax.plot(
                    freq_axis[h_bin], y_data[h_bin],
                    marker="o", markersize=6,
                    color=COLORS["annotation"],  # orange
                    zorder=9,
                )
                ax.annotate(
                    f"H{h_num}",
                    xy=(freq_axis[h_bin], y_data[h_bin]),
                    xytext=(0, 10),
                    textcoords="offset points",
                    fontsize=8,
                    fontweight="bold",
                    color=COLORS["annotation"],
                    ha="center",
                )

        # ---- Axes formatting -------------------------------------------------
        ax.set_title(
            f"FFT Spectrum - {dataset_name}",
            fontsize=PLOT_STYLE.get("title_size", 13),
            fontweight="bold",
        )
        ax.set_xlabel(
            "Frequency (Hz)",
            fontsize=PLOT_STYLE.get("label_size", 11),
        )
        ax.set_ylabel(y_label, fontsize=PLOT_STYLE.get("label_size", 11))

        ax.grid(
            True,
            linestyle=PLOT_STYLE.get("grid_style", "--"),
            alpha=PLOT_STYLE.get("grid_alpha", 0.35),
            color=COLORS.get("grid", "#cccccc"),
        )
        ax.tick_params(labelsize=PLOT_STYLE.get("tick_size", 9))

        ax.legend(
            fontsize=PLOT_STYLE.get("legend_size", 9),
            loc="upper right",
        )

        # Set reasonable Y limits for dB scales
        if scale in ("dBFS", "dBc"):
            valid = y_data[np.isfinite(y_data)]
            if len(valid) > 0:
                y_max = float(np.max(valid)) + 5
                y_min = max(float(np.min(valid)), y_max - 160)
                ax.set_ylim(y_min, y_max)

        self._plot_widget.refresh()

    # ------------------------------------------------------------------
    #  Metrics display
    # ------------------------------------------------------------------

    def _update_key_metrics(self, result) -> None:
        """Update the prominent key-metric cards."""
        m = result.metrics

        def fmt_db(val, prec=2):
            if val is None or not np.isfinite(val):
                return "--"
            return f"{val:.{prec}f}"

        updates = {
            "SNR":          fmt_db(m.get("SNR_dB")),
            "THD":          fmt_db(m.get("THD_dB")),
            "SINAD":        fmt_db(m.get("SINAD_dB")),
            "SFDR":         fmt_db(m.get("SFDR_dBc")),
            "ENOB":         fmt_db(m.get("ENOB"), 2),
            "Noise Floor":  fmt_db(m.get("noise_floor_dB")),
        }

        for name, text in updates.items():
            if name in self._key_labels:
                self._key_labels[name].setText(text)

    def _update_secondary_metrics(self, result) -> None:
        """Update secondary metric labels (signal details)."""
        m = result.metrics

        fund_freq = m.get("fundamental_freq", 0)
        fund_amp = m.get("fundamental_amplitude", 0)
        fund_dBFS = m.get("fundamental_amplitude_dBFS", float("-inf"))
        spur_freq = m.get("spur_frequency", 0)
        spur_amp = m.get("spur_amplitude", 0)
        num_samples = m.get("num_samples", 0)

        self._sec_labels["fund_freq"].setText(
            format_engineering(fund_freq, "Hz") if fund_freq else "--"
        )
        self._sec_labels["fund_amp"].setText(
            f"{fund_amp:.4g}" if fund_amp else "--"
        )
        self._sec_labels["fund_dBFS"].setText(
            f"{fund_dBFS:.2f} dBFS" if np.isfinite(fund_dBFS) else "--"
        )
        self._sec_labels["spur_freq"].setText(
            format_engineering(spur_freq, "Hz") if spur_freq else "--"
        )
        self._sec_labels["spur_amp"].setText(
            f"{spur_amp:.4g}" if spur_amp else "--"
        )
        self._sec_labels["num_samples"].setText(
            f"{num_samples:,}" if num_samples else "--"
        )

    def _update_harmonics_table(self, result) -> None:
        """Populate the harmonics table from the analysis result."""
        harmonics_info = result.plots_data.get("harmonics_info", [])

        # Clear old rows (keep header row 0)
        for labels in self._harmonic_value_labels:
            for lbl in labels:
                lbl.setParent(None)
                lbl.deleteLater()
        self._harmonic_value_labels.clear()

        for idx, h_info in enumerate(harmonics_info):
            row = idx + 1  # row 0 is header

            h_num = h_info.get("harmonic", 0)
            h_freq = h_info.get("frequency", 0)
            h_db = h_info.get("amplitude_dB", float("-inf"))

            lbl_num = QLabel(f"H{h_num}")
            lbl_num.setAlignment(Qt.AlignCenter)
            lbl_num.setStyleSheet("font-size: 9pt; font-weight: bold;")

            lbl_freq = QLabel(format_engineering(h_freq, "Hz") if h_freq else "--")
            lbl_freq.setAlignment(Qt.AlignCenter)
            lbl_freq.setStyleSheet("font-size: 9pt;")

            lbl_db = QLabel(f"{h_db:.1f}" if np.isfinite(h_db) else "--")
            lbl_db.setAlignment(Qt.AlignCenter)
            lbl_db.setStyleSheet("font-size: 9pt;")

            self._harmonics_layout.addWidget(lbl_num, row, 0)
            self._harmonics_layout.addWidget(lbl_freq, row, 1)
            self._harmonics_layout.addWidget(lbl_db, row, 2)

            self._harmonic_value_labels.append((lbl_num, lbl_freq, lbl_db))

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
