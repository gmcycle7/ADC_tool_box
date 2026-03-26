"""ADC Static Analysis tab for the ADC/DAC Analysis Toolbox.

Provides DNL, INL, code histogram analysis with endpoint and best-fit
methods for ramp and sine-wave inputs.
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
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.config import COLORS
from core.data_model import AnalysisResult
from gui.widgets.plot_widget import PlotWidget


class ADCStaticTab(QWidget):
    """ADC static linearity analysis tab."""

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
        self._dataset_combo.setToolTip("Select a dataset for analysis")
        ds_layout.addWidget(self._dataset_combo)
        btn_refresh = QPushButton("Refresh List")
        btn_refresh.clicked.connect(self.refresh_datasets)
        ds_layout.addWidget(btn_refresh)
        layout.addWidget(ds_group)

        # Parameters
        param_group = QGroupBox("Parameters")
        param_form = QFormLayout(param_group)

        self._nbits_spin = QSpinBox()
        self._nbits_spin.setRange(1, 24)
        self._nbits_spin.setValue(12)
        self._nbits_spin.setToolTip("ADC resolution in bits")
        param_form.addRow("ADC Bits:", self._nbits_spin)

        self._method_combo = QComboBox()
        self._method_combo.addItems(["endpoint", "bestfit"])
        self._method_combo.setToolTip("INL computation method")
        param_form.addRow("Method:", self._method_combo)

        self._input_type_combo = QComboBox()
        self._input_type_combo.addItems(["ramp", "sine"])
        self._input_type_combo.setToolTip("Input signal type for histogram test")
        param_form.addRow("Input Type:", self._input_type_combo)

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

        btn_demo = QPushButton("Generate ADC Ramp Demo")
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

        # Scrollable results area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        results_widget = QWidget()
        results_form = QFormLayout(results_widget)
        results_form.setLabelAlignment(Qt.AlignRight)
        results_form.setContentsMargins(4, 4, 4, 4)
        results_form.setSpacing(4)

        self._lbl_max_dnl = QLabel("--")
        self._lbl_min_dnl = QLabel("--")
        self._lbl_max_inl = QLabel("--")
        self._lbl_min_inl = QLabel("--")
        self._lbl_offset_error = QLabel("--")
        self._lbl_gain_error = QLabel("--")
        self._lbl_missing_count = QLabel("--")
        self._lbl_method = QLabel("--")

        results_form.addRow("Max DNL (LSB):", self._lbl_max_dnl)
        results_form.addRow("Min DNL (LSB):", self._lbl_min_dnl)
        results_form.addRow("Max INL (LSB):", self._lbl_max_inl)
        results_form.addRow("Min INL (LSB):", self._lbl_min_inl)
        results_form.addRow("Offset Error (LSB):", self._lbl_offset_error)
        results_form.addRow("Gain Error (LSB):", self._lbl_gain_error)
        results_form.addRow("Missing Codes:", self._lbl_missing_count)
        results_form.addRow("Method:", self._lbl_method)

        scroll.setWidget(results_widget)
        layout.addWidget(scroll)

        # Missing codes detail
        mc_label = QLabel("Missing Codes List:")
        mc_label.setStyleSheet("font-weight: bold; font-size: 11px;")
        layout.addWidget(mc_label)

        self._txt_missing_codes = QTextEdit()
        self._txt_missing_codes.setReadOnly(True)
        self._txt_missing_codes.setMaximumHeight(120)
        self._txt_missing_codes.setPlaceholderText("No missing codes")
        layout.addWidget(self._txt_missing_codes)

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
        """Generate ADC ramp demo data and add to parent datasets."""
        try:
            from demo.generators import generate_adc_ramp_codes

            nbits = self._nbits_spin.value()
            dataset = generate_adc_ramp_codes(
                nbits=nbits,
                num_samples_per_code=100,
                missing_codes=[512, 1024] if nbits >= 11 else [],
                noise_lsb=0.3,
            )
            if self._parent and hasattr(self._parent, "add_dataset"):
                self._parent.add_dataset(dataset)
            if self._parent and hasattr(self._parent, "log"):
                self._parent.log(
                    f"Generated ADC ramp demo: {dataset.name}", "info"
                )
            self.refresh_datasets()
            # Auto-select the newly added dataset
            idx = self._dataset_combo.findText(dataset.name)
            if idx >= 0:
                self._dataset_combo.setCurrentIndex(idx)
        except Exception as exc:
            QMessageBox.critical(
                self, "Demo Generation Error", f"Failed to generate demo:\n{exc}"
            )

    def _on_analyze(self) -> None:
        """Run ADC static analysis on the selected dataset."""
        ds_name = self._dataset_combo.currentText()
        if not ds_name:
            QMessageBox.warning(self, "No Dataset", "Please select a dataset first.")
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
            from analysis.adc_static import analyze_adc_static

            nbits = self._nbits_spin.value()
            method = self._method_combo.currentText()
            input_type = self._input_type_combo.currentText()

            result = analyze_adc_static(
                codes=dataset.data,
                nbits=nbits,
                method=method,
                input_type=input_type,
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
                f"ADC static analysis failed:\n{exc}\n\n"
                f"{traceback.format_exc()}",
            )

    # ------------------------------------------------------------------
    #  Result display
    # ------------------------------------------------------------------

    def _update_results(self, result: AnalysisResult) -> None:
        """Populate right-panel labels from analysis result."""
        m = result.metrics

        self._lbl_max_dnl.setText(f"{m.get('max_dnl', 0):.4f}")
        self._lbl_min_dnl.setText(f"{m.get('min_dnl', 0):.4f}")
        self._lbl_max_inl.setText(f"{m.get('max_inl', 0):.4f}")
        self._lbl_min_inl.setText(f"{m.get('min_inl', 0):.4f}")
        self._lbl_offset_error.setText(f"{m.get('offset_error', 0):.4f}")
        self._lbl_gain_error.setText(f"{m.get('gain_error', 0):.4f}")

        missing_count = m.get("missing_codes_count", 0)
        self._lbl_missing_count.setText(str(missing_count))

        method = m.get("method", "--")
        input_type = m.get("input_type", "--")
        self._lbl_method.setText(f"{method} / {input_type}")

        missing_list = m.get("missing_codes_list", [])
        if missing_list:
            self._txt_missing_codes.setText(
                ", ".join(str(c) for c in missing_list)
            )
        else:
            self._txt_missing_codes.clear()

    def _update_plots(self, result: AnalysisResult) -> None:
        """Draw 3 stacked subplots: histogram, DNL, INL."""
        self._plot_widget.clear()
        fig = self._plot_widget.get_figure()

        pd = result.plots_data
        code_axis = pd.get("code_axis", np.array([]))
        dnl = pd.get("dnl", np.array([]))
        inl = pd.get("inl", np.array([]))
        histogram = pd.get("histogram", np.array([]))

        if code_axis.size == 0:
            ax = fig.add_subplot(1, 1, 1)
            ax.text(
                0.5, 0.5, "No data to plot",
                ha="center", va="center", fontsize=14, transform=ax.transAxes,
            )
            self._plot_widget.refresh()
            return

        color_signal = COLORS.get("signal", "#2ca02c")
        color_measured = COLORS.get("measured", "#1f77b4")
        color_annotation = COLORS.get("annotation", "#ff7f0e")

        # -- Subplot 1: Code Histogram ------------------------------------
        ax1 = fig.add_subplot(3, 1, 1)
        ax1.bar(
            code_axis, histogram, width=1.0, color=color_signal,
            alpha=0.7, linewidth=0,
        )
        ax1.set_title("Code Histogram", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Code")
        ax1.set_ylabel("Count")
        ax1.grid(True, linestyle="--", alpha=0.35)

        # -- Subplot 2: DNL vs Code ----------------------------------------
        ax2 = fig.add_subplot(3, 1, 2)
        ax2.plot(
            code_axis, dnl, color=color_measured, linewidth=0.6,
            label="DNL",
        )
        # Reference lines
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

        # -- Subplot 3: INL vs Code ----------------------------------------
        ax3 = fig.add_subplot(3, 1, 3)
        ax3.plot(
            code_axis, inl, color=color_measured, linewidth=0.8,
            label="INL",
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
