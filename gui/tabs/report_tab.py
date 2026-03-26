"""Report Generation tab for the ADC/DAC Analysis Toolbox.

Provides controls for generating HTML reports, exporting CSV metrics, and
saving analysis figures.  Includes a preview panel and generation status log.
"""

from __future__ import annotations

import os
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from reports.report_generator import ReportGenerator


class ReportTab(QWidget):
    """Tab widget for generating and exporting analysis reports.

    Parameters
    ----------
    parent : QWidget
        The main window, expected to expose ``datasets`` (dict),
        ``results`` (list), ``add_dataset()``, and ``log()``.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent
        self._output_dir: str = ""
        self._last_report_path: Optional[str] = None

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
        left_panel.setFixedWidth(300)
        main_layout.addWidget(left_panel)

        # --- CENTER panel (preview) ---
        center_panel = self._build_center_panel()
        main_layout.addWidget(center_panel, stretch=1)

        # --- RIGHT panel (status) ---
        right_panel = self._build_right_panel()
        right_panel.setFixedWidth(280)
        main_layout.addWidget(right_panel)

    # -- Left panel --------------------------------------------------------

    def _build_left_panel(self) -> QWidget:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # Report title
        title_group = QGroupBox("Report Title")
        title_layout = QVBoxLayout(title_group)
        self.report_title_edit = QLineEdit()
        self.report_title_edit.setText("ADC/DAC Analysis Report")
        self.report_title_edit.setToolTip("Title displayed at the top of the report")
        title_layout.addWidget(self.report_title_edit)
        layout.addWidget(title_group)

        # Dataset selector
        ds_group = QGroupBox("Dataset")
        ds_layout = QVBoxLayout(ds_group)
        self.dataset_combo_label = QLabel("Include dataset info:")
        ds_layout.addWidget(self.dataset_combo_label)
        self.dataset_combo = QLineEdit()
        self.dataset_combo.setPlaceholderText("Dataset name for report header...")
        self.dataset_combo.setToolTip(
            "Dataset name to include in the report header"
        )
        ds_layout.addWidget(self.dataset_combo)
        layout.addWidget(ds_group)

        # Results selection
        results_group = QGroupBox("Analysis Results to Include")
        results_layout = QVBoxLayout(results_group)
        self.results_list = QListWidget()
        self.results_list.setToolTip(
            "Check the analysis results to include in the report"
        )
        self.results_list.setMinimumHeight(120)
        results_layout.addWidget(self.results_list)

        refresh_btn = QPushButton("Refresh Results")
        refresh_btn.setToolTip("Reload the list of available analysis results")
        refresh_btn.clicked.connect(self._refresh_results_list)
        results_layout.addWidget(refresh_btn)

        select_layout = QHBoxLayout()
        select_all_btn = QPushButton("Select All")
        select_all_btn.clicked.connect(self._select_all_results)
        select_layout.addWidget(select_all_btn)
        deselect_all_btn = QPushButton("Deselect All")
        deselect_all_btn.clicked.connect(self._deselect_all_results)
        select_layout.addWidget(deselect_all_btn)
        results_layout.addLayout(select_layout)

        layout.addWidget(results_group)

        # Output format
        format_group = QGroupBox("Output Format")
        format_layout = QVBoxLayout(format_group)
        self.html_check = QCheckBox("HTML Report")
        self.html_check.setChecked(True)
        self.html_check.setToolTip("Generate self-contained HTML report")
        format_layout.addWidget(self.html_check)

        self.csv_check = QCheckBox("CSV Metrics")
        self.csv_check.setToolTip("Export metrics to CSV file(s)")
        format_layout.addWidget(self.csv_check)

        self.png_check = QCheckBox("PNG Figures")
        self.png_check.setToolTip("Save analysis figures as PNG images")
        format_layout.addWidget(self.png_check)
        layout.addWidget(format_group)

        # Output directory
        dir_group = QGroupBox("Output Directory")
        dir_layout = QVBoxLayout(dir_group)
        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit()
        self.dir_edit.setReadOnly(True)
        self.dir_edit.setPlaceholderText("Select output directory...")
        dir_row.addWidget(self.dir_edit)

        self.browse_button = QPushButton("Browse...")
        self.browse_button.setFixedWidth(80)
        dir_row.addWidget(self.browse_button)
        dir_layout.addLayout(dir_row)
        layout.addWidget(dir_group)

        # Generate button
        self.generate_button = QPushButton("Generate Report")
        self.generate_button.setMinimumHeight(40)
        self.generate_button.setStyleSheet(
            "QPushButton { background-color: #1a3c5e; color: white; "
            "font-weight: bold; font-size: 13px; border-radius: 4px; }"
            "QPushButton:hover { background-color: #2d6a9f; }"
            "QPushButton:disabled { background-color: #aaaaaa; }"
        )
        layout.addWidget(self.generate_button)

        layout.addStretch()
        scroll.setWidget(panel)
        return scroll

    # -- Center panel ------------------------------------------------------

    def _build_center_panel(self) -> QWidget:
        panel = QWidget(self)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        header = QLabel("Report Preview")
        header.setStyleSheet(
            "QLabel { font-weight: bold; font-size: 14px; color: #1a3c5e; "
            "padding: 4px; }"
        )
        layout.addWidget(header)

        self.preview_text = QTextEdit()
        self.preview_text.setReadOnly(True)
        self.preview_text.setStyleSheet(
            "QTextEdit { font-family: 'Consolas', 'Courier New', monospace; "
            "font-size: 11px; background-color: #fafafa; border: 1px solid #dee2e6; "
            "border-radius: 4px; padding: 8px; }"
        )
        self.preview_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.preview_text)

        # Refresh preview button
        self.preview_button = QPushButton("Refresh Preview")
        self.preview_button.clicked.connect(self._update_preview)
        layout.addWidget(self.preview_button)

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

        # Generation log
        log_group = QGroupBox("Generation Log")
        log_layout = QVBoxLayout(log_group)
        self.status_text = QTextEdit()
        self.status_text.setReadOnly(True)
        self.status_text.setMaximumHeight(250)
        self.status_text.setStyleSheet(
            "QTextEdit { font-family: 'Consolas', 'Courier New', monospace; "
            "font-size: 10px; background-color: #f8f9fa; "
            "border: 1px solid #dee2e6; border-radius: 4px; padding: 6px; }"
        )
        log_layout.addWidget(self.status_text)
        layout.addWidget(log_group)

        # Last report info
        info_group = QGroupBox("Last Generated Report")
        self._info_form = QFormLayout(info_group)
        self._info_form.setLabelAlignment(Qt.AlignRight)

        self.info_path_label = QLabel("--")
        self.info_path_label.setWordWrap(True)
        self.info_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info_path_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #333; }"
        )
        self._info_form.addRow("Path:", self.info_path_label)

        self.info_time_label = QLabel("--")
        self.info_time_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #6c757d; }"
        )
        self._info_form.addRow("Generated:", self.info_time_label)

        self.info_sections_label = QLabel("--")
        self.info_sections_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #333; }"
        )
        self._info_form.addRow("Sections:", self.info_sections_label)

        self.info_formats_label = QLabel("--")
        self.info_formats_label.setStyleSheet(
            "QLabel { font-size: 11px; color: #333; }"
        )
        self._info_form.addRow("Formats:", self.info_formats_label)

        layout.addWidget(info_group)

        # Open report button
        self.open_button = QPushButton("Open Report")
        self.open_button.setMinimumHeight(34)
        self.open_button.setEnabled(False)
        self.open_button.setStyleSheet(
            "QPushButton { background-color: #28a745; color: white; "
            "font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #218838; }"
            "QPushButton:disabled { background-color: #aaaaaa; }"
        )
        layout.addWidget(self.open_button)

        layout.addStretch()
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------
    #  Signals
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.browse_button.clicked.connect(self._browse_directory)
        self.generate_button.clicked.connect(self._generate_report)
        self.open_button.clicked.connect(self._open_report)

    # ------------------------------------------------------------------
    #  Public interface
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Refresh available data (results list and preview).

        This method follows the tab convention of being called when the
        parent's datasets or results change.
        """
        self._refresh_results_list()
        self._update_preview()

    # ------------------------------------------------------------------
    #  Results list management
    # ------------------------------------------------------------------

    def _refresh_results_list(self) -> None:
        """Rebuild the checkable results list from parent.results."""
        self.results_list.clear()
        results = getattr(self._parent, "results", [])
        for i, result in enumerate(results):
            text = f"[{i}] {result.name}"
            if result.description:
                # Truncate long descriptions
                desc = result.description
                if len(desc) > 60:
                    desc = desc[:57] + "..."
                text += f" - {desc}"

            item = QListWidgetItem(text)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked)
            item.setData(Qt.UserRole, i)  # Store index
            self.results_list.addItem(item)

    def _select_all_results(self) -> None:
        """Check all items in the results list."""
        for i in range(self.results_list.count()):
            self.results_list.item(i).setCheckState(Qt.Checked)

    def _deselect_all_results(self) -> None:
        """Uncheck all items in the results list."""
        for i in range(self.results_list.count()):
            self.results_list.item(i).setCheckState(Qt.Unchecked)

    def _get_selected_result_indices(self) -> list[int]:
        """Return the indices of checked results."""
        indices = []
        for i in range(self.results_list.count()):
            item = self.results_list.item(i)
            if item.checkState() == Qt.Checked:
                idx = item.data(Qt.UserRole)
                if idx is not None:
                    indices.append(idx)
        return indices

    # ------------------------------------------------------------------
    #  Directory browsing
    # ------------------------------------------------------------------

    def _browse_directory(self) -> None:
        """Open a directory selection dialog."""
        directory = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", self._output_dir or ""
        )
        if directory:
            self._output_dir = directory
            self.dir_edit.setText(directory)

    # ------------------------------------------------------------------
    #  Preview
    # ------------------------------------------------------------------

    def _update_preview(self) -> None:
        """Update the center preview text with a summary of what will
        be included in the report."""
        lines = []
        title = self.report_title_edit.text().strip() or "Analysis Report"
        ds_name = self.dataset_combo.text().strip()

        lines.append(f"Report Title: {title}")
        lines.append(f"Dataset: {ds_name or '(none)'}")
        lines.append("")

        # Formats
        formats = []
        if self.html_check.isChecked():
            formats.append("HTML")
        if self.csv_check.isChecked():
            formats.append("CSV")
        if self.png_check.isChecked():
            formats.append("PNG")
        lines.append(f"Output Formats: {', '.join(formats) if formats else '(none)'}")
        lines.append(f"Output Directory: {self._output_dir or '(not set)'}")
        lines.append("")
        lines.append("=" * 60)
        lines.append("ANALYSIS RESULTS TO INCLUDE")
        lines.append("=" * 60)
        lines.append("")

        results = getattr(self._parent, "results", [])
        selected = self._get_selected_result_indices()

        if not results:
            lines.append("  No analysis results available.")
            lines.append(
                "  Run some analyses first, then return here to generate a report."
            )
        else:
            lines.append(f"  Total available: {len(results)}")
            lines.append(f"  Selected: {len(selected)}")
            lines.append("")

            for idx in selected:
                if idx < len(results):
                    r = results[idx]
                    lines.append(f"  --- [{idx}] {r.name} ---")
                    if r.description:
                        lines.append(f"  {r.description}")
                    lines.append(f"  Timestamp: {r.timestamp}")
                    lines.append(f"  Metrics: {len(r.metrics)}")
                    if r.metrics:
                        for k, v in r.metrics.items():
                            val_str = self._format_preview_value(v)
                            lines.append(f"    {k}: {val_str}")
                    lines.append("")

        self.preview_text.setPlainText("\n".join(lines))

    @staticmethod
    def _format_preview_value(value) -> str:
        """Format a value for the preview display."""
        if isinstance(value, float):
            if abs(value) == 0:
                return "0"
            if abs(value) >= 1e6 or (abs(value) < 1e-3 and abs(value) > 0):
                return f"{value:.4e}"
            return f"{value:.6g}"
        if isinstance(value, (list, tuple)):
            if len(value) <= 4:
                return str(value)
            return f"[{len(value)} items]"
        return str(value)

    # ------------------------------------------------------------------
    #  Report generation
    # ------------------------------------------------------------------

    def _generate_report(self) -> None:
        """Generate the report in all selected formats."""
        self.status_text.clear()
        self._log_status("Starting report generation...")

        # Validate inputs
        if not self._output_dir:
            self._log_status("ERROR: No output directory selected.")
            self._parent.log("Report: no output directory selected.", "warning")
            return

        formats_selected = (
            self.html_check.isChecked()
            or self.csv_check.isChecked()
            or self.png_check.isChecked()
        )
        if not formats_selected:
            self._log_status("ERROR: No output format selected.")
            self._parent.log("Report: no output format selected.", "warning")
            return

        selected_indices = self._get_selected_result_indices()
        results = getattr(self._parent, "results", [])
        if not selected_indices:
            self._log_status("WARNING: No results selected for the report.")
            self._parent.log(
                "Report: no analysis results selected.", "warning"
            )
            return

        title = self.report_title_edit.text().strip() or "Analysis Report"
        ds_name = self.dataset_combo.text().strip()

        # Ensure output directory exists
        try:
            os.makedirs(self._output_dir, exist_ok=True)
        except OSError as exc:
            self._log_status(f"ERROR: Cannot create output directory: {exc}")
            self._parent.log(f"Report: directory error: {exc}", "error")
            return

        # Build the report generator
        rg = ReportGenerator()
        num_sections = 0
        generated_formats = []

        for idx in selected_indices:
            if idx >= len(results):
                continue
            r = results[idx]
            # Attempt to get a figure from plot_data if it contains
            # sufficient data, but since AnalysisResult stores plot data
            # (not figures), we add the section without a figure.
            rg.add_section(
                title=r.name,
                metrics=r.metrics,
                description=r.description,
                figure=None,
            )
            num_sections += 1
            self._log_status(f"  Added section: {r.name}")

        self._log_status(f"Total sections: {num_sections}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # --- Generate HTML ---
        html_path = None
        if self.html_check.isChecked():
            filename = f"report_{timestamp}.html"
            html_path = os.path.join(self._output_dir, filename)
            try:
                rg.generate_html(
                    filepath=html_path,
                    title=title,
                    dataset_name=ds_name,
                )
                self._log_status(f"HTML report saved: {filename}")
                generated_formats.append("HTML")
            except Exception as exc:
                self._log_status(f"ERROR generating HTML: {exc}")
                self._parent.log(f"Report: HTML generation error: {exc}", "error")

        # --- Export CSV ---
        if self.csv_check.isChecked():
            try:
                # Export metrics from each selected result as separate CSVs
                for idx in selected_indices:
                    if idx >= len(results):
                        continue
                    r = results[idx]
                    safe_name = (
                        r.name.replace(" ", "_")
                        .replace("/", "_")
                        .replace("\\", "_")
                        .replace(":", "_")
                    )
                    csv_filename = f"metrics_{safe_name}_{timestamp}.csv"
                    csv_path = os.path.join(self._output_dir, csv_filename)
                    rg.export_metrics_csv(filepath=csv_path, metrics=r.metrics)
                    self._log_status(f"CSV exported: {csv_filename}")
                generated_formats.append("CSV")
            except Exception as exc:
                self._log_status(f"ERROR exporting CSV: {exc}")
                self._parent.log(f"Report: CSV export error: {exc}", "error")

        # --- Save PNG figures ---
        if self.png_check.isChecked():
            try:
                # Collect any figures that exist in results' plots_data
                # Since AnalysisResult doesn't store actual figure objects,
                # we note that no figures are available for saving.
                figure_count = 0
                self._log_status(
                    "PNG export: AnalysisResult objects contain raw plot data, "
                    "not rendered figures. Use the analysis tabs to save "
                    "individual plot figures via the toolbar."
                )
                if figure_count == 0:
                    self._log_status(
                        "PNG: No pre-rendered figures found in selected results."
                    )
                generated_formats.append("PNG (noted)")
            except Exception as exc:
                self._log_status(f"ERROR saving PNG: {exc}")
                self._parent.log(f"Report: PNG save error: {exc}", "error")

        # --- Update status ---
        self._log_status("")
        self._log_status("=" * 40)
        self._log_status("Report generation complete.")
        self._log_status(
            f"Formats: {', '.join(generated_formats) if generated_formats else 'none'}"
        )

        # Update last report info
        self._last_report_path = html_path
        self.info_path_label.setText(html_path or "(no HTML generated)")
        self.info_time_label.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.info_sections_label.setText(str(num_sections))
        self.info_formats_label.setText(
            ", ".join(generated_formats) if generated_formats else "--"
        )
        self.open_button.setEnabled(html_path is not None)

        self._parent.log(
            f"Report generated: {num_sections} sections, "
            f"formats: {', '.join(generated_formats)}.",
            "info",
        )

    # ------------------------------------------------------------------
    #  Open report
    # ------------------------------------------------------------------

    def _open_report(self) -> None:
        """Open the last generated HTML report in the default browser."""
        if self._last_report_path and os.path.isfile(self._last_report_path):
            url = Path(self._last_report_path).as_uri()
            webbrowser.open(url)
            self._log_status(f"Opened report in browser: {self._last_report_path}")
            self._parent.log("Report: opened in default browser.", "info")
        else:
            self._log_status("No report file found to open.")
            self._parent.log("Report: no report file available to open.", "warning")

    # ------------------------------------------------------------------
    #  Status log helper
    # ------------------------------------------------------------------

    def _log_status(self, message: str) -> None:
        """Append a timestamped line to the status text widget."""
        ts = datetime.now().strftime("%H:%M:%S")
        self.status_text.append(f"[{ts}] {message}")
