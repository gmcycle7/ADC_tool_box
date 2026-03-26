"""HTML report generation for the ADC/DAC Analysis Toolbox.

Produces self-contained HTML reports with embedded figures, metric tables,
and professional CSS styling.  Also supports CSV metric export and batch
figure saving.

Typical usage::

    from reports.report_generator import ReportGenerator

    rg = ReportGenerator()
    rg.add_section("FFT Analysis", metrics=fft_result.metrics,
                   description="Spectral analysis of 12-bit ADC output.",
                   figure=fft_fig)
    rg.generate_html("report.html", title="ADC Characterisation",
                     dataset_name="DUT-001 Ch-A")
"""

from __future__ import annotations

import base64
import csv
import io
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
#  Section data structure
# ---------------------------------------------------------------------------

class _Section:
    """Internal container for one report section."""

    __slots__ = ("title", "metrics", "description", "figure", "figure_b64")

    def __init__(
        self,
        title: str,
        metrics: Optional[Dict[str, Any]],
        description: Optional[str],
        figure: Any,
    ):
        self.title = title
        self.metrics = metrics or {}
        self.description = description or ""
        self.figure = figure  # matplotlib Figure or None
        self.figure_b64: Optional[str] = None  # filled during HTML render


# ---------------------------------------------------------------------------
#  Helper: figure -> base64 PNG
# ---------------------------------------------------------------------------

def _figure_to_base64(fig, dpi: int = 150) -> str:
    """Render a matplotlib Figure to a base64-encoded PNG string.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to render.
    dpi : int
        Resolution in dots per inch.

    Returns
    -------
    str
        Base64-encoded PNG data suitable for embedding in an HTML
        ``<img src="data:image/png;base64,...">`` tag.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    buf.close()
    return encoded


# ---------------------------------------------------------------------------
#  Metric formatting
# ---------------------------------------------------------------------------

def _format_metric_value(value: Any) -> str:
    """Format a single metric value for display in the report.

    Floats are formatted to 6 significant figures.  NumPy arrays are
    summarised.  Everything else is converted via ``str()``.

    Parameters
    ----------
    value : Any
        The metric value.

    Returns
    -------
    str
        HTML-safe formatted string.
    """
    if isinstance(value, float):
        if abs(value) == 0:
            return "0"
        # Use scientific notation for very large / very small values
        if abs(value) >= 1e6 or (abs(value) < 1e-3 and abs(value) > 0):
            return f"{value:.4e}"
        return f"{value:.6g}"
    if isinstance(value, np.floating):
        return _format_metric_value(float(value))
    if isinstance(value, np.integer):
        return str(int(value))
    if isinstance(value, np.ndarray):
        if value.size <= 6:
            return str(value)
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    if isinstance(value, (list, tuple)) and len(value) > 10:
        return f"[{len(value)} items]"
    return str(value)


def _escape_html(text: str) -> str:
    """Minimal HTML escaping for user-supplied text."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
#  CSS stylesheet
# ---------------------------------------------------------------------------

_CSS = """\
:root {
    --primary: #1a3c5e;
    --primary-light: #2d6a9f;
    --accent: #e67e22;
    --bg: #f8f9fa;
    --card-bg: #ffffff;
    --border: #dee2e6;
    --text: #212529;
    --text-light: #6c757d;
    --success: #28a745;
    --font-mono: 'Consolas', 'Courier New', monospace;
    --font-sans: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
}

* { box-sizing: border-box; margin: 0; padding: 0; }

body {
    font-family: var(--font-sans);
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    padding: 0;
    margin: 0;
}

.page-header {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-light) 100%);
    color: #ffffff;
    padding: 32px 48px;
    margin-bottom: 24px;
}

.page-header h1 {
    font-size: 28px;
    font-weight: 600;
    margin-bottom: 8px;
    letter-spacing: -0.3px;
}

.page-header .subtitle {
    font-size: 14px;
    opacity: 0.85;
    font-weight: 400;
}

.container {
    max-width: 1100px;
    margin: 0 auto;
    padding: 0 24px 48px;
}

/* Summary bar */
.summary-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 16px;
    margin-bottom: 32px;
}

.summary-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 24px;
    flex: 1 1 200px;
    min-width: 180px;
}

.summary-card .label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--text-light);
    margin-bottom: 4px;
}

.summary-card .value {
    font-size: 16px;
    font-weight: 600;
    color: var(--primary);
    font-family: var(--font-mono);
}

/* Section */
.section {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 24px;
    overflow: hidden;
}

.section-header {
    background: var(--primary);
    color: #ffffff;
    padding: 14px 24px;
    font-size: 18px;
    font-weight: 600;
}

.section-body {
    padding: 24px;
}

.section-description {
    color: var(--text-light);
    font-size: 14px;
    margin-bottom: 20px;
    line-height: 1.5;
}

/* Metrics table */
.metrics-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-bottom: 20px;
}

.metrics-table th,
.metrics-table td {
    text-align: left;
    padding: 10px 16px;
    border-bottom: 1px solid var(--border);
}

.metrics-table th {
    background: #f1f3f5;
    font-weight: 600;
    color: var(--primary);
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.6px;
}

.metrics-table tr:last-child td {
    border-bottom: none;
}

.metrics-table tr:hover td {
    background: #f8f9fa;
}

.metrics-table .metric-name {
    font-family: var(--font-mono);
    font-weight: 500;
    color: var(--text);
}

.metrics-table .metric-value {
    font-family: var(--font-mono);
    color: var(--primary-light);
}

/* Figure */
.figure-container {
    text-align: center;
    margin-top: 16px;
}

.figure-container img {
    max-width: 100%;
    height: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
}

/* Settings table */
.settings-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}

.settings-table th,
.settings-table td {
    text-align: left;
    padding: 8px 16px;
    border-bottom: 1px solid var(--border);
}

.settings-table th {
    background: #f1f3f5;
    font-weight: 600;
    color: var(--primary);
    text-transform: uppercase;
    font-size: 11px;
    letter-spacing: 0.6px;
}

.settings-table .setting-name {
    font-family: var(--font-mono);
    font-weight: 500;
    min-width: 200px;
}

.settings-table .setting-value {
    font-family: var(--font-mono);
    color: var(--text-light);
}

/* Footer */
.footer {
    text-align: center;
    color: var(--text-light);
    font-size: 12px;
    padding: 24px 0;
    border-top: 1px solid var(--border);
    margin-top: 16px;
}

/* Print styles */
@media print {
    body { background: #ffffff; }
    .page-header { background: var(--primary) !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .section { break-inside: avoid; }
}
"""


# ---------------------------------------------------------------------------
#  ReportGenerator class
# ---------------------------------------------------------------------------

class ReportGenerator:
    """Build and export analysis reports in HTML and CSV formats.

    A report is assembled incrementally by calling :meth:`add_section`
    for each analysis result, then rendered to a self-contained HTML
    file via :meth:`generate_html`.

    Attributes
    ----------
    sections : list
        Ordered list of ``(title, content, figure_path)`` tuples
        (exposed for introspection; prefer the public methods).
    """

    def __init__(self) -> None:
        self.sections: List[_Section] = []

    # ------------------------------------------------------------------
    #  Section management
    # ------------------------------------------------------------------

    def add_section(
        self,
        title: str,
        metrics: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        figure: Any = None,
    ) -> None:
        """Add an analysis section to the report.

        Parameters
        ----------
        title : str
            Section heading (e.g. ``"FFT Analysis"``).
        metrics : dict, optional
            Dictionary of metric names to values.  Values may be
            ``float``, ``int``, ``str``, ``np.ndarray``, etc.
        description : str, optional
            Human-readable paragraph describing the analysis.
        figure : matplotlib.figure.Figure, optional
            A Matplotlib figure to embed in the section.  The figure
            is rendered to PNG and base64-encoded so the HTML file is
            fully self-contained.
        """
        self.sections.append(_Section(title, metrics, description, figure))

    # ------------------------------------------------------------------
    #  HTML generation
    # ------------------------------------------------------------------

    def generate_html(
        self,
        filepath: str,
        title: str = "Analysis Report",
        dataset_name: str = "",
        settings: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Render and write a self-contained HTML report to *filepath*.

        Parameters
        ----------
        filepath : str
            Output file path (e.g. ``"report.html"``).
        title : str
            Report title shown in the page header.
        dataset_name : str
            Name of the dataset under test (shown in the summary bar).
        settings : dict, optional
            Global analysis settings to display in a dedicated section
            at the end of the report.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Pre-render all figures to base64
        for sec in self.sections:
            if sec.figure is not None and sec.figure_b64 is None:
                sec.figure_b64 = _figure_to_base64(sec.figure)

        html_parts: List[str] = []

        # --- Document head ---
        html_parts.append("<!DOCTYPE html>")
        html_parts.append('<html lang="en">')
        html_parts.append("<head>")
        html_parts.append('<meta charset="UTF-8">')
        html_parts.append(
            '<meta name="viewport" content="width=device-width, initial-scale=1.0">'
        )
        html_parts.append(f"<title>{_escape_html(title)}</title>")
        html_parts.append(f"<style>\n{_CSS}\n</style>")
        html_parts.append("</head>")
        html_parts.append("<body>")

        # --- Page header ---
        html_parts.append('<div class="page-header">')
        html_parts.append(f"  <h1>{_escape_html(title)}</h1>")
        subtitle_parts = []
        if dataset_name:
            subtitle_parts.append(f"Dataset: {_escape_html(dataset_name)}")
        subtitle_parts.append(f"Generated: {timestamp}")
        html_parts.append(
            f'  <div class="subtitle">{" &nbsp;|&nbsp; ".join(subtitle_parts)}</div>'
        )
        html_parts.append("</div>")

        # --- Container ---
        html_parts.append('<div class="container">')

        # --- Summary bar ---
        html_parts.append('<div class="summary-bar">')
        if dataset_name:
            html_parts.append(self._summary_card("Dataset", dataset_name))
        html_parts.append(
            self._summary_card("Sections", str(len(self.sections)))
        )
        total_metrics = sum(len(s.metrics) for s in self.sections)
        html_parts.append(
            self._summary_card("Metrics", str(total_metrics))
        )
        num_figures = sum(1 for s in self.sections if s.figure_b64)
        html_parts.append(
            self._summary_card("Figures", str(num_figures))
        )
        html_parts.append(
            self._summary_card("Timestamp", timestamp)
        )
        html_parts.append("</div>")  # summary-bar

        # --- Analysis sections ---
        for idx, sec in enumerate(self.sections, start=1):
            html_parts.append(self._render_section(sec, idx))

        # --- Settings section ---
        if settings:
            html_parts.append(self._render_settings(settings))

        # --- Footer ---
        html_parts.append('<div class="footer">')
        html_parts.append(
            "ADC/DAC Analysis Toolbox &mdash; Report generated on "
            f"{timestamp}"
        )
        html_parts.append("</div>")

        html_parts.append("</div>")  # container
        html_parts.append("</body>")
        html_parts.append("</html>")

        html_content = "\n".join(html_parts)

        # Ensure output directory exists
        out_dir = os.path.dirname(filepath)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as fh:
            fh.write(html_content)

    # ------------------------------------------------------------------
    #  CSV export
    # ------------------------------------------------------------------

    def export_metrics_csv(
        self,
        filepath: str,
        metrics: Dict[str, Any],
    ) -> None:
        """Export a metrics dictionary to a CSV file.

        The CSV has two columns: ``Metric`` and ``Value``.

        Parameters
        ----------
        filepath : str
            Output CSV file path.
        metrics : dict
            Dictionary of metric names to values.
        """
        out_dir = os.path.dirname(filepath)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with open(filepath, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Metric", "Value"])
            for key, value in metrics.items():
                writer.writerow([key, _format_metric_value(value)])

    # ------------------------------------------------------------------
    #  Figure saving
    # ------------------------------------------------------------------

    def save_all_figures(
        self,
        directory: str,
        figures: Dict[str, Any],
        dpi: int = 150,
    ) -> None:
        """Save a collection of matplotlib figures as PNG files.

        Parameters
        ----------
        directory : str
            Output directory.  Created if it does not exist.
        figures : dict
            Mapping of ``filename_stem`` -> ``matplotlib.figure.Figure``.
            Each figure is saved as ``<directory>/<filename_stem>.png``.
        dpi : int
            Resolution in dots per inch (default 150).
        """
        os.makedirs(directory, exist_ok=True)

        for name, fig in figures.items():
            # Sanitise the filename stem
            safe_name = (
                name.replace(" ", "_")
                    .replace("/", "_")
                    .replace("\\", "_")
                    .replace(":", "_")
            )
            if not safe_name.lower().endswith(".png"):
                safe_name += ".png"
            out_path = os.path.join(directory, safe_name)
            fig.savefig(
                out_path,
                format="png",
                dpi=dpi,
                bbox_inches="tight",
                facecolor="white",
                edgecolor="none",
            )

    # ------------------------------------------------------------------
    #  Private rendering helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _summary_card(label: str, value: str) -> str:
        """Render a small summary card for the top bar."""
        return (
            '<div class="summary-card">\n'
            f'  <div class="label">{_escape_html(label)}</div>\n'
            f'  <div class="value">{_escape_html(value)}</div>\n'
            "</div>"
        )

    @staticmethod
    def _render_section(sec: _Section, index: int) -> str:
        """Render one analysis section to HTML."""
        parts: List[str] = []
        parts.append('<div class="section">')
        parts.append(
            f'  <div class="section-header">{index}. {_escape_html(sec.title)}</div>'
        )
        parts.append('  <div class="section-body">')

        # Description
        if sec.description:
            parts.append(
                f'    <div class="section-description">'
                f"{_escape_html(sec.description)}</div>"
            )

        # Metrics table
        if sec.metrics:
            parts.append('    <table class="metrics-table">')
            parts.append("      <thead><tr>")
            parts.append('        <th style="width:40%">Metric</th>')
            parts.append('        <th style="width:60%">Value</th>')
            parts.append("      </tr></thead>")
            parts.append("      <tbody>")
            for key, value in sec.metrics.items():
                formatted = _format_metric_value(value)
                parts.append("        <tr>")
                parts.append(
                    f'          <td class="metric-name">'
                    f"{_escape_html(str(key))}</td>"
                )
                parts.append(
                    f'          <td class="metric-value">'
                    f"{_escape_html(formatted)}</td>"
                )
                parts.append("        </tr>")
            parts.append("      </tbody>")
            parts.append("    </table>")

        # Embedded figure
        if sec.figure_b64:
            parts.append('    <div class="figure-container">')
            parts.append(
                f'      <img src="data:image/png;base64,{sec.figure_b64}" '
                f'alt="{_escape_html(sec.title)}">'
            )
            parts.append("    </div>")

        parts.append("  </div>")  # section-body
        parts.append("</div>")  # section
        return "\n".join(parts)

    @staticmethod
    def _render_settings(settings: Dict[str, Any]) -> str:
        """Render the global settings section."""
        parts: List[str] = []
        parts.append('<div class="section">')
        parts.append(
            '  <div class="section-header">Analysis Settings</div>'
        )
        parts.append('  <div class="section-body">')
        parts.append('    <table class="settings-table">')
        parts.append("      <thead><tr>")
        parts.append('        <th style="width:40%">Parameter</th>')
        parts.append('        <th style="width:60%">Value</th>')
        parts.append("      </tr></thead>")
        parts.append("      <tbody>")
        for key, value in settings.items():
            formatted = _format_metric_value(value)
            parts.append("        <tr>")
            parts.append(
                f'          <td class="setting-name">'
                f"{_escape_html(str(key))}</td>"
            )
            parts.append(
                f'          <td class="setting-value">'
                f"{_escape_html(formatted)}</td>"
            )
            parts.append("        </tr>")
        parts.append("      </tbody>")
        parts.append("    </table>")
        parts.append("  </div>")
        parts.append("</div>")
        return "\n".join(parts)
