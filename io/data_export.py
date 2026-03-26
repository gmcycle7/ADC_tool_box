"""Data export utilities for the ADC/DAC Analysis Toolbox.

Provides helpers to save analysis results, metrics dictionaries, and
Matplotlib figures to disk.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from core.data_model import AnalysisResult


# ---------------------------------------------------------------------------
#  CSV export
# ---------------------------------------------------------------------------

def export_csv(
    result: AnalysisResult,
    filepath: str,
    *,
    include_settings: bool = True,
    include_formulas: bool = True,
) -> None:
    """Write an :class:`AnalysisResult` to a CSV file.

    The output has the following sections (separated by blank rows):

    1. **Header** -- analysis name, description, and timestamp.
    2. **Metrics** -- one row per metric (name, value, optional formula).
    3. **Settings** -- one row per setting (if *include_settings* is True).

    Parameters
    ----------
    result : AnalysisResult
        The analysis result to export.
    filepath : str
        Destination CSV file path.
    include_settings : bool, optional
        Whether to append the settings block (default True).
    include_formulas : bool, optional
        Whether to include formula strings alongside metrics (default True).
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)

        # -- header section -------------------------------------------------
        writer.writerow(["Analysis", result.name])
        if result.description:
            writer.writerow(["Description", result.description])
        writer.writerow(["Timestamp", result.timestamp])
        writer.writerow([])  # blank separator

        # -- metrics section ------------------------------------------------
        if include_formulas:
            writer.writerow(["Metric", "Value", "Formula"])
        else:
            writer.writerow(["Metric", "Value"])

        for key, value in result.metrics.items():
            formatted = _format_value(value)
            if include_formulas:
                formula = result.formulas.get(key, "")
                writer.writerow([key, formatted, formula])
            else:
                writer.writerow([key, formatted])

        # -- settings section -----------------------------------------------
        if include_settings and result.settings:
            writer.writerow([])
            writer.writerow(["Setting", "Value"])
            for key, value in result.settings.items():
                writer.writerow([key, _format_value(value)])


def export_metrics_csv(metrics: Dict[str, Any], filepath: str) -> None:
    """Write a plain metrics dictionary to a two-column CSV.

    Parameters
    ----------
    metrics : dict
        Mapping of metric names to values.
    filepath : str
        Destination CSV file path.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Metric", "Value"])
        for key, value in metrics.items():
            writer.writerow([key, _format_value(value)])


# ---------------------------------------------------------------------------
#  Figure export
# ---------------------------------------------------------------------------

def save_figure(
    fig: Any,
    filepath: str,
    dpi: int = 150,
    **kwargs: Any,
) -> None:
    """Save a Matplotlib figure to disk.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    filepath : str
        Output file path.  The format is inferred from the extension
        (``.png``, ``.pdf``, ``.svg``, etc.).
    dpi : int, optional
        Resolution in dots per inch (default 150).
    **kwargs
        Additional keyword arguments forwarded to
        :meth:`~matplotlib.figure.Figure.savefig`.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Apply sensible defaults that can be overridden via kwargs
    kwargs.setdefault("dpi", dpi)
    kwargs.setdefault("bbox_inches", "tight")
    kwargs.setdefault("facecolor", fig.get_facecolor())

    fig.savefig(str(path), **kwargs)


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _format_value(value: Any) -> str:
    """Convert an arbitrary value to a CSV-friendly string."""
    if isinstance(value, float):
        # Use enough precision but avoid excessive trailing zeros
        if value == 0.0:
            return "0"
        if abs(value) < 1e-3 or abs(value) >= 1e6:
            return f"{value:.6e}"
        return f"{value:.6g}"
    if isinstance(value, np.ndarray):
        if value.size <= 10:
            return np.array2string(value, separator=", ")
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return str(value)
