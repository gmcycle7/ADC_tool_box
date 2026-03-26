"""Data import routines for the ADC/DAC Analysis Toolbox.

Supports CSV, TXT (whitespace / tab / custom delimited), and Excel files.
Each importer returns a fully populated :class:`core.DataSet`.
"""

from __future__ import annotations

import csv
import io
import os
import re
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from core.data_model import DataSet
from core.config import DEFAULT_FS, DEFAULT_NBITS, DEFAULT_FULL_SCALE


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _guess_delimiter(sample_lines: Sequence[str]) -> str:
    """Heuristically guess the column delimiter from a few lines of text.

    Tries comma, tab, semicolon, and whitespace in that priority order.
    """
    candidates = [",", "\t", ";"]
    for delim in candidates:
        counts = [line.count(delim) for line in sample_lines if line.strip()]
        if counts and min(counts) >= 1:
            return delim
    # Fall back to whitespace splitting (handled specially by csv.reader)
    return None  # signals "use whitespace splitting"


def _is_comment_or_empty(line: str) -> bool:
    """Return True if *line* is blank or starts with a comment character."""
    stripped = line.strip()
    return stripped == "" or stripped.startswith("#") or stripped.startswith("%")


def _is_numeric(value: str) -> bool:
    """Return True if *value* can be parsed as a float."""
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def _read_text_lines(filepath: str, encoding: str = "utf-8") -> list[str]:
    """Read all lines from a text file, trying a fallback encoding."""
    path = Path(filepath)
    try:
        return path.read_text(encoding=encoding).splitlines()
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1").splitlines()


def _parse_numeric_text(
    filepath: str,
    delimiter: Optional[str] = None,
    **kwargs: Any,
) -> tuple[np.ndarray, Optional[np.ndarray], list[str]]:
    """Parse a text file and return ``(values, time_or_None, headers)``.

    Handles:
    - Single-column (values only) and two-column (time, value) layouts.
    - Header rows that contain non-numeric tokens.
    - Comment lines starting with ``#`` or ``%``.
    - Blank lines.

    Additional *kwargs* are accepted but ignored so callers can forward
    arbitrary keyword arguments without filtering.
    """
    lines = _read_text_lines(filepath)

    # Filter out comments / blanks for delimiter detection
    data_lines = [ln for ln in lines if not _is_comment_or_empty(ln)]
    if not data_lines:
        raise ValueError(f"No data found in {filepath}")

    if delimiter is None:
        delimiter = _guess_delimiter(data_lines[:20])

    # --- tokenise all data lines ------------------------------------------
    headers: list[str] = []
    rows: list[list[float]] = []

    for line in data_lines:
        if delimiter is not None:
            tokens = [t.strip() for t in line.split(delimiter)]
        else:
            tokens = line.split()

        # Skip fully empty token lists
        tokens = [t for t in tokens if t != ""]
        if not tokens:
            continue

        # If the first non-comment line is non-numeric, treat as header
        if not rows and not _is_numeric(tokens[0]):
            headers = tokens
            continue

        # Try to convert all tokens to float
        numeric_row: list[float] = []
        skip_row = False
        for t in tokens:
            try:
                numeric_row.append(float(t))
            except ValueError:
                skip_row = True
                break
        if skip_row:
            # If we have no data yet this might be a header variant
            if not rows:
                headers = tokens
            continue

        rows.append(numeric_row)

    if not rows:
        raise ValueError(f"No numeric data could be parsed from {filepath}")

    arr = np.array(rows, dtype=np.float64)

    if arr.ndim == 1 or arr.shape[1] == 1:
        # Single column -> values only
        values = arr.flatten()
        time = None
    elif arr.shape[1] == 2:
        # Two columns -> first is time, second is value
        time = arr[:, 0]
        values = arr[:, 1]
    else:
        # More than 2 columns -> take first two (time, value)
        time = arr[:, 0]
        values = arr[:, 1]

    return values, time, headers


def _build_dataset(
    filepath: str,
    values: np.ndarray,
    time: Optional[np.ndarray],
    headers: list[str],
    **kwargs: Any,
) -> DataSet:
    """Construct a :class:`DataSet` from parsed arrays and caller overrides."""
    name = kwargs.pop("name", Path(filepath).stem)
    fs = kwargs.pop("fs", DEFAULT_FS)
    nbits = kwargs.pop("nbits", DEFAULT_NBITS)
    full_scale = kwargs.pop("full_scale", DEFAULT_FULL_SCALE)
    tone_freq = kwargs.pop("tone_freq", 0.0)
    window_type = kwargs.pop("window_type", "hann")

    # If time was provided we can infer fs from the sample spacing
    if time is not None and len(time) >= 2:
        dt = np.median(np.diff(time))
        if dt > 0:
            fs = kwargs.get("fs", 1.0 / dt)
            # If caller explicitly passed fs, honour it
            if "fs" not in kwargs:
                fs = 1.0 / dt

    metadata: dict[str, Any] = {
        "source_file": str(Path(filepath).resolve()),
        "headers": headers,
    }
    metadata.update(kwargs.pop("metadata", {}))

    return DataSet(
        name=name,
        data=values,
        time=time,
        fs=float(fs),
        nbits=int(nbits),
        full_scale=float(full_scale),
        tone_freq=float(tone_freq),
        window_type=window_type,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
#  Public import functions
# ---------------------------------------------------------------------------

def import_csv(filepath: str, **kwargs: Any) -> DataSet:
    """Import a CSV file and return a :class:`DataSet`.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    **kwargs
        Optional overrides forwarded to :class:`DataSet` construction
        (``fs``, ``nbits``, ``full_scale``, ``name``, ``tone_freq``,
        ``window_type``, ``metadata``).
        Also accepts ``delimiter`` to force a specific column separator.

    Returns
    -------
    DataSet
    """
    delimiter = kwargs.pop("delimiter", ",")
    values, time, headers = _parse_numeric_text(filepath, delimiter=delimiter, **kwargs)
    return _build_dataset(filepath, values, time, headers, **kwargs)


def import_txt(filepath: str, **kwargs: Any) -> DataSet:
    """Import a whitespace / tab / auto-detected delimited text file.

    Parameters
    ----------
    filepath : str
        Path to the text file.
    **kwargs
        Same overrides as :func:`import_csv`.  ``delimiter`` may be given
        to force a specific separator; otherwise it is auto-detected.

    Returns
    -------
    DataSet
    """
    delimiter = kwargs.pop("delimiter", None)  # None = auto-detect
    values, time, headers = _parse_numeric_text(filepath, delimiter=delimiter, **kwargs)
    return _build_dataset(filepath, values, time, headers, **kwargs)


def import_excel(filepath: str, **kwargs: Any) -> DataSet:
    """Import an Excel (``.xls`` / ``.xlsx``) file and return a :class:`DataSet`.

    Requires the ``openpyxl`` package for ``.xlsx`` files.

    Parameters
    ----------
    filepath : str
        Path to the Excel workbook.
    **kwargs
        Optional overrides (see :func:`import_csv`).  Additionally accepts:

        - ``sheet_name`` (str | int): sheet to read (default: first sheet).
        - ``header_row`` (int | None): 0-based row index of the header;
          *None* means no header.

    Returns
    -------
    DataSet
    """
    try:
        import openpyxl
    except ImportError:
        raise ImportError(
            "The 'openpyxl' package is required to read Excel files.  "
            "Install it with:  pip install openpyxl"
        )

    sheet_name = kwargs.pop("sheet_name", None)
    header_row = kwargs.pop("header_row", 0)

    wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)

    if sheet_name is not None:
        if isinstance(sheet_name, int):
            ws = wb.worksheets[sheet_name]
        else:
            ws = wb[sheet_name]
    else:
        ws = wb.active

    all_rows: list[list[Any]] = []
    for row in ws.iter_rows(values_only=True):
        all_rows.append(list(row))
    wb.close()

    if not all_rows:
        raise ValueError(f"Excel sheet is empty in {filepath}")

    headers: list[str] = []
    data_start = 0

    if header_row is not None and header_row < len(all_rows):
        headers = [str(c) if c is not None else "" for c in all_rows[header_row]]
        data_start = header_row + 1

    # Parse numeric rows
    rows: list[list[float]] = []
    for raw_row in all_rows[data_start:]:
        numeric_row: list[float] = []
        skip = False
        for cell in raw_row:
            if cell is None:
                continue
            try:
                numeric_row.append(float(cell))
            except (ValueError, TypeError):
                skip = True
                break
        if skip or not numeric_row:
            continue
        rows.append(numeric_row)

    if not rows:
        raise ValueError(f"No numeric data found in Excel file {filepath}")

    arr = np.array(rows, dtype=np.float64)

    if arr.ndim == 1 or arr.shape[1] == 1:
        values = arr.flatten()
        time = None
    elif arr.shape[1] == 2:
        time = arr[:, 0]
        values = arr[:, 1]
    else:
        time = arr[:, 0]
        values = arr[:, 1]

    return _build_dataset(filepath, values, time, headers, **kwargs)


def auto_import(filepath: str, **kwargs: Any) -> DataSet:
    """Detect the file format by extension and import accordingly.

    Supported extensions: ``.csv``, ``.txt``, ``.tsv``, ``.dat``,
    ``.xls``, ``.xlsx``.

    Parameters
    ----------
    filepath : str
        Path to the data file.
    **kwargs
        Forwarded to the appropriate importer.

    Returns
    -------
    DataSet
    """
    ext = Path(filepath).suffix.lower()

    if ext == ".csv":
        return import_csv(filepath, **kwargs)
    elif ext in (".xls", ".xlsx"):
        return import_excel(filepath, **kwargs)
    elif ext in (".txt", ".tsv", ".dat", ".log", ""):
        return import_txt(filepath, **kwargs)
    else:
        # Best-effort: try as generic text
        return import_txt(filepath, **kwargs)


# ---------------------------------------------------------------------------
#  Preview / inspection helpers
# ---------------------------------------------------------------------------

def parse_columns(filepath: str) -> list[str]:
    """Return column header names detected in *filepath*.

    If no header is found an empty list is returned.

    Parameters
    ----------
    filepath : str
        Path to the data file.

    Returns
    -------
    list of str
    """
    ext = Path(filepath).suffix.lower()

    if ext in (".xls", ".xlsx"):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
            ws = wb.active
            first_row = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
            wb.close()
            if first_row is None:
                return []
            return [str(c) if c is not None else "" for c in first_row]
        except Exception:
            return []

    lines = _read_text_lines(filepath)
    data_lines = [ln for ln in lines if not _is_comment_or_empty(ln)]
    if not data_lines:
        return []

    delimiter = _guess_delimiter(data_lines[:20])
    first = data_lines[0]
    if delimiter is not None:
        tokens = [t.strip() for t in first.split(delimiter)]
    else:
        tokens = first.split()

    # Only return as headers if at least one token is non-numeric
    if any(not _is_numeric(t) for t in tokens):
        return tokens
    return []


def preview_file(filepath: str, max_rows: int = 20) -> list[list[str]]:
    """Read up to *max_rows* rows from *filepath* for quick inspection.

    Parameters
    ----------
    filepath : str
        Path to the data file.
    max_rows : int, optional
        Maximum number of rows to return (default 20).

    Returns
    -------
    list of list of str
        Each inner list is one row of string-valued cells.
    """
    ext = Path(filepath).suffix.lower()

    if ext in (".xls", ".xlsx"):
        try:
            import openpyxl
            wb = openpyxl.load_workbook(filepath, read_only=True, data_only=True)
            ws = wb.active
            result: list[list[str]] = []
            for i, row in enumerate(ws.iter_rows(values_only=True)):
                if i >= max_rows:
                    break
                result.append([str(c) if c is not None else "" for c in row])
            wb.close()
            return result
        except Exception:
            return []

    lines = _read_text_lines(filepath)
    delimiter = _guess_delimiter(lines[:20])

    result = []
    for line in lines[:max_rows]:
        if delimiter is not None:
            tokens = [t.strip() for t in line.split(delimiter)]
        else:
            tokens = line.split()
        result.append(tokens)
    return result
