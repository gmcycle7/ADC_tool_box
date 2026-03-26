"""General-purpose utility functions for the ADC/DAC Analysis Toolbox.

Covers dB conversions, windowing helpers, array look-ups, and
engineering-notation formatting.
"""

from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy.signal import get_window as _scipy_get_window


# ---------------------------------------------------------------------------
#  dB conversions
# ---------------------------------------------------------------------------

def db_to_linear(db_value: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert a decibel value (amplitude, 20 log10) to linear scale.

    Parameters
    ----------
    db_value : float or ndarray
        Value(s) in dB.

    Returns
    -------
    float or ndarray
        Linear amplitude value(s).
    """
    return 10.0 ** (np.asarray(db_value, dtype=np.float64) / 20.0)


def linear_to_db(
    linear_value: Union[float, np.ndarray],
    floor: float = -300.0,
) -> Union[float, np.ndarray]:
    """Convert linear amplitude to decibels (20 * log10).

    Parameters
    ----------
    linear_value : float or ndarray
        Linear amplitude value(s).  Values <= 0 are clipped to *floor*.
    floor : float, optional
        Minimum dB value returned for zero / negative inputs (default -300).

    Returns
    -------
    float or ndarray
        Value(s) in dB.
    """
    arr = np.asarray(linear_value, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 20.0 * np.log10(np.abs(arr))
    result = np.where(np.isfinite(result), result, floor)
    # Return a scalar when a scalar was given
    if result.ndim == 0:
        return float(result)
    return result


def power_to_db(
    power_value: Union[float, np.ndarray],
    floor: float = -300.0,
) -> Union[float, np.ndarray]:
    """Convert power value to decibels (10 * log10).

    Parameters
    ----------
    power_value : float or ndarray
        Power value(s).  Values <= 0 are clipped to *floor*.
    floor : float, optional
        Minimum dB value returned for zero / negative inputs (default -300).

    Returns
    -------
    float or ndarray
        Value(s) in dB.
    """
    arr = np.asarray(power_value, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 10.0 * np.log10(np.abs(arr))
    result = np.where(np.isfinite(result), result, floor)
    if result.ndim == 0:
        return float(result)
    return result


# ---------------------------------------------------------------------------
#  Data normalisation
# ---------------------------------------------------------------------------

def normalize_to_fullscale(data: np.ndarray, full_scale: float) -> np.ndarray:
    """Normalise *data* so that ``full_scale`` maps to the [-1, +1] range.

    Parameters
    ----------
    data : ndarray
        Raw sample values.
    full_scale : float
        Peak-to-peak full-scale range (e.g. 2.0 V).

    Returns
    -------
    ndarray
        Normalised data in [-1, +1].
    """
    half_scale = full_scale / 2.0
    if half_scale == 0:
        return np.zeros_like(data, dtype=np.float64)
    return np.asarray(data, dtype=np.float64) / half_scale


# ---------------------------------------------------------------------------
#  Window helpers
# ---------------------------------------------------------------------------

def get_window(name: str, length: int) -> np.ndarray:
    """Return a window function as a 1-D NumPy array.

    This is a thin wrapper around :func:`scipy.signal.get_window` that
    also accepts the name ``"rectangular"`` (= all ones).

    Parameters
    ----------
    name : str
        Window name (e.g. ``"hann"``, ``"hamming"``, ``"rectangular"``).
    length : int
        Number of samples.

    Returns
    -------
    ndarray
        Window coefficients of shape ``(length,)``.
    """
    name_lower = name.strip().lower()
    if name_lower in ("rectangular", "rect", "boxcar", "none"):
        return np.ones(length, dtype=np.float64)
    # scipy uses 'hann' not 'hanning'; accept both
    if name_lower == "hanning":
        name_lower = "hann"
    return _scipy_get_window(name_lower, length, fftbins=True).astype(np.float64)


def coherent_gain(window: np.ndarray) -> float:
    """Coherent gain (CG) of a window = mean(window).

    The coherent gain is the ratio of the windowed sum to the
    un-windowed (rectangular) sum.

    Parameters
    ----------
    window : ndarray
        Window coefficients.

    Returns
    -------
    float
        Coherent gain (dimensionless, in [0, 1] for standard windows).
    """
    return float(np.mean(window))


def noise_bandwidth(window: np.ndarray) -> float:
    """Equivalent noise bandwidth (ENBW) of a window, in bins.

    .. math::

        \\text{ENBW} = N \\frac{\\sum w_i^2}{\\left(\\sum w_i\\right)^2}

    Parameters
    ----------
    window : ndarray
        Window coefficients.

    Returns
    -------
    float
        ENBW expressed in frequency bins.
    """
    n = len(window)
    w = window.astype(np.float64)
    sum_w = np.sum(w)
    if sum_w == 0:
        return 0.0
    return float(n * np.sum(w ** 2) / (sum_w ** 2))


# ---------------------------------------------------------------------------
#  Array look-up
# ---------------------------------------------------------------------------

def find_nearest_index(array: np.ndarray, value: float) -> int:
    """Return the index of the element in *array* closest to *value*.

    Parameters
    ----------
    array : ndarray
        1-D array to search.
    value : float
        Target value.

    Returns
    -------
    int
        Index of the nearest element.
    """
    arr = np.asarray(array, dtype=np.float64)
    return int(np.argmin(np.abs(arr - value)))


# ---------------------------------------------------------------------------
#  Engineering-notation formatting
# ---------------------------------------------------------------------------

_SI_PREFIXES = [
    (1e24,  "Y"),
    (1e21,  "Z"),
    (1e18,  "E"),
    (1e15,  "P"),
    (1e12,  "T"),
    (1e9,   "G"),
    (1e6,   "M"),
    (1e3,   "k"),
    (1e0,   ""),
    (1e-3,  "m"),
    (1e-6,  "u"),
    (1e-9,  "n"),
    (1e-12, "p"),
    (1e-15, "f"),
    (1e-18, "a"),
    (1e-21, "z"),
    (1e-24, "y"),
]


def format_engineering(value: float, unit: str = "") -> str:
    """Format *value* with an SI prefix and optional *unit*.

    Examples
    --------
    >>> format_engineering(1.23e6, "Hz")
    '1.23 MHz'
    >>> format_engineering(456e-6, "V")
    '456 uV'
    >>> format_engineering(0.0, "V")
    '0 V'

    Parameters
    ----------
    value : float
        Numeric value to format.
    unit : str, optional
        Unit string (e.g. ``"Hz"``, ``"V"``).

    Returns
    -------
    str
        Formatted string with SI prefix.
    """
    if value == 0:
        return f"0 {unit}".strip()

    abs_val = abs(value)
    sign = "-" if value < 0 else ""

    for threshold, prefix in _SI_PREFIXES:
        if abs_val >= threshold:
            scaled = abs_val / threshold
            # Choose a sensible number of decimal places
            if scaled >= 100:
                formatted = f"{scaled:.1f}"
            elif scaled >= 10:
                formatted = f"{scaled:.2f}"
            else:
                formatted = f"{scaled:.3f}"
            # Strip trailing zeros after the decimal point
            if "." in formatted:
                formatted = formatted.rstrip("0").rstrip(".")
            return f"{sign}{formatted} {prefix}{unit}".strip()

    # Fallback for extremely small values
    return f"{value:.3g} {unit}".strip()
