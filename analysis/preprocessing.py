"""Data preprocessing utilities for the ADC/DAC Analysis Toolbox.

Simple, composable functions for conditioning raw sampled data before
analysis: mean removal, detrending, resampling, interpolation,
smoothing, normalisation, and cropping.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as _sig


# ---------------------------------------------------------------------------
#  Mean removal
# ---------------------------------------------------------------------------

def remove_mean(data: np.ndarray) -> np.ndarray:
    """Remove the DC offset (arithmetic mean) from *data*.

    Parameters
    ----------
    data : ndarray
        Input signal (1-D or N-D; mean is removed along the last axis).

    Returns
    -------
    ndarray
        Zero-mean copy of *data* (float64).

    Examples
    --------
    >>> remove_mean(np.array([2.0, 4.0, 6.0]))
    array([-2.,  0.,  2.])
    """
    arr = np.asarray(data, dtype=np.float64)
    return arr - np.mean(arr)


# ---------------------------------------------------------------------------
#  Detrend
# ---------------------------------------------------------------------------

def detrend_data(data: np.ndarray, type: str = "linear") -> np.ndarray:
    """Remove a linear (or constant) trend from *data*.

    Wraps :func:`scipy.signal.detrend`.

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    type : str
        ``"linear"`` (default) removes a best-fit straight line.
        ``"constant"`` removes the mean (same as :func:`remove_mean`).

    Returns
    -------
    ndarray
        Detrended copy of *data* (float64).

    Examples
    --------
    >>> x = np.array([1.0, 2.1, 3.0, 4.05, 5.0])
    >>> detrend_data(x).max() < 0.1
    True
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return _sig.detrend(arr, type=type)


# ---------------------------------------------------------------------------
#  Resampling
# ---------------------------------------------------------------------------

def resample_data(
    data: np.ndarray,
    original_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample *data* from *original_fs* to *target_fs*.

    Uses :func:`scipy.signal.resample` (FFT-based sinc interpolation).
    The output length is ``round(len(data) * target_fs / original_fs)``.

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    original_fs : float
        Original sampling rate (Hz).  Must be > 0.
    target_fs : float
        Desired sampling rate (Hz).  Must be > 0.

    Returns
    -------
    ndarray
        Resampled signal (float64).

    Raises
    ------
    ValueError
        If either sampling rate is non-positive, or *data* is empty.

    Examples
    --------
    >>> x = np.sin(2 * np.pi * 100 * np.arange(1000) / 10000)
    >>> y = resample_data(x, 10000, 20000)
    >>> y.shape
    (2000,)
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot resample an empty array.")
    if original_fs <= 0 or target_fs <= 0:
        raise ValueError(
            f"Sampling rates must be positive (got original_fs={original_fs}, "
            f"target_fs={target_fs})."
        )

    num_output = int(round(arr.size * target_fs / original_fs))
    if num_output < 1:
        num_output = 1

    return _sig.resample(arr, num_output).astype(np.float64)


# ---------------------------------------------------------------------------
#  Interpolation (integer up-sampling)
# ---------------------------------------------------------------------------

def interpolate_data(data: np.ndarray, factor: int) -> np.ndarray:
    """Up-sample *data* by an integer *factor* using polyphase FIR filtering.

    Uses :func:`scipy.signal.resample_poly` which inserts zeros and
    applies an anti-imaging low-pass filter.

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    factor : int
        Integer up-sampling factor (>= 1).

    Returns
    -------
    ndarray
        Interpolated signal with ``len(data) * factor`` samples (float64).

    Raises
    ------
    ValueError
        If *factor* < 1 or *data* is empty.

    Examples
    --------
    >>> x = np.array([0.0, 1.0, 0.0, -1.0])
    >>> interpolate_data(x, 2).shape
    (8,)
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot interpolate an empty array.")
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"Interpolation factor must be >= 1, got {factor}.")
    if factor == 1:
        return arr.copy()

    return _sig.resample_poly(arr, up=factor, down=1).astype(np.float64)


# ---------------------------------------------------------------------------
#  Moving-average smoothing
# ---------------------------------------------------------------------------

def moving_average(data: np.ndarray, window_size: int) -> np.ndarray:
    """Apply a centred moving-average filter.

    The output has the same length as the input.  Boundary samples are
    handled with ``mode='same'`` convolution (edges taper toward the
    un-averaged value).

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    window_size : int
        Width of the averaging window (number of samples).  Must be >= 1.
        Even values are accepted (the window is not symmetric but still
        valid).

    Returns
    -------
    ndarray
        Smoothed signal (float64, same length as *data*).

    Raises
    ------
    ValueError
        If *window_size* < 1 or *data* is empty.

    Examples
    --------
    >>> x = np.array([1.0, 3.0, 5.0, 3.0, 1.0])
    >>> moving_average(x, 3)
    array([1.33333333, 3.        , 3.66666667, 3.        , 1.33333333])
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot smooth an empty array.")
    window_size = int(window_size)
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}.")
    if window_size == 1:
        return arr.copy()

    # Clip window_size to array length
    window_size = min(window_size, arr.size)

    kernel = np.ones(window_size, dtype=np.float64) / window_size
    return np.convolve(arr, kernel, mode="same")


# ---------------------------------------------------------------------------
#  FIR low-pass smoothing
# ---------------------------------------------------------------------------

def fir_smooth(
    data: np.ndarray,
    num_taps: int = 21,
    cutoff: float = 0.1,
) -> np.ndarray:
    """Smooth *data* with a low-pass FIR filter (windowed-sinc).

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    num_taps : int
        Number of FIR filter coefficients (must be odd and >= 3 for a
        symmetric filter).  Even values are silently incremented by 1.
    cutoff : float
        Normalised cutoff frequency in the range (0, 1), where 1
        corresponds to the Nyquist frequency (fs / 2).

    Returns
    -------
    ndarray
        Filtered signal (float64, same length as *data*).

    Raises
    ------
    ValueError
        If *cutoff* is outside (0, 1), *num_taps* < 3, or *data* is empty.

    Notes
    -----
    Uses :func:`scipy.signal.firwin` to design the filter and
    :func:`scipy.signal.filtfilt` for zero-phase filtering so that no
    time shift is introduced.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot filter an empty array.")
    num_taps = int(num_taps)
    if num_taps < 3:
        raise ValueError(f"num_taps must be >= 3, got {num_taps}.")
    # Ensure odd number of taps for a symmetric (type I) filter
    if num_taps % 2 == 0:
        num_taps += 1
    if not (0 < cutoff < 1):
        raise ValueError(
            f"cutoff must be in the open interval (0, 1), got {cutoff}."
        )

    # filtfilt requires data length > 3 * (num_taps - 1) at minimum.
    # Fall back to lfilter if data is too short.
    padlen_needed = 3 * (num_taps - 1)
    if arr.size <= padlen_needed:
        # Reduce num_taps to fit, or use lfilter with minimal padding
        reduced_taps = max(3, (arr.size // 3) | 1)  # ensure odd
        if reduced_taps < 3:
            return arr.copy()
        taps = _sig.firwin(reduced_taps, cutoff)
        # Use lfilter (causal) as filtfilt won't work
        return _sig.lfilter(taps, 1.0, arr).astype(np.float64)

    taps = _sig.firwin(num_taps, cutoff)
    return _sig.filtfilt(taps, 1.0, arr).astype(np.float64)


# ---------------------------------------------------------------------------
#  Full-scale normalisation
# ---------------------------------------------------------------------------

def normalize_fullscale(data: np.ndarray, full_scale: float) -> np.ndarray:
    """Normalise *data* so that the full-scale range maps to [-1, +1].

    Parameters
    ----------
    data : ndarray
        Input signal.
    full_scale : float
        Peak-to-peak full-scale voltage (e.g. 2.0 V).  Must be > 0.

    Returns
    -------
    ndarray
        Normalised signal (float64).

    Raises
    ------
    ValueError
        If *full_scale* <= 0.

    Examples
    --------
    >>> normalize_fullscale(np.array([0.0, 0.5, 1.0]), 2.0)
    array([0. , 0.5, 1. ])
    """
    if full_scale <= 0:
        raise ValueError(
            f"full_scale must be positive, got {full_scale}."
        )
    arr = np.asarray(data, dtype=np.float64)
    half_scale = full_scale / 2.0
    return arr / half_scale


# ---------------------------------------------------------------------------
#  Cropping
# ---------------------------------------------------------------------------

def crop_data(
    data: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> np.ndarray:
    """Extract a contiguous sub-array from *data*.

    Parameters
    ----------
    data : ndarray
        Input signal (1-D).
    start_idx : int
        First sample index (inclusive).  Clamped to [0, len(data)).
    end_idx : int
        Last sample index (exclusive).  Clamped to [start_idx, len(data)].

    Returns
    -------
    ndarray
        Cropped copy of *data* (float64).

    Raises
    ------
    ValueError
        If *data* is empty or the resulting slice would be empty after
        clamping.

    Examples
    --------
    >>> crop_data(np.arange(10, dtype=float), 2, 5)
    array([2., 3., 4.])
    """
    arr = np.asarray(data, dtype=np.float64)
    n = arr.size
    if n == 0:
        raise ValueError("Cannot crop an empty array.")

    # Clamp indices
    start_idx = int(max(0, min(start_idx, n)))
    end_idx = int(max(start_idx, min(end_idx, n)))

    if start_idx >= end_idx:
        raise ValueError(
            f"Resulting slice is empty (start_idx={start_idx}, "
            f"end_idx={end_idx}, data length={n})."
        )

    return arr[start_idx:end_idx].copy()
