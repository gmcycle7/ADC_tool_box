"""Jitter / timing analysis for periodic signals.

Computes period jitter, cycle-to-cycle jitter, Time Interval Error (TIE),
and jitter histograms from threshold-crossing detection with linear
interpolation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.data_model import AnalysisResult, DataSet


# Minimum number of crossings required for meaningful statistics.
_MIN_CROSSINGS = 10


def analyze_jitter(
    dataset: DataSet,
    threshold: float = 0.0,
    expected_period: float | None = None,
    histogram_bins: int = 50,
    crossing_direction: str = "rising",
) -> AnalysisResult:
    """Analyse jitter / timing of a periodic signal.

    Parameters
    ----------
    dataset : DataSet
        Input waveform expected to be a roughly periodic signal (clock,
        sine, square, etc.).
    threshold : float
        Voltage level at which crossings are detected (default 0.0 V).
    expected_period : float or None
        If provided, used as the nominal period for TIE calculations
        instead of the measured mean period.  Units: seconds.
    histogram_bins : int
        Number of bins for the period jitter histogram.
    crossing_direction : str
        Which crossings to keep: ``"rising"``, ``"falling"``, or
        ``"both"``.  Default is ``"rising"``.

    Returns
    -------
    AnalysisResult
        See *Metrics* and *Plots Data* sections.

    Metrics
    -------
    period_mean : float
        Mean measured period (s).
    period_jitter_rms : float
        RMS period jitter = std(periods) (s).
    period_jitter_pp : float
        Peak-to-peak period jitter = max(periods) - min(periods) (s).
    cc_jitter_rms : float
        Cycle-to-cycle jitter RMS = std(diff(periods)) (s).
    tie_rms : float
        RMS of the Time Interval Error (s).
    tie_pp : float
        Peak-to-peak TIE (s).
    num_crossings : int
        Total number of threshold crossings detected (in the chosen
        direction).
    frequency_estimate : float
        Estimated frequency = 1 / period_mean (Hz).

    Plots Data
    ----------
    crossings : ndarray
        Interpolated crossing times (s).
    periods : ndarray
        Measured periods between consecutive crossings (s).
    cc_jitter : ndarray
        Cycle-to-cycle jitter = diff(periods) (s).
    tie : ndarray
        Time Interval Error for each crossing (s).
    histogram_counts : ndarray
        Histogram counts for the period distribution.
    histogram_edges : ndarray
        Bin edges for the histogram.

    Notes
    -----
    A warning is placed in *description* if fewer than 10 crossings are
    found, as statistics become unreliable.
    """
    data = np.asarray(dataset.data, dtype=np.float64)
    fs = dataset.fs
    t = np.asarray(dataset.time_axis, dtype=np.float64)
    N = data.size

    if N < 2:
        raise ValueError("At least 2 samples are required for jitter analysis.")

    # ------------------------------------------------------------------
    # 1.  Detect threshold crossings with linear interpolation
    # ------------------------------------------------------------------
    crossings = _find_crossings(data, t, threshold, crossing_direction)
    num_crossings = crossings.size

    # ------------------------------------------------------------------
    # Guard: insufficient crossings
    # ------------------------------------------------------------------
    warning = ""
    if num_crossings < 2:
        return _empty_result(
            num_crossings,
            "Fewer than 2 crossings detected; cannot compute jitter metrics.",
            threshold, crossing_direction, histogram_bins,
        )

    if num_crossings < _MIN_CROSSINGS:
        warning = (
            f"WARNING: Only {num_crossings} crossings found (< {_MIN_CROSSINGS}). "
            "Jitter statistics may be unreliable. "
        )

    # ------------------------------------------------------------------
    # 2.  Periods between consecutive crossings
    # ------------------------------------------------------------------
    periods = np.diff(crossings)

    period_mean = float(np.mean(periods))
    period_jitter_rms = float(np.std(periods, ddof=0))
    period_jitter_pp = float(np.ptp(periods))

    # ------------------------------------------------------------------
    # 3.  Cycle-to-cycle jitter
    # ------------------------------------------------------------------
    if periods.size >= 2:
        cc_jitter = np.diff(periods)
        cc_jitter_rms = float(np.std(cc_jitter, ddof=0))
    else:
        cc_jitter = np.array([])
        cc_jitter_rms = 0.0

    # ------------------------------------------------------------------
    # 4.  Time Interval Error (TIE)
    # ------------------------------------------------------------------
    ref_period = expected_period if expected_period is not None else period_mean
    ideal_crossings = crossings[0] + np.arange(num_crossings) * ref_period
    tie = crossings - ideal_crossings

    tie_rms = float(np.std(tie, ddof=0))
    tie_pp = float(np.ptp(tie))

    # ------------------------------------------------------------------
    # 5.  Frequency estimate
    # ------------------------------------------------------------------
    freq_est = 1.0 / period_mean if period_mean > 0 else 0.0

    # ------------------------------------------------------------------
    # 6.  Jitter histogram
    # ------------------------------------------------------------------
    if periods.size > 0:
        hist_counts, hist_edges = np.histogram(periods, bins=histogram_bins)
    else:
        hist_counts = np.array([], dtype=int)
        hist_edges = np.array([])

    # ------------------------------------------------------------------
    # Build result
    # ------------------------------------------------------------------
    desc = (
        f"{warning}"
        f"Jitter analysis: {num_crossings} {crossing_direction} crossings, "
        f"mean period = {period_mean:.6g} s, "
        f"period jitter RMS = {period_jitter_rms:.4g} s."
    )

    return AnalysisResult(
        name="Jitter Analysis",
        description=desc,
        metrics={
            "period_mean": period_mean,
            "period_jitter_rms": period_jitter_rms,
            "period_jitter_pp": period_jitter_pp,
            "cc_jitter_rms": cc_jitter_rms,
            "tie_rms": tie_rms,
            "tie_pp": tie_pp,
            "num_crossings": num_crossings,
            "frequency_estimate": freq_est,
        },
        plots_data={
            "crossings": crossings,
            "periods": periods,
            "cc_jitter": cc_jitter,
            "tie": tie,
            "histogram_counts": hist_counts,
            "histogram_edges": hist_edges,
        },
        settings={
            "threshold": threshold,
            "expected_period": expected_period,
            "crossing_direction": crossing_direction,
            "histogram_bins": histogram_bins,
            "fs": fs,
            "num_samples": N,
        },
        formulas={
            "period_jitter_rms": "period_jitter_rms = std(periods)  [s]",
            "period_jitter_pp": "period_jitter_pp = max(periods) - min(periods)  [s]",
            "cc_jitter_rms": "cc_jitter_rms = std(diff(periods))  [s]",
            "tie": "TIE[n] = crossing[n] - (crossing[0] + n * T_ref)  [s]",
            "tie_rms": "tie_rms = std(TIE)  [s]",
            "tie_pp": "tie_pp = max(TIE) - min(TIE)  [s]",
            "crossing_interpolation":
                "t_cross = t[i] + (threshold - data[i]) / "
                "(data[i+1] - data[i]) * dt",
        },
    )


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _find_crossings(
    data: np.ndarray,
    time: np.ndarray,
    threshold: float,
    direction: str = "rising",
) -> np.ndarray:
    """Find threshold crossings using linear interpolation.

    Parameters
    ----------
    data : ndarray, shape (N,)
        Signal samples.
    time : ndarray, shape (N,)
        Time axis corresponding to *data*.
    threshold : float
        Crossing level.
    direction : str
        ``"rising"``, ``"falling"``, or ``"both"``.

    Returns
    -------
    ndarray
        Interpolated crossing times (seconds), sorted in ascending order.
    """
    shifted = data - threshold
    N = shifted.size

    # Sign changes between consecutive samples
    sign_product = shifted[:-1] * shifted[1:]

    # Indices where a crossing occurs (sign change, including exact zeros)
    cross_indices = np.where(sign_product < 0)[0]

    if cross_indices.size == 0:
        return np.array([], dtype=np.float64)

    # Linear interpolation for sub-sample accuracy
    d0 = shifted[cross_indices]
    d1 = shifted[cross_indices + 1]
    denom = d1 - d0
    # Avoid division by zero (should not happen if sign changed, but be safe)
    safe_denom = np.where(np.abs(denom) > 0, denom, 1.0)
    frac = -d0 / safe_denom  # fractional position between samples
    frac = np.clip(frac, 0.0, 1.0)

    t0 = time[cross_indices]
    t1 = time[cross_indices + 1]
    crossing_times = t0 + frac * (t1 - t0)

    # Filter by direction
    if direction == "rising":
        rising_mask = shifted[cross_indices] < shifted[cross_indices + 1]
        crossing_times = crossing_times[rising_mask]
    elif direction == "falling":
        falling_mask = shifted[cross_indices] > shifted[cross_indices + 1]
        crossing_times = crossing_times[falling_mask]
    elif direction == "both":
        pass  # keep all
    else:
        raise ValueError(
            f"Invalid crossing_direction '{direction}'. "
            "Use 'rising', 'falling', or 'both'."
        )

    return crossing_times


def _empty_result(
    num_crossings: int,
    description: str,
    threshold: float,
    crossing_direction: str,
    histogram_bins: int,
) -> AnalysisResult:
    """Return an AnalysisResult with NaN metrics when data is insufficient."""
    nan = float("nan")
    return AnalysisResult(
        name="Jitter Analysis",
        description=description,
        metrics={
            "period_mean": nan,
            "period_jitter_rms": nan,
            "period_jitter_pp": nan,
            "cc_jitter_rms": nan,
            "tie_rms": nan,
            "tie_pp": nan,
            "num_crossings": num_crossings,
            "frequency_estimate": nan,
        },
        plots_data={
            "crossings": np.array([]),
            "periods": np.array([]),
            "cc_jitter": np.array([]),
            "tie": np.array([]),
            "histogram_counts": np.array([], dtype=int),
            "histogram_edges": np.array([]),
        },
        settings={
            "threshold": threshold,
            "expected_period": None,
            "crossing_direction": crossing_direction,
            "histogram_bins": histogram_bins,
        },
        formulas={
            "period_jitter_rms": "period_jitter_rms = std(periods)  [s]",
            "cc_jitter_rms": "cc_jitter_rms = std(diff(periods))  [s]",
            "tie": "TIE[n] = crossing[n] - (crossing[0] + n * T_ref)  [s]",
        },
    )
