"""Time-domain analysis for the ADC/DAC Analysis Toolbox.

Computes waveform statistics, zero-crossing metrics, slew rate, clipping
detection, histogram data, and settling-time estimation from raw sample data.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from core.data_model import DataSet, AnalysisResult


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def analyze_time_domain(
    dataset: DataSet,
    start_idx: Optional[int] = None,
    end_idx: Optional[int] = None,
    remove_dc: bool = False,
    clipping_threshold: float = 0.99,
    settling_percent: float = 2.0,
    histogram_bins: int = 256,
) -> AnalysisResult:
    """Perform a comprehensive time-domain analysis on *dataset*.

    Parameters
    ----------
    dataset : DataSet
        Input data with metadata (fs, nbits, full_scale, etc.).
    start_idx : int, optional
        First sample index to include.  ``None`` means 0.
    end_idx : int, optional
        One-past-last sample index.  ``None`` means ``len(data)``.
    remove_dc : bool, optional
        If *True*, subtract the mean from *data* before analysis.
    clipping_threshold : float, optional
        Fraction of +-full_scale/2 above which a sample is considered
        clipped (default 0.99, i.e. 99 % of half-scale).
    settling_percent : float, optional
        Percentage of the final value used as the settling-band width
        (default 2 %).
    histogram_bins : int, optional
        Number of bins for the amplitude histogram (default 256).

    Returns
    -------
    AnalysisResult
        Contains ``metrics``, ``plots_data``, ``formulas``, ``settings``,
        and ``description`` fields.

    Notes
    -----
    All formulas are standard DSP textbook definitions.  The *crest factor*
    is the ratio of the peak absolute value to the RMS value.  The *slew
    rate* is estimated via a first-order finite difference (dt = 1/fs).
    """

    # -- slice the data -----------------------------------------------------
    data = np.asarray(dataset.data, dtype=np.float64)
    if start_idx is None:
        start_idx = 0
    if end_idx is None:
        end_idx = len(data)
    data = data[start_idx:end_idx]
    time_axis = dataset.time_axis[start_idx:end_idx]
    N = len(data)

    if N == 0:
        return AnalysisResult(
            name="Time-Domain Analysis",
            description="Empty data slice -- no analysis performed.",
        )

    if remove_dc:
        data = data - np.mean(data)

    fs = dataset.fs
    half_scale = dataset.full_scale / 2.0

    # -----------------------------------------------------------------------
    #  Basic statistics
    # -----------------------------------------------------------------------
    data_max = float(np.max(data))
    data_min = float(np.min(data))
    data_mean = float(np.mean(data))
    data_std = float(np.std(data, ddof=0))
    peak_to_peak = data_max - data_min

    # RMS (includes DC component unless *remove_dc* was set)
    rms = float(np.sqrt(np.mean(data ** 2)))

    # Crest factor = peak / RMS
    peak_abs = max(abs(data_max), abs(data_min))
    crest_factor = peak_abs / rms if rms > 0 else float("inf")

    # -----------------------------------------------------------------------
    #  Zero-crossing detection
    # -----------------------------------------------------------------------
    zero_crossings = _count_zero_crossings(data)
    zero_crossing_rate = zero_crossings / (N / fs) if N > 1 else 0.0

    # -----------------------------------------------------------------------
    #  Slew rate  (max |d(data)/dt|)
    # -----------------------------------------------------------------------
    if N >= 2:
        diff = np.diff(data)           # voltage difference per sample
        dt = 1.0 / fs
        slew = np.abs(diff) / dt       # V/s
        slew_rate_max = float(np.max(slew))
        slew_rate_mean = float(np.mean(slew))
    else:
        slew_rate_max = 0.0
        slew_rate_mean = 0.0

    # -----------------------------------------------------------------------
    #  Clipping detection
    # -----------------------------------------------------------------------
    clip_limit = clipping_threshold * half_scale
    clipped_high = int(np.count_nonzero(data >= clip_limit))
    clipped_low = int(np.count_nonzero(data <= -clip_limit))
    clipped_total = clipped_high + clipped_low
    is_clipping = clipped_total > 0

    # -----------------------------------------------------------------------
    #  Histogram
    # -----------------------------------------------------------------------
    counts, bin_edges = np.histogram(data, bins=histogram_bins)

    # -----------------------------------------------------------------------
    #  Settling time estimation
    # -----------------------------------------------------------------------
    settling_info = _estimate_settling(data, time_axis, settling_percent)

    # -----------------------------------------------------------------------
    #  Assemble result
    # -----------------------------------------------------------------------
    metrics = {
        "max": data_max,
        "min": data_min,
        "mean": data_mean,
        "rms": rms,
        "peak_to_peak": peak_to_peak,
        "std": data_std,
        "crest_factor": crest_factor,
        "crest_factor_dB": float(20.0 * np.log10(crest_factor)) if crest_factor > 0 and np.isfinite(crest_factor) else float("-inf"),
        "zero_crossing_count": zero_crossings,
        "zero_crossing_rate": zero_crossing_rate,
        "slew_rate_max": slew_rate_max,
        "slew_rate_mean": slew_rate_mean,
        "clipping_detected": is_clipping,
        "clipped_samples_high": clipped_high,
        "clipped_samples_low": clipped_low,
        "clipped_samples_total": clipped_total,
        "clipping_ratio": clipped_total / N,
        "settling_time": settling_info["settling_time"],
        "settling_index": settling_info["settling_index"],
        "final_value": settling_info["final_value"],
        "num_samples": N,
        "duration": N / fs,
    }

    plots_data = {
        "waveform": (time_axis.copy(), data.copy()),
        "histogram": (bin_edges.copy(), counts.copy()),
    }

    formulas = {
        "rms": "RMS = sqrt( (1/N) * sum(x[n]^2) )",
        "crest_factor": "Crest Factor = peak(|x|) / RMS(x)",
        "crest_factor_dB": "Crest Factor [dB] = 20 * log10(Crest Factor)",
        "zero_crossing_rate": "ZCR = (number of zero crossings) / duration [crossings/s]",
        "slew_rate_max": "Slew Rate Max = max(|diff(x)| / dt)  [V/s or LSB/s]",
        "peak_to_peak": "Vpp = max(x) - min(x)",
        "std": "sigma = sqrt( (1/N) * sum((x[n] - mean)^2) )",
        "clipping_ratio": "Clip ratio = (clipped samples) / N",
        "settling_time": (
            f"Time for the signal to settle within +/-{settling_percent}% "
            "of its final value (estimated from the last 10% of the record)"
        ),
    }

    settings = {
        "start_idx": start_idx,
        "end_idx": end_idx,
        "remove_dc": remove_dc,
        "clipping_threshold": clipping_threshold,
        "settling_percent": settling_percent,
        "histogram_bins": histogram_bins,
        "fs": fs,
        "nbits": dataset.nbits,
        "full_scale": dataset.full_scale,
    }

    description = (
        f"Time-domain analysis of {N} samples "
        f"(RMS={rms:.4g}, Vpp={peak_to_peak:.4g}, "
        f"ZC={zero_crossings})"
    )

    return AnalysisResult(
        name="Time-Domain Analysis",
        metrics=metrics,
        plots_data=plots_data,
        description=description,
        settings=settings,
        formulas=formulas,
    )


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _count_zero_crossings(data: np.ndarray) -> int:
    """Count the number of zero crossings in *data*.

    A zero crossing occurs between samples ``data[n]`` and ``data[n+1]``
    when their signs differ.  Samples exactly equal to zero are treated as
    positive.
    """
    if len(data) < 2:
        return 0
    signs = np.sign(data)
    # Treat exact zeros as positive so that 0 -> pos is not a crossing
    signs[signs == 0] = 1
    crossings = np.diff(signs)
    return int(np.count_nonzero(crossings))


def _estimate_settling(
    data: np.ndarray,
    time_axis: np.ndarray,
    percent: float,
) -> dict:
    """Rough settling-time estimation.

    The *final value* is taken as the mean of the last 10 % of the record.
    The settling time is the time at which the signal first enters (and
    stays within) a band of ``+/- percent/100 * |final_value|`` around the
    final value.

    Parameters
    ----------
    data : np.ndarray
        Sample values.
    time_axis : np.ndarray
        Corresponding time stamps.
    percent : float
        Settling band half-width as a percentage of the final value.

    Returns
    -------
    dict
        Keys: ``settling_time``, ``settling_index``, ``final_value``.
        If settling is never reached, ``settling_time`` is ``None``.
    """
    N = len(data)
    if N == 0:
        return {"settling_time": None, "settling_index": None, "final_value": None}

    # Estimate the final (steady-state) value from the tail of the record
    tail_length = max(1, N // 10)
    final_value = float(np.mean(data[-tail_length:]))

    # Band half-width
    if final_value == 0.0:
        # Use absolute threshold based on data range
        band = (percent / 100.0) * float(np.ptp(data)) if np.ptp(data) > 0 else 0.0
    else:
        band = (percent / 100.0) * abs(final_value)

    if band == 0.0:
        # Signal is constant
        return {
            "settling_time": float(time_axis[0]) if N > 0 else None,
            "settling_index": 0,
            "final_value": final_value,
        }

    # Walk backwards from the end to find the last sample outside the band
    within = np.abs(data - final_value) <= band
    # We want the first index from which *all* subsequent samples are within
    # the band.  Equivalently, find the last index that is *outside* the band
    # and add one.
    outside_indices = np.where(~within)[0]
    if len(outside_indices) == 0:
        # Signal is always within the band
        settling_index = 0
    else:
        settling_index = int(outside_indices[-1]) + 1
        if settling_index >= N:
            # Never settled
            return {
                "settling_time": None,
                "settling_index": None,
                "final_value": final_value,
            }

    settling_time = float(time_axis[settling_index]) - float(time_axis[0])

    return {
        "settling_time": settling_time,
        "settling_index": settling_index,
        "final_value": final_value,
    }
