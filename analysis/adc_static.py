"""ADC static linearity analysis for the ADC/DAC Analysis Toolbox.

Computes Differential Non-Linearity (DNL), Integral Non-Linearity (INL),
offset error, gain error, and missing-code detection from ADC output codes.

Two input types are supported:

* **Ramp** -- codes captured while a linear ramp is applied to the ADC input.
* **Sine-wave histogram (code-density test)** -- codes captured while a
  full-scale sine wave is applied, following IEEE Std 1241.

Both the *endpoint* and *best-fit* INL methods are implemented.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from scipy.optimize import least_squares

from core.data_model import AnalysisResult


# ---------------------------------------------------------------------------
#  Public API -- full static analysis
# ---------------------------------------------------------------------------

def analyze_adc_static(
    codes: np.ndarray,
    nbits: int = 12,
    method: str = "endpoint",
    input_type: str = "ramp",
    sine_amplitude_codes: Optional[float] = None,
) -> AnalysisResult:
    """Analyse ADC static linearity from a set of output codes.

    Parameters
    ----------
    codes : np.ndarray
        1-D array of ADC output codes (integers in ``[0, 2^nbits - 1]``).
        For a ramp test, the codes should come from applying a slow
        monotonic ramp that exercises all codes.  For a sine histogram
        (code-density) test, the codes come from a full-scale sine wave.
    nbits : int, optional
        ADC resolution in bits (default 12).
    method : str, optional
        INL computation method: ``"endpoint"`` (default) or ``"bestfit"``.
    input_type : str, optional
        ``"ramp"`` (default) or ``"sine"`` (code-density / histogram test).
    sine_amplitude_codes : float, optional
        Peak amplitude of the sine wave in code units.  Used only when
        ``input_type="sine"``.  If *None*, it is estimated from the data
        as ``(max_code - min_code) / 2``.

    Returns
    -------
    AnalysisResult
        ``metrics``: max/min DNL & INL, offset error, gain error, missing
        codes count and list.
        ``plots_data``: code axis, DNL, INL, histogram, transition levels.
        ``formulas``: textual explanation of each metric.
        ``settings``: parameters used.

    Raises
    ------
    ValueError
        For invalid *method* or *input_type*.
    """
    codes = np.asarray(codes, dtype=np.int64).ravel()
    num_codes = 2 ** nbits
    total_samples = len(codes)

    if method not in ("endpoint", "bestfit"):
        raise ValueError(f"Unknown method '{method}'; use 'endpoint' or 'bestfit'.")
    if input_type not in ("ramp", "sine"):
        raise ValueError(f"Unknown input_type '{input_type}'; use 'ramp' or 'sine'.")

    # -----------------------------------------------------------------------
    #  Step 1 -- Build histogram
    # -----------------------------------------------------------------------
    histogram = np.bincount(codes, minlength=num_codes)[:num_codes].astype(np.float64)

    # -----------------------------------------------------------------------
    #  Step 2 -- Compute DNL
    # -----------------------------------------------------------------------
    if input_type == "ramp":
        dnl = _dnl_ramp(histogram, num_codes, total_samples)
    else:
        dnl = _dnl_sine(histogram, num_codes, total_samples,
                        sine_amplitude_codes, codes)

    # -----------------------------------------------------------------------
    #  Step 3 -- Compute transition levels and INL
    # -----------------------------------------------------------------------
    #   Transition level T[k] is the input value at which the ADC output
    #   changes from code (k-1) to code k.  For a ramp, the cumulative
    #   histogram gives the transition levels directly (in normalised
    #   units of LSBs).
    #
    #   transition[k] = cumsum(histogram)[k-1] * (num_codes / total_samples)
    #
    #   The ideal transition for code k is simply k (in LSB units).
    transition_levels = np.cumsum(histogram) * (num_codes / total_samples)
    # transition_levels[k] corresponds to the transition FROM code k TO k+1
    # i.e. T[k+1] in textbook notation.  We keep this array 0-indexed.

    code_axis = np.arange(num_codes)
    ideal_transitions = code_axis.astype(np.float64)

    if method == "endpoint":
        inl = _inl_endpoint(dnl)
    else:
        inl = _inl_bestfit(transition_levels, num_codes)

    # -----------------------------------------------------------------------
    #  Step 4 -- Offset and gain error
    # -----------------------------------------------------------------------
    #   Offset error: deviation of the first transition from the ideal (0.5 LSB).
    #   The first code that has non-zero count marks the low end.
    #   Gain error: deviation of the last transition from the ideal.
    first_code = int(np.argmax(histogram > 0))
    last_code = num_codes - 1 - int(np.argmax(histogram[::-1] > 0))

    # Ideal first transition at code 1 = 0.5 LSB from zero
    # Actual first transition is at transition_levels[first_code]
    offset_error = float(transition_levels[first_code] - (first_code + 0.5))

    # Gain error: deviation of the last transition from ideal
    # Ideal last transition at code (num_codes-1) = (num_codes - 1.5) LSB
    if last_code > first_code and last_code < num_codes:
        ideal_last = last_code - 0.5
        actual_last = transition_levels[last_code - 1] if last_code > 0 else 0.0
        gain_error = float(actual_last - ideal_last)
    else:
        gain_error = 0.0

    # -----------------------------------------------------------------------
    #  Step 5 -- Missing codes
    # -----------------------------------------------------------------------
    #   A code is "missing" when its histogram count is 0, equivalently
    #   when DNL < -0.9 LSB (the code's bin has essentially vanished).
    missing_mask = (histogram == 0)
    # Exclude first and last codes which might legitimately be zero
    # in a properly driven test
    inner_missing = missing_mask.copy()
    inner_missing[0] = False
    inner_missing[-1] = False
    missing_codes_list = list(np.where(inner_missing)[0])
    missing_codes_count = len(missing_codes_list)

    # Also flag codes with DNL < -0.9
    severe_dnl_mask = dnl < -0.9
    severe_dnl_codes = list(np.where(severe_dnl_mask)[0])

    # -----------------------------------------------------------------------
    #  Step 6 -- Summary statistics
    # -----------------------------------------------------------------------
    # Trim first and last code from DNL/INL stats (often anomalous)
    dnl_inner = dnl[1:-1] if num_codes > 2 else dnl
    inl_inner = inl[1:-1] if num_codes > 2 else inl

    max_dnl = float(np.max(dnl_inner))
    min_dnl = float(np.min(dnl_inner))
    max_inl = float(np.max(inl_inner))
    min_inl = float(np.min(inl_inner))

    # -----------------------------------------------------------------------
    #  Assemble result
    # -----------------------------------------------------------------------
    metrics = {
        "max_dnl": max_dnl,
        "min_dnl": min_dnl,
        "max_inl": max_inl,
        "min_inl": min_inl,
        "offset_error": offset_error,
        "gain_error": gain_error,
        "missing_codes_count": missing_codes_count,
        "missing_codes_list": missing_codes_list,
        "severe_dnl_codes": severe_dnl_codes,
        "total_samples": total_samples,
        "num_codes": num_codes,
        "nbits": nbits,
        "method": method,
        "input_type": input_type,
    }

    plots_data = {
        "code_axis": code_axis,
        "dnl": dnl.copy(),
        "inl": inl.copy(),
        "histogram": histogram.copy(),
        "transition_levels": transition_levels.copy(),
    }

    formulas = {
        "DNL_ramp": (
            "DNL[k] = (H[k] / H_ideal) - 1  [LSB]\n"
            "where H_ideal = total_samples / num_codes"
        ),
        "DNL_sine": (
            "DNL[k] = H[k] / H_expected[k] - 1  [LSB]\n"
            "where H_expected[k] = (N/pi) * "
            "(arcsin((k+1 - midscale)/A) - arcsin((k - midscale)/A))"
        ),
        "INL_endpoint": (
            "INL[k] = cumsum(DNL[0..k])  [LSB]\n"
            "Endpoint method: straight line from first to last transition"
        ),
        "INL_bestfit": (
            "INL[k] = T_actual[k] - T_bestfit[k]  [LSB]\n"
            "Best-fit method: least-squares line through transition levels"
        ),
        "offset_error": (
            "Offset error = T_actual[first] - T_ideal[first]  [LSB]\n"
            "Deviation of the first code transition from the ideal"
        ),
        "gain_error": (
            "Gain error = T_actual[last] - T_ideal[last]  [LSB]\n"
            "Deviation of the last code transition from the ideal"
        ),
        "missing_codes": (
            "A code is missing when H[k] == 0 (or equivalently DNL[k] < -0.9 LSB)"
        ),
    }

    settings = {
        "nbits": nbits,
        "method": method,
        "input_type": input_type,
        "total_samples": total_samples,
        "num_codes": num_codes,
        "sine_amplitude_codes": sine_amplitude_codes,
    }

    description = (
        f"ADC static analysis ({method}, {input_type}): "
        f"DNL [{min_dnl:+.3f}, {max_dnl:+.3f}] LSB, "
        f"INL [{min_inl:+.3f}, {max_inl:+.3f}] LSB, "
        f"{missing_codes_count} missing codes"
    )

    return AnalysisResult(
        name="ADC Static Analysis",
        metrics=metrics,
        plots_data=plots_data,
        description=description,
        settings=settings,
        formulas=formulas,
    )


# ---------------------------------------------------------------------------
#  Public API -- histogram-only analysis
# ---------------------------------------------------------------------------

def analyze_adc_histogram(
    codes: np.ndarray,
    nbits: int,
    input_type: str = "ramp",
    sine_amplitude_codes: Optional[float] = None,
) -> AnalysisResult:
    """Build and analyse the code histogram without the full static suite.

    This is a lighter-weight alternative to :func:`analyze_adc_static` that
    focuses on the histogram shape, missing codes, and basic DNL.

    Parameters
    ----------
    codes : np.ndarray
        1-D array of ADC output codes.
    nbits : int
        ADC resolution in bits.
    input_type : str, optional
        ``"ramp"`` or ``"sine"`` (default ``"ramp"``).
    sine_amplitude_codes : float, optional
        Sine-wave peak amplitude in code units (for ``input_type="sine"``).

    Returns
    -------
    AnalysisResult
        Histogram counts, expected counts, DNL, missing codes.
    """
    codes = np.asarray(codes, dtype=np.int64).ravel()
    num_codes = 2 ** nbits
    total_samples = len(codes)

    histogram = np.bincount(codes, minlength=num_codes)[:num_codes].astype(np.float64)
    code_axis = np.arange(num_codes)

    # Expected histogram
    if input_type == "sine":
        expected = _expected_sine_histogram(
            num_codes, total_samples, sine_amplitude_codes, codes,
        )
    else:
        ideal_count = total_samples / num_codes
        expected = np.full(num_codes, ideal_count, dtype=np.float64)

    # DNL
    with np.errstate(divide="ignore", invalid="ignore"):
        dnl = np.where(expected > 0, histogram / expected - 1.0, 0.0)

    # Missing codes (inner codes only)
    missing_mask = histogram[1:-1] == 0
    missing_codes_list = list(np.where(missing_mask)[0] + 1)
    missing_codes_count = len(missing_codes_list)

    # Min/max code seen
    codes_present = np.where(histogram > 0)[0]
    min_code = int(codes_present[0]) if len(codes_present) > 0 else 0
    max_code = int(codes_present[-1]) if len(codes_present) > 0 else num_codes - 1

    metrics = {
        "total_samples": total_samples,
        "num_codes": num_codes,
        "codes_used": int(np.count_nonzero(histogram)),
        "min_code": min_code,
        "max_code": max_code,
        "missing_codes_count": missing_codes_count,
        "missing_codes_list": missing_codes_list,
        "max_dnl": float(np.max(dnl[1:-1])) if num_codes > 2 else 0.0,
        "min_dnl": float(np.min(dnl[1:-1])) if num_codes > 2 else 0.0,
        "mean_count": float(np.mean(histogram)),
        "std_count": float(np.std(histogram)),
    }

    plots_data = {
        "code_axis": code_axis,
        "histogram": histogram.copy(),
        "expected_histogram": expected.copy(),
        "dnl": dnl.copy(),
    }

    formulas = {
        "DNL_ramp": "DNL[k] = H[k] / H_ideal - 1,  H_ideal = N / num_codes  [LSB]",
        "DNL_sine": (
            "DNL[k] = H[k] / H_expected[k] - 1  [LSB]\n"
            "H_expected from arcsine PDF of sine wave"
        ),
        "missing_codes": "Code k is missing when H[k] == 0",
    }

    settings = {
        "nbits": nbits,
        "input_type": input_type,
        "total_samples": total_samples,
        "num_codes": num_codes,
        "sine_amplitude_codes": sine_amplitude_codes,
    }

    description = (
        f"ADC histogram analysis ({input_type}): "
        f"{int(np.count_nonzero(histogram))}/{num_codes} codes used, "
        f"{missing_codes_count} missing"
    )

    return AnalysisResult(
        name="ADC Histogram Analysis",
        metrics=metrics,
        plots_data=plots_data,
        description=description,
        settings=settings,
        formulas=formulas,
    )


# ---------------------------------------------------------------------------
#  Internal helpers -- DNL computation
# ---------------------------------------------------------------------------

def _dnl_ramp(
    histogram: np.ndarray,
    num_codes: int,
    total_samples: int,
) -> np.ndarray:
    """Compute DNL for a ramp-input test.

    For a perfect ramp that uniformly exercises all codes, the ideal
    histogram count per code is:

        H_ideal = total_samples / num_codes

    The DNL for code *k* is:

        DNL[k] = H[k] / H_ideal - 1     [LSB]

    A perfect ADC yields DNL = 0 everywhere.
    """
    ideal_count = total_samples / num_codes
    if ideal_count == 0:
        return np.zeros(num_codes, dtype=np.float64)
    return histogram / ideal_count - 1.0


def _dnl_sine(
    histogram: np.ndarray,
    num_codes: int,
    total_samples: int,
    sine_amplitude_codes: Optional[float],
    codes: np.ndarray,
) -> np.ndarray:
    """Compute DNL for a sine-wave histogram (code-density) test.

    The probability that a sine wave produces output code *k* is derived
    from the arcsine distribution.
    """
    expected = _expected_sine_histogram(
        num_codes, total_samples, sine_amplitude_codes, codes,
    )
    dnl = np.zeros(num_codes, dtype=np.float64)
    valid = expected > 0
    dnl[valid] = histogram[valid] / expected[valid] - 1.0
    return dnl


def _expected_sine_histogram(
    num_codes: int,
    total_samples: int,
    sine_amplitude_codes: Optional[float],
    codes: np.ndarray,
) -> np.ndarray:
    """Compute the ideal (expected) histogram for a sine-wave input.

    The PDF of a sine wave ``A sin(wt)`` mapped to code space is:

        p(V) = 1 / (pi * sqrt(A^2 - V^2))

    where V is measured from the midscale point.  Integrating over the
    bin boundaries for code *k* gives the expected count:

        H_expected[k] = (N / pi) *
            (arcsin((k + 1 - midscale) / A) - arcsin((k - midscale) / A))

    Parameters
    ----------
    num_codes : int
        Total number of codes (2^nbits).
    total_samples : int
        Number of samples collected.
    sine_amplitude_codes : float or None
        Peak amplitude in code units.  If None, estimated from the data.
    codes : np.ndarray
        Raw code array (used to estimate amplitude if needed).

    Returns
    -------
    np.ndarray
        Expected count per code, shape ``(num_codes,)``.
    """
    midscale = num_codes / 2.0

    if sine_amplitude_codes is None or sine_amplitude_codes <= 0:
        # Estimate amplitude from the data range
        code_min = float(np.min(codes))
        code_max = float(np.max(codes))
        sine_amplitude_codes = (code_max - code_min) / 2.0
        if sine_amplitude_codes <= 0:
            sine_amplitude_codes = midscale  # fallback

    A = float(sine_amplitude_codes)
    expected = np.zeros(num_codes, dtype=np.float64)

    for k in range(num_codes):
        v_low = (k - midscale) / A
        v_high = (k + 1 - midscale) / A

        # Clip to [-1, 1] for arcsin domain
        v_low = np.clip(v_low, -1.0, 1.0)
        v_high = np.clip(v_high, -1.0, 1.0)

        expected[k] = (total_samples / np.pi) * (
            np.arcsin(v_high) - np.arcsin(v_low)
        )

    return expected


# ---------------------------------------------------------------------------
#  Internal helpers -- INL computation
# ---------------------------------------------------------------------------

def _inl_endpoint(dnl: np.ndarray) -> np.ndarray:
    """Compute INL using the *endpoint* method.

    The endpoint method defines INL as the cumulative sum of DNL, then
    removes the linear trend defined by the first and last code so that
    INL[first] = INL[last] = 0.

        INL_raw[k] = sum(DNL[0..k])
        line        = straight line from INL_raw[0] to INL_raw[-1]
        INL[k]      = INL_raw[k] - line[k]

    This is equivalent to drawing a straight line between the actual
    first and last transition levels and measuring the deviation from
    that line.
    """
    inl_raw = np.cumsum(dnl)

    # Remove endpoint-to-endpoint linear trend
    N = len(inl_raw)
    if N < 2:
        return inl_raw

    slope = (inl_raw[-1] - inl_raw[0]) / (N - 1)
    line = inl_raw[0] + slope * np.arange(N)
    return inl_raw - line


def _inl_bestfit(
    transition_levels: np.ndarray,
    num_codes: int,
) -> np.ndarray:
    """Compute INL using the *best-fit* (least-squares) method.

    A straight line is fitted to the actual transition levels via ordinary
    least squares, and the INL is the residual.

        T_bestfit[k] = a + b * k      (fitted by OLS)
        INL[k]       = T_actual[k] - T_bestfit[k]
    """
    k = np.arange(num_codes, dtype=np.float64)
    T = transition_levels

    # Ordinary least squares:  T = a + b*k
    # Using numpy polyfit (degree 1)
    coeffs = np.polyfit(k, T, 1)  # [slope, intercept]
    bestfit_line = np.polyval(coeffs, k)
    return T - bestfit_line
