"""Noise analysis for ADC/DAC signals.

Computes RMS noise, peak-to-peak noise, power spectral density (Welch),
integrated noise over a user-specified bandwidth, 1/f corner frequency
detection, and white-noise floor estimation.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy import signal as _sig

from core.data_model import AnalysisResult, DataSet

# np.trapz was removed in NumPy 2.0+; use np.trapezoid when available.
_trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def analyze_noise(
    dataset: DataSet,
    bandwidth_low: Optional[float] = None,
    bandwidth_high: Optional[float] = None,
    nperseg: Optional[int] = None,
    nfft: Optional[int] = None,
    white_noise_upper_frac: float = 0.9,
    white_noise_lower_frac: float = 0.5,
    oneoverf_fit_upper_frac: float = 0.1,
) -> AnalysisResult:
    """Perform a comprehensive noise analysis on *dataset*.

    Parameters
    ----------
    dataset : DataSet
        Input waveform.  For meaningful noise analysis the signal should be
        DC or contain only a slowly-varying component (i.e. the user should
        remove any intended signal beforehand, or capture a grounded-input
        record).
    bandwidth_low : float or None
        Lower edge of the integration band (Hz).  Defaults to the minimum
        frequency bin of the PSD.
    bandwidth_high : float or None
        Upper edge of the integration band (Hz).  Defaults to Nyquist.
    nperseg : int or None
        Segment length for Welch PSD.  Defaults to min(N, 1024).
    nfft : int or None
        FFT length for Welch PSD.  Defaults to *nperseg*.
    white_noise_upper_frac : float
        Upper fraction of Nyquist used to estimate the white-noise floor
        (default 0.9, i.e. the top 90 % of the spectrum).
    white_noise_lower_frac : float
        Lower fraction of Nyquist for the white-noise estimation band
        (default 0.5).
    oneoverf_fit_upper_frac : float
        Fraction of Nyquist up to which the 1/f region is fitted in
        log-log space (default 0.1, i.e. the lowest 10 % of the spectrum).

    Returns
    -------
    AnalysisResult
        See *Metrics* and *Plots Data* sections.

    Metrics
    -------
    rms_noise : float
        Standard deviation of the data after mean removal (V_rms).
    pp_noise : float
        Peak-to-peak noise (V).
    integrated_noise : float
        Square root of the integral of PSD from *bandwidth_low* to
        *bandwidth_high* (V_rms).
    white_noise_floor : float
        Estimated single-sided PSD of the white-noise floor (V^2/Hz).
    noise_density : float
        Noise spectral density = sqrt(white_noise_floor) (V/sqrt(Hz)).
    corner_freq_1f : float
        Estimated 1/f corner frequency (Hz), or NaN if not detectable.
    oneoverf_slope : float
        Slope of the log-log fit in the low-frequency region (ideally
        near -1 for 1/f noise).

    Plots Data
    ----------
    freq_psd : ndarray
        Frequency axis of the PSD (Hz).
    psd_values : ndarray
        One-sided PSD values (V^2/Hz).
    integration_band_low : float
        Actual lower integration frequency used.
    integration_band_high : float
        Actual upper integration frequency used.
    """
    data = np.asarray(dataset.data, dtype=np.float64)
    fs = dataset.fs
    N = data.size

    if N < 4:
        raise ValueError("At least 4 samples are required for noise analysis.")

    # ------------------------------------------------------------------
    # 1.  Time-domain noise statistics
    # ------------------------------------------------------------------
    data_ac = data - np.mean(data)
    rms_noise = float(np.std(data_ac, ddof=0))
    pp_noise = float(np.ptp(data_ac))

    # ------------------------------------------------------------------
    # 2.  PSD via Welch method
    # ------------------------------------------------------------------
    if nperseg is None:
        nperseg = min(N, 1024)
    # Ensure nperseg does not exceed data length
    nperseg = min(nperseg, N)
    if nfft is None:
        nfft = nperseg

    freq_psd, psd_values = _sig.welch(
        data_ac,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        nfft=nfft,
        noverlap=nperseg // 2,
        scaling="density",      # V^2/Hz
        detrend="constant",
        return_onesided=True,
    )

    # ------------------------------------------------------------------
    # 3.  Integrated noise over specified bandwidth
    # ------------------------------------------------------------------
    nyquist = fs / 2.0
    f_low = bandwidth_low if bandwidth_low is not None else float(freq_psd[1])
    f_high = bandwidth_high if bandwidth_high is not None else nyquist

    # Clamp to valid range
    f_low = max(f_low, float(freq_psd[0]))
    f_high = min(f_high, float(freq_psd[-1]))

    band_mask = (freq_psd >= f_low) & (freq_psd <= f_high)
    if np.any(band_mask):
        # Trapezoidal integration of PSD over the band
        integrated_power = float(_trapezoid(psd_values[band_mask],
                                            freq_psd[band_mask]))
        integrated_noise = float(np.sqrt(max(integrated_power, 0.0)))
    else:
        integrated_noise = 0.0

    # ------------------------------------------------------------------
    # 4.  White-noise floor estimate
    # ------------------------------------------------------------------
    white_lo = white_noise_lower_frac * nyquist
    white_hi = white_noise_upper_frac * nyquist
    white_mask = (freq_psd >= white_lo) & (freq_psd <= white_hi)

    if np.sum(white_mask) > 2:
        white_noise_floor = float(np.median(psd_values[white_mask]))
    else:
        white_noise_floor = float(np.median(psd_values[psd_values > 0])) \
            if np.any(psd_values > 0) else 0.0

    noise_density = float(np.sqrt(max(white_noise_floor, 0.0)))

    # ------------------------------------------------------------------
    # 5.  1/f corner frequency detection
    # ------------------------------------------------------------------
    corner_freq_1f, oneoverf_slope = _detect_1f_corner(
        freq_psd, psd_values, nyquist, white_noise_floor,
        fit_upper_frac=oneoverf_fit_upper_frac,
    )

    # ------------------------------------------------------------------
    # Build result
    # ------------------------------------------------------------------
    return AnalysisResult(
        name="Noise Analysis",
        description=(
            f"Noise characterisation: RMS={rms_noise:.4g} V, "
            f"1/f corner={corner_freq_1f:.4g} Hz, "
            f"density={noise_density:.4g} V/sqrt(Hz)."
        ),
        metrics={
            "rms_noise": rms_noise,
            "pp_noise": pp_noise,
            "integrated_noise": integrated_noise,
            "white_noise_floor": white_noise_floor,
            "noise_density": noise_density,
            "corner_freq_1f": corner_freq_1f,
            "oneoverf_slope": oneoverf_slope,
        },
        plots_data={
            "freq_psd": freq_psd,
            "psd_values": psd_values,
            "integration_band_low": f_low,
            "integration_band_high": f_high,
        },
        settings={
            "fs": fs,
            "nperseg": nperseg,
            "nfft": nfft,
            "bandwidth_low": f_low,
            "bandwidth_high": f_high,
            "white_noise_lower_frac": white_noise_lower_frac,
            "white_noise_upper_frac": white_noise_upper_frac,
            "oneoverf_fit_upper_frac": oneoverf_fit_upper_frac,
        },
        formulas={
            "rms_noise": "RMS_noise = std(data - mean(data))",
            "pp_noise": "PP_noise = max(data) - min(data)  (after mean removal)",
            "integrated_noise": "integrated_noise = sqrt( integral of PSD df "
                                "from f_low to f_high )  [V_rms]",
            "white_noise_floor": "Median of PSD in the upper frequency band  [V^2/Hz]",
            "noise_density": "noise_density = sqrt(white_noise_floor)  [V/sqrt(Hz)]",
            "corner_freq_1f": "Frequency where 1/f fit line intersects white-noise floor "
                              "[Hz]",
            "oneoverf_slope": "Slope of log10(PSD) vs log10(f) in the low-frequency "
                              "region (ideal 1/f: slope = -1)",
        },
    )


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _detect_1f_corner(
    freq: np.ndarray,
    psd: np.ndarray,
    nyquist: float,
    white_floor: float,
    fit_upper_frac: float = 0.1,
) -> tuple[float, float]:
    """Estimate the 1/f corner frequency from a PSD.

    The algorithm:
    1. Select the low-frequency region (up to *fit_upper_frac* of Nyquist).
    2. Fit log10(PSD) = a * log10(f) + b using least squares.
    3. The 1/f corner is where this fit line equals the white-noise floor:
       a * log10(f_corner) + b = log10(white_floor)
       => f_corner = 10 ** ((log10(white_floor) - b) / a)

    Parameters
    ----------
    freq : ndarray
        Frequency axis (Hz) from Welch PSD.
    psd : ndarray
        One-sided PSD values (V^2/Hz).
    nyquist : float
        Nyquist frequency (Hz).
    white_floor : float
        Estimated white-noise floor PSD level (V^2/Hz).
    fit_upper_frac : float
        Fraction of Nyquist that defines the upper limit of the fitting
        region.

    Returns
    -------
    corner_freq : float
        Estimated 1/f corner frequency in Hz, or NaN if the fit fails.
    slope : float
        Fitted slope in log-log space, or NaN if the fit fails.
    """
    f_upper = fit_upper_frac * nyquist

    # Exclude DC bin (freq == 0) and restrict to low-freq region
    mask = (freq > 0) & (freq <= f_upper) & (psd > 0)
    if np.sum(mask) < 3:
        return float("nan"), float("nan")

    log_f = np.log10(freq[mask])
    log_psd = np.log10(psd[mask])

    # Least-squares linear fit in log-log space
    try:
        coeffs = np.polyfit(log_f, log_psd, 1)
    except (np.linalg.LinAlgError, ValueError):
        return float("nan"), float("nan")

    slope = float(coeffs[0])
    intercept = float(coeffs[1])

    # Corner frequency: where the fit line meets the white-noise floor
    if white_floor <= 0 or slope == 0:
        return float("nan"), slope

    log_floor = np.log10(white_floor)
    log_f_corner = (log_floor - intercept) / slope
    corner_freq = 10.0 ** log_f_corner

    # Sanity check: corner frequency should be positive and below Nyquist
    if corner_freq <= 0 or corner_freq > nyquist:
        corner_freq = float("nan")

    return float(corner_freq), slope
