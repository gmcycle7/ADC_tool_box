"""FFT-based spectral analysis for the ADC/DAC Analysis Toolbox.

This is the core spectral-analysis module.  It computes the single-sided
amplitude spectrum of a sampled waveform and derives the standard ADC /
DAC dynamic-performance metrics: **SNR**, **THD**, **SINAD** (SNDR),
**SFDR**, **ENOB**, and the noise floor.

The implementation follows the methodology described in IEEE Std 1241 and
IEEE Std 1057, with careful attention to:

* Correct FFT normalisation (1/N scaling, single-sided doubling).
* Coherent-gain correction for the applied window function.
* Multi-bin energy summation around spectral peaks.
* Proper handling of aliased harmonics.

All power quantities are computed in *linear* domain and converted to dB
only at the reporting stage.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from numpy.fft import fft

from core.data_model import DataSet, AnalysisResult
from utils.helpers import (
    get_window,
    coherent_gain,
    noise_bandwidth,
    power_to_db,
    linear_to_db,
    find_nearest_index,
)


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def analyze_fft(
    dataset: DataSet,
    window_type: Optional[str] = None,
    num_harmonics: int = 7,
    exclude_dc_bins: int = 5,
    tone_freq: Optional[float] = None,
    search_range: Optional[Tuple[float, float]] = None,
    num_peak_bins: int = 7,
) -> AnalysisResult:
    """Compute the FFT of *dataset* and derive dynamic-performance metrics.

    Parameters
    ----------
    dataset : DataSet
        Input waveform.  Must carry at least ``.data`` and ``.fs``.
    window_type : str, optional
        Window function name (e.g. ``"hann"``, ``"blackmanharris"``).
        If *None*, falls back to ``dataset.window_type``.
    num_harmonics : int, optional
        Number of harmonics to consider (2nd through *num_harmonics*-th).
        Default is 7 (i.e. analyse H2 .. H7).
    exclude_dc_bins : int, optional
        Number of bins around DC (index 0) to exclude from all searches
        and from noise-power integration (default 5).
    tone_freq : float, optional
        Expected fundamental frequency in Hz.  If given, the fundamental
        is located near this frequency instead of searching for the global
        maximum.  Falls back to ``dataset.tone_freq`` when *None* and
        ``dataset.tone_freq > 0``.
    search_range : tuple of (float, float), optional
        ``(f_low, f_high)`` in Hz.  When set, restrict the fundamental
        search to this frequency band.
    num_peak_bins : int, optional
        Number of bins summed around each spectral peak for accurate
        power estimation.  Must be odd; default is 7.  Typical values
        are 3 or 7 depending on the window's main-lobe width.

    Returns
    -------
    AnalysisResult
        ``metrics``:  SNR, THD, SINAD, SFDR, ENOB, noise_floor, etc.
        ``plots_data``: frequency axis, dBFS spectrum, peak annotations.
        ``formulas``:  textual explanation of every metric.
        ``settings``:  all input parameters used.

    Raises
    ------
    ValueError
        If *num_peak_bins* is even or the data length is too short.

    Notes
    -----
    **Power accounting.**  Let ``P_total`` be the sum of the squared
    magnitudes of all *single-sided* spectrum bins (excluding DC).  Then:

    * ``P_signal``   = power in bins around the fundamental
    * ``P_harmonic`` = power in bins around harmonics H2 .. H_K
    * ``P_noise``    = ``P_total - P_signal - P_harmonic``

    All powers already include the single-sided factor of 2 and the
    coherent-gain correction, so they represent the true signal powers
    in the time-domain sense.
    """

    # -- sanity checks ------------------------------------------------------
    if num_peak_bins % 2 == 0:
        raise ValueError("num_peak_bins must be odd (got {})".format(num_peak_bins))

    data = np.asarray(dataset.data, dtype=np.float64)
    N = len(data)
    fs = dataset.fs
    nbits = dataset.nbits
    full_scale = dataset.full_scale

    if N < 2 * num_peak_bins:
        raise ValueError(
            f"Data length ({N}) is too short for the requested "
            f"num_peak_bins ({num_peak_bins})."
        )

    if window_type is None:
        window_type = dataset.window_type

    # Resolve tone frequency hint
    if tone_freq is None and dataset.tone_freq > 0:
        tone_freq = dataset.tone_freq

    half_bins = num_peak_bins // 2  # bins on each side of a peak

    # -----------------------------------------------------------------------
    #  Step 1 -- Apply window
    # -----------------------------------------------------------------------
    window = get_window(window_type, N)
    cg = coherent_gain(window)
    enbw = noise_bandwidth(window)
    windowed = data * window

    # -----------------------------------------------------------------------
    #  Step 2 -- FFT, normalise by N
    # -----------------------------------------------------------------------
    X = fft(windowed)
    X = X / N                          # per-bin complex amplitude

    # -----------------------------------------------------------------------
    #  Step 3 -- Single-sided amplitude spectrum (0 .. fs/2)
    # -----------------------------------------------------------------------
    #   For N even:  bins 0 .. N/2  (N/2+1 bins; Nyquist bin is unique)
    #   For N odd:   bins 0 .. (N-1)/2  ( (N+1)/2 bins )
    n_oneside = N // 2 + 1
    Xss = X[:n_oneside].copy()

    # Double all bins except DC (index 0) and Nyquist (index N/2 for even N)
    # to account for the negative-frequency energy.
    Xss[1:] *= 2.0
    if N % 2 == 0:
        # Nyquist bin is unique -- undo the doubling
        Xss[-1] /= 2.0

    # -----------------------------------------------------------------------
    #  Step 4 -- Coherent-gain correction
    # -----------------------------------------------------------------------
    #   Dividing by CG restores the true amplitude of a coherent tone.
    if cg > 0:
        Xss /= cg

    # Magnitude and power spectra
    mag = np.abs(Xss)                  # linear amplitude per bin
    power_spec = mag ** 2              # power per bin  (V^2 or LSB^2)

    # -----------------------------------------------------------------------
    #  Step 5 -- Frequency axis
    # -----------------------------------------------------------------------
    freq_axis = np.arange(n_oneside) * (fs / N)

    # -----------------------------------------------------------------------
    #  Step 6 -- Locate the fundamental
    # -----------------------------------------------------------------------
    fund_bin = _find_fundamental(
        mag, freq_axis, fs, N,
        exclude_dc_bins=exclude_dc_bins,
        tone_freq=tone_freq,
        search_range=search_range,
    )
    fund_freq = freq_axis[fund_bin]
    fund_amp = mag[fund_bin]

    # Bins belonging to the fundamental peak
    fund_bins = _peak_bins(fund_bin, half_bins, n_oneside, exclude_dc_bins)
    signal_power = float(np.sum(power_spec[fund_bins]))

    # -----------------------------------------------------------------------
    #  Step 7 -- Locate harmonics (2nd .. num_harmonics-th)
    # -----------------------------------------------------------------------
    harmonic_infos: List[Dict] = []
    all_harmonic_bins: List[int] = []

    for k in range(2, num_harmonics + 1):
        harm_freq = k * fund_freq
        harm_bin = _find_harmonic_bin(harm_freq, freq_axis, fs, N, n_oneside)

        if harm_bin is None or harm_bin < exclude_dc_bins:
            # Harmonic falls on DC or is unresolvable -- skip
            harmonic_infos.append({
                "harmonic": k,
                "frequency": harm_freq,
                "bin": None,
                "amplitude": 0.0,
                "amplitude_dB": float("-inf"),
                "power": 0.0,
                "aliased": harm_freq > fs / 2,
            })
            continue

        h_bins = _peak_bins(harm_bin, half_bins, n_oneside, exclude_dc_bins)

        # Ensure harmonic bins do not overlap with fundamental bins
        h_bins = [b for b in h_bins if b not in fund_bins]

        h_power = float(np.sum(power_spec[h_bins])) if h_bins else 0.0
        h_amp = float(np.sqrt(h_power))  # RMS-equivalent amplitude

        harmonic_infos.append({
            "harmonic": k,
            "frequency": freq_axis[harm_bin],
            "bin": harm_bin,
            "amplitude": h_amp,
            "amplitude_dB": linear_to_db(h_amp) if h_amp > 0 else float("-inf"),
            "power": h_power,
            "aliased": harm_freq > fs / 2,
        })
        all_harmonic_bins.extend(h_bins)

    harmonic_power = sum(h["power"] for h in harmonic_infos)

    # -----------------------------------------------------------------------
    #  Step 8 -- Power accounting & metrics
    # -----------------------------------------------------------------------
    # Set of bins that belong to signal or harmonics
    signal_and_harm_bins = set(fund_bins) | set(all_harmonic_bins)

    # Total power excluding DC bins
    total_power = float(np.sum(power_spec[exclude_dc_bins:]))

    # Noise power = everything that is not signal and not harmonic
    noise_power = total_power - signal_power - harmonic_power
    # Guard against floating-point rounding making it negative
    noise_power = max(noise_power, 0.0)

    # Number of noise bins (for per-bin noise floor)
    n_total_bins = n_oneside - exclude_dc_bins
    n_signal_bins = len(fund_bins)
    n_harmonic_bins = len(set(all_harmonic_bins))
    n_noise_bins = n_total_bins - n_signal_bins - n_harmonic_bins
    n_noise_bins = max(n_noise_bins, 1)

    # -- Metrics in dB ------------------------------------------------------
    #   NOTE: power_to_db / linear_to_db in helpers take a single value
    #   (no reference argument).  We compute the *ratio* first, then convert.
    snr = _safe_power_ratio_db(signal_power, noise_power)
    thd = _safe_power_ratio_db(harmonic_power, signal_power)
    sinad = _safe_power_ratio_db(signal_power, noise_power + harmonic_power)
    enob = (sinad - 1.76) / 6.02

    # SFDR: ratio of fundamental amplitude to the largest spur (any
    # non-fundamental component).  We search both harmonics and the entire
    # spectrum for the biggest spur.
    spur_amp, spur_freq, spur_bin = _find_largest_spur(
        mag, freq_axis, fund_bins, exclude_dc_bins, n_oneside,
    )
    if spur_amp > 0:
        sfdr = _safe_linear_ratio_db(fund_amp, spur_amp)  # dBc
    else:
        sfdr = float("inf")

    # Noise floor (per-bin average power in dB)
    noise_floor_per_bin = noise_power / n_noise_bins
    noise_floor_dB = power_to_db(noise_floor_per_bin) if noise_floor_per_bin > 0 else float("-inf")

    # -----------------------------------------------------------------------
    #  Step 9 -- dBFS conversion
    # -----------------------------------------------------------------------
    # Full-scale RMS for a sine that spans the full code range:
    #   full_scale_amplitude = full_scale / 2  (half of peak-to-peak)
    #   full_scale_rms       = full_scale_amplitude / sqrt(2)
    full_scale_amplitude = full_scale / 2.0
    full_scale_rms = full_scale_amplitude / np.sqrt(2.0)

    # Also express via code range:  2^(nbits-1) is the peak digital value
    # for a signed representation.
    code_fs_amplitude = 2 ** (nbits - 1)

    fund_amp_dBFS = _safe_linear_ratio_db(fund_amp, full_scale_rms)
    snr_dBFS = snr   # SNR is a ratio -- it is the same in dBFS and dBc

    # Build a dBFS spectrum for plotting: 20*log10(mag / full_scale_rms)
    with np.errstate(divide="ignore", invalid="ignore"):
        spectrum_dBFS = 20.0 * np.log10(mag / full_scale_rms)
    # Replace -inf / NaN with a sensible floor for plotting
    plot_floor = -200.0
    spectrum_dBFS = np.where(
        np.isfinite(spectrum_dBFS), spectrum_dBFS, plot_floor,
    )

    # Noise floor line for plotting (flat array)
    noise_floor_line = np.full(n_oneside, noise_floor_dB)

    # -----------------------------------------------------------------------
    #  Assemble the result
    # -----------------------------------------------------------------------
    metrics = {
        "fundamental_freq": fund_freq,
        "fundamental_bin": fund_bin,
        "fundamental_amplitude": fund_amp,
        "fundamental_amplitude_dBFS": fund_amp_dBFS,
        "signal_power": signal_power,
        "harmonic_power": harmonic_power,
        "noise_power": noise_power,
        "total_power": total_power,
        "SNR_dB": snr,
        "THD_dB": thd,
        "SINAD_dB": sinad,
        "SFDR_dBc": sfdr,
        "ENOB": enob,
        "noise_floor_dB": noise_floor_dB,
        "noise_floor_dBFS": _safe_power_ratio_db(noise_floor_per_bin, full_scale_rms ** 2) if noise_floor_per_bin > 0 else float("-inf"),
        "spur_frequency": spur_freq,
        "spur_amplitude": spur_amp,
        "spur_bin": spur_bin,
        "num_samples": N,
        "fs": fs,
        "nbits": nbits,
        "full_scale": full_scale,
        "enbw_bins": enbw,
    }

    plots_data = {
        "freq_axis": freq_axis,
        "spectrum_dB": spectrum_dBFS,
        "noise_floor_level": noise_floor_line,
        "fundamental_info": {
            "bin": fund_bin,
            "freq": fund_freq,
            "amplitude": fund_amp,
            "amplitude_dBFS": fund_amp_dBFS,
            "bins_used": fund_bins,
        },
        "harmonics_info": harmonic_infos,
        "spur_info": {
            "bin": spur_bin,
            "freq": spur_freq,
            "amplitude": spur_amp,
        },
    }

    formulas = {
        "SNR_dB": (
            "SNR = 10 * log10(P_signal / P_noise)  [dB]\n"
            "where P_signal = sum of power in bins around the fundamental,\n"
            "P_noise = P_total - P_signal - P_harmonic"
        ),
        "THD_dB": (
            "THD = 10 * log10(P_harmonic / P_signal)  [dB]\n"
            "    = 20 * log10(sqrt(sum(V_Hk^2)) / V_fundamental)\n"
            "where P_harmonic = sum of harmonic power (H2..HK)"
        ),
        "SINAD_dB": (
            "SINAD = 10 * log10(P_signal / (P_noise + P_harmonic))  [dB]\n"
            "Also known as SNDR (Signal-to-Noise-and-Distortion Ratio)"
        ),
        "SFDR_dBc": (
            "SFDR = 20 * log10(V_fundamental / V_largest_spur)  [dBc]\n"
            "where V_largest_spur is the amplitude of the largest\n"
            "non-fundamental spectral component"
        ),
        "ENOB": (
            "ENOB = (SINAD - 1.76) / 6.02  [bits]\n"
            "Derived from the ideal SINAD of an N-bit ADC:\n"
            "SINAD_ideal = 6.02*N + 1.76 dB"
        ),
        "noise_floor_dB": (
            "Noise floor = 10 * log10(P_noise / N_noise_bins)  [dB]\n"
            "Average noise power per FFT bin"
        ),
        "fundamental_amplitude_dBFS": (
            "dBFS = 20 * log10(V_peak / V_FS_rms)\n"
            "where V_FS_rms = (full_scale / 2) / sqrt(2)"
        ),
        "coherent_gain_correction": (
            "After windowing the FFT magnitudes are divided by the\n"
            "coherent gain CG = mean(w[n]) to restore true amplitudes"
        ),
        "single_sided_spectrum": (
            "Single-sided: multiply bins 1..N/2-1 by 2 to account\n"
            "for negative-frequency energy.  DC and Nyquist bins are unique."
        ),
    }

    settings = {
        "window_type": window_type,
        "num_harmonics": num_harmonics,
        "exclude_dc_bins": exclude_dc_bins,
        "num_peak_bins": num_peak_bins,
        "tone_freq_hint": tone_freq,
        "search_range": search_range,
        "coherent_gain": cg,
        "noise_bandwidth_bins": enbw,
    }

    description = (
        f"FFT analysis: fundamental at {fund_freq:.1f} Hz, "
        f"SNR={snr:.2f} dB, THD={thd:.2f} dB, "
        f"SINAD={sinad:.2f} dB, SFDR={sfdr:.2f} dBc, "
        f"ENOB={enob:.2f} bits"
    )

    return AnalysisResult(
        name="FFT Analysis",
        metrics=metrics,
        plots_data=plots_data,
        description=description,
        settings=settings,
        formulas=formulas,
    )


# ---------------------------------------------------------------------------
#  Internal helpers -- dB ratio utilities
# ---------------------------------------------------------------------------

def _safe_power_ratio_db(numerator: float, denominator: float) -> float:
    """Compute ``10 * log10(numerator / denominator)`` safely.

    Returns ``+inf`` when the denominator is zero (or negative) and the
    numerator is positive, ``-inf`` when the numerator is zero, and
    ``0.0`` when both are zero.
    """
    if denominator <= 0:
        return float("inf") if numerator > 0 else 0.0
    if numerator <= 0:
        return float("-inf")
    return float(10.0 * np.log10(numerator / denominator))


def _safe_linear_ratio_db(numerator: float, denominator: float) -> float:
    """Compute ``20 * log10(numerator / denominator)`` safely."""
    if denominator <= 0:
        return float("inf") if numerator > 0 else 0.0
    if numerator <= 0:
        return float("-inf")
    return float(20.0 * np.log10(numerator / denominator))


# ---------------------------------------------------------------------------
#  Internal helpers -- spectral peak finding
# ---------------------------------------------------------------------------

def _find_fundamental(
    mag: np.ndarray,
    freq_axis: np.ndarray,
    fs: float,
    N: int,
    exclude_dc_bins: int,
    tone_freq: Optional[float],
    search_range: Optional[Tuple[float, float]],
) -> int:
    """Return the bin index of the fundamental tone.

    Strategy:
    1.  If *tone_freq* is given, find the nearest bin and then refine by
        searching for the local maximum within +/-3 bins.
    2.  If *search_range* is given, restrict the search to that band.
    3.  Otherwise, take the global maximum (excluding DC bins).
    """
    n_oneside = len(mag)

    if tone_freq is not None and tone_freq > 0:
        expected_bin = find_nearest_index(freq_axis, tone_freq)
        # Clamp to valid range
        expected_bin = max(exclude_dc_bins, min(expected_bin, n_oneside - 1))
        # Refine: search within a small window
        lo = max(exclude_dc_bins, expected_bin - 3)
        hi = min(n_oneside, expected_bin + 4)
        local_peak = lo + int(np.argmax(mag[lo:hi]))
        return local_peak

    if search_range is not None:
        lo_bin = find_nearest_index(freq_axis, search_range[0])
        hi_bin = find_nearest_index(freq_axis, search_range[1])
        lo_bin = max(exclude_dc_bins, lo_bin)
        hi_bin = min(n_oneside - 1, hi_bin)
        if hi_bin <= lo_bin:
            hi_bin = lo_bin + 1
        return lo_bin + int(np.argmax(mag[lo_bin:hi_bin + 1]))

    # Global search: exclude DC bins
    search_mag = mag.copy()
    search_mag[:exclude_dc_bins] = 0.0
    return int(np.argmax(search_mag))


def _find_harmonic_bin(
    harm_freq: float,
    freq_axis: np.ndarray,
    fs: float,
    N: int,
    n_oneside: int,
) -> Optional[int]:
    """Return the bin index for a harmonic at *harm_freq*, handling aliasing.

    Aliasing rule (for frequencies above Nyquist):
        f_aliased = |f_harm mod fs  - fs| if the folded result > fs/2
        The general procedure is to fold into [0, fs) and then mirror
        into [0, fs/2].

    Returns *None* if the harmonic maps to bin 0 (DC).
    """
    nyquist = fs / 2.0

    # Fold into [0, fs)
    f_folded = harm_freq % fs

    # Mirror into [0, fs/2]
    if f_folded > nyquist:
        f_folded = fs - f_folded

    if f_folded <= 0:
        return None

    # Find the nearest bin
    bin_idx = find_nearest_index(freq_axis, f_folded)

    # Refine: pick the local max within +/-2 bins
    lo = max(1, bin_idx - 2)
    hi = min(n_oneside, bin_idx + 3)
    # We need the magnitude array -- but we only have freq_axis here.
    # Instead, just return the nearest bin; the caller will sum around it.
    return bin_idx


def _peak_bins(
    center: int,
    half_width: int,
    n_oneside: int,
    exclude_dc_bins: int,
) -> List[int]:
    """Return a list of bin indices centred on *center*.

    The returned range is clipped to ``[exclude_dc_bins, n_oneside - 1]``.
    """
    lo = max(exclude_dc_bins, center - half_width)
    hi = min(n_oneside - 1, center + half_width)
    return list(range(lo, hi + 1))


def _find_largest_spur(
    mag: np.ndarray,
    freq_axis: np.ndarray,
    fund_bins: List[int],
    exclude_dc_bins: int,
    n_oneside: int,
) -> Tuple[float, float, Optional[int]]:
    """Find the largest spectral component that is NOT part of the fundamental.

    Returns ``(amplitude, frequency, bin_index)``.  If no spur is found,
    returns ``(0.0, 0.0, None)``.
    """
    search_mag = mag.copy()
    # Zero out DC bins and fundamental bins
    search_mag[:exclude_dc_bins] = 0.0
    for b in fund_bins:
        if 0 <= b < n_oneside:
            search_mag[b] = 0.0

    spur_bin = int(np.argmax(search_mag))
    spur_amp = float(search_mag[spur_bin])

    if spur_amp <= 0:
        return (0.0, 0.0, None)

    return (spur_amp, float(freq_axis[spur_bin]), spur_bin)
