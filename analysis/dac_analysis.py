"""DAC static and dynamic analysis routines.

Static analysis
    Given arrays of DAC input codes and measured output voltages, compute
    DNL, INL (endpoint and best-fit), gain/offset error, monotonicity,
    major-carry glitch energy estimates.

Dynamic analysis
    Characterise a DAC output waveform: settling time, slew rate,
    SFDR, SNR via FFT, and step-response metrics.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as _sig

from core.data_model import AnalysisResult, DataSet


# ---------------------------------------------------------------------------
#  Static analysis
# ---------------------------------------------------------------------------

def analyze_dac_static(
    codes: np.ndarray,
    voltages: np.ndarray,
    nbits: int = 12,
    full_scale: float = 2.0,
    time_step: float | None = None,
) -> AnalysisResult:
    """Perform a full static characterisation of a DAC transfer curve.

    Parameters
    ----------
    codes : ndarray, shape (N,)
        Monotonically increasing integer DAC input codes.
    voltages : ndarray, shape (N,)
        Corresponding measured output voltages for each code.
    nbits : int
        DAC resolution in bits.  Used to identify major-carry boundaries.
    full_scale : float
        Nominal full-scale output range (peak-to-peak).
    time_step : float or None
        If provided, used to scale glitch energy estimates (in volt-seconds).
        When *None*, glitch energy is reported in units of volts (un-scaled
        deviation sum).

    Returns
    -------
    AnalysisResult
        Metrics, plot data, and formulas (see *Metrics* section below).

    Metrics
    -------
    max_dnl, min_dnl : float
        Maximum / minimum differential non-linearity in LSB.
    max_inl, min_inl : float
        Maximum / minimum integral non-linearity (endpoint method) in LSB.
    max_inl_bestfit, min_inl_bestfit : float
        Max / min INL using best-fit straight line, in LSB.
    gain_error : float
        Gain error as a fraction of ideal gain.
    offset_error : float
        Offset error in volts (deviation of first code from ideal).
    is_monotonic : bool
        True if every step is strictly positive.
    non_monotonic_codes : list[int]
        Codes where the output failed to increase.
    max_glitch_estimate : float
        Largest estimated glitch energy at major-carry transitions.
    """
    codes = np.asarray(codes, dtype=np.float64)
    voltages = np.asarray(voltages, dtype=np.float64)

    if codes.size != voltages.size:
        raise ValueError("codes and voltages must have the same length.")
    if codes.size < 2:
        raise ValueError("At least two code/voltage pairs are required.")

    n_codes = codes.size

    # ------------------------------------------------------------------
    # Ideal (endpoint) transfer curve
    # ------------------------------------------------------------------
    ideal_curve = np.linspace(voltages[0], voltages[-1], n_codes)
    ideal_step = (voltages[-1] - voltages[0]) / (n_codes - 1)

    if ideal_step == 0:
        raise ValueError(
            "First and last voltages are identical; cannot define a "
            "transfer function."
        )

    # ------------------------------------------------------------------
    # DNL
    # ------------------------------------------------------------------
    actual_steps = np.diff(voltages)
    dnl = (actual_steps / ideal_step) - 1.0  # in LSB

    max_dnl = float(np.max(dnl))
    min_dnl = float(np.min(dnl))

    # ------------------------------------------------------------------
    # INL -- endpoint method
    # ------------------------------------------------------------------
    inl_endpoint = (voltages - ideal_curve) / ideal_step  # in LSB

    max_inl = float(np.max(inl_endpoint))
    min_inl = float(np.min(inl_endpoint))

    # ------------------------------------------------------------------
    # INL -- best-fit method (least-squares line)
    # ------------------------------------------------------------------
    coeffs = np.polyfit(codes, voltages, 1)  # [slope, intercept]
    bestfit_line = np.polyval(coeffs, codes)
    inl_bestfit = (voltages - bestfit_line) / ideal_step

    max_inl_bestfit = float(np.max(inl_bestfit))
    min_inl_bestfit = float(np.min(inl_bestfit))

    # ------------------------------------------------------------------
    # Gain and offset error
    # ------------------------------------------------------------------
    ideal_gain = full_scale / (2 ** nbits - 1)
    measured_gain = (voltages[-1] - voltages[0]) / (codes[-1] - codes[0])
    gain_error = float((measured_gain - ideal_gain) / ideal_gain) if ideal_gain != 0 else 0.0
    offset_error = float(voltages[0] - ideal_gain * codes[0])

    # ------------------------------------------------------------------
    # Monotonicity check
    # ------------------------------------------------------------------
    non_mono_mask = actual_steps <= 0
    non_monotonic_codes = codes[:-1][non_mono_mask].astype(int).tolist()
    is_monotonic = len(non_monotonic_codes) == 0

    # ------------------------------------------------------------------
    # Major-carry transitions (2^n boundaries)
    # ------------------------------------------------------------------
    major_carry_codes: list[int] = []
    for bit in range(1, nbits):
        boundary = (1 << bit) - 1  # e.g. 127, 255, 511, ...
        if boundary < n_codes - 1:
            major_carry_codes.append(int(boundary))

    # Glitch energy estimation at major-carry transitions
    glitch_energies: list[float] = []
    for mc in major_carry_codes:
        # Find the index of this code in the codes array
        idx_matches = np.where(codes == mc)[0]
        if idx_matches.size == 0:
            continue
        idx = int(idx_matches[0])
        # Look at a small window around the transition: +/- 1 code
        lo = max(0, idx - 1)
        hi = min(n_codes, idx + 3)  # include code mc, mc+1, and neighbours
        window_v = voltages[lo:hi]
        window_ideal = ideal_curve[lo:hi]
        deviation = np.abs(window_v - window_ideal)
        energy = float(np.sum(deviation))
        if time_step is not None:
            energy *= time_step
        glitch_energies.append(energy)

    max_glitch_estimate = float(max(glitch_energies)) if glitch_energies else 0.0

    # ------------------------------------------------------------------
    # Non-monotonic points for plotting
    # ------------------------------------------------------------------
    non_mono_indices = np.where(non_mono_mask)[0]
    non_mono_plot_codes = codes[non_mono_indices] if non_mono_indices.size > 0 else np.array([])
    non_mono_plot_volts = voltages[non_mono_indices] if non_mono_indices.size > 0 else np.array([])

    # ------------------------------------------------------------------
    # Build result
    # ------------------------------------------------------------------
    return AnalysisResult(
        name="DAC Static Analysis",
        description=(
            f"Static characterisation of {nbits}-bit DAC over {n_codes} codes. "
            f"{'Monotonic.' if is_monotonic else 'NON-MONOTONIC detected!'}"
        ),
        metrics={
            "max_dnl": max_dnl,
            "min_dnl": min_dnl,
            "max_inl": max_inl,
            "min_inl": min_inl,
            "max_inl_bestfit": max_inl_bestfit,
            "min_inl_bestfit": min_inl_bestfit,
            "gain_error": gain_error,
            "offset_error": offset_error,
            "is_monotonic": is_monotonic,
            "non_monotonic_codes": non_monotonic_codes,
            "max_glitch_estimate": max_glitch_estimate,
        },
        plots_data={
            "codes": codes,
            "voltages": voltages,
            "ideal_curve": ideal_curve,
            "bestfit_line": bestfit_line,
            "dnl": dnl,
            "inl": inl_endpoint,
            "inl_bestfit": inl_bestfit,
            "non_monotonic_points_codes": non_mono_plot_codes,
            "non_monotonic_points_voltages": non_mono_plot_volts,
            "major_carry_codes": np.array(major_carry_codes, dtype=int),
        },
        settings={
            "nbits": nbits,
            "full_scale": full_scale,
            "time_step": time_step,
            "num_codes": n_codes,
        },
        formulas={
            "dnl": "DNL[k] = (V[k+1] - V[k]) / ideal_step - 1  [LSB]",
            "inl_endpoint": "INL[k] = (V[k] - V_endpoint[k]) / ideal_step  [LSB]",
            "inl_bestfit": "INL[k] = (V[k] - V_bestfit[k]) / ideal_step  [LSB]",
            "gain_error": "(measured_gain - ideal_gain) / ideal_gain",
            "offset_error": "V[0] - ideal_gain * code[0]  [V]",
            "max_glitch_estimate": "sum(|V - V_ideal|) at major-carry boundaries  "
                                   "[V or V*s if time_step provided]",
        },
    )


# ---------------------------------------------------------------------------
#  Dynamic analysis
# ---------------------------------------------------------------------------

def analyze_dac_dynamic(dataset: DataSet) -> AnalysisResult:
    """Characterise a DAC output waveform (time-domain and spectral).

    This function performs the following on the DAC output signal stored in
    *dataset*:

    1. **Time-domain statistics** -- mean, RMS, peak-to-peak.
    2. **FFT-based spectral analysis** -- magnitude spectrum, SFDR, SNR,
       SINAD, THD for the fundamental (if *tone_freq* is set).
    3. **Settling-time estimation** -- time for the signal to settle within
       a specified band (default +/- 0.5 LSB) after a step transition.
    4. **Slew-rate estimation** -- maximum |dV/dt| in the waveform.

    Parameters
    ----------
    dataset : DataSet
        DAC output waveform with accompanying metadata (fs, nbits, etc.).

    Returns
    -------
    AnalysisResult
        Metrics and plot data suitable for DAC dynamic characterisation.
    """
    data = np.asarray(dataset.data, dtype=np.float64)
    fs = dataset.fs
    N = dataset.num_samples
    t = dataset.time_axis
    nbits = dataset.nbits
    full_scale = dataset.full_scale

    # ------------------------------------------------------------------
    # 1.  Basic time-domain statistics
    # ------------------------------------------------------------------
    mean_val = float(np.mean(data))
    rms_val = float(np.sqrt(np.mean(data ** 2)))
    pp_val = float(np.ptp(data))

    # ------------------------------------------------------------------
    # 2.  FFT-based spectral analysis
    # ------------------------------------------------------------------
    # Apply window
    win = _sig.get_window(dataset.window_type if dataset.window_type != "rectangular"
                          else "boxcar", N)
    win = win.astype(np.float64)
    coherent_gain = np.mean(win)
    if coherent_gain == 0:
        coherent_gain = 1.0

    windowed = (data - mean_val) * win
    spectrum = np.fft.rfft(windowed)
    mag = np.abs(spectrum) / (N * coherent_gain)
    mag[1:-1] *= 2.0  # single-sided amplitude correction
    freq_axis = np.fft.rfftfreq(N, d=1.0 / fs)

    # Power spectrum in dB (amplitude dB, 20*log10)
    mag_db = np.full_like(mag, -300.0)
    pos = mag > 0
    mag_db[pos] = 20.0 * np.log10(mag[pos])

    # Find fundamental
    dc_excl = max(5, 1)
    fund_idx = int(np.argmax(mag[dc_excl:]) + dc_excl)
    fund_mag = mag[fund_idx]
    fund_freq = float(freq_axis[fund_idx])

    # SFDR -- largest spur that is not the fundamental
    spur_mag = mag.copy()
    # Blank fundamental +/- 3 bins
    lo_blank = max(0, fund_idx - 3)
    hi_blank = min(len(spur_mag), fund_idx + 4)
    spur_mag[lo_blank:hi_blank] = 0.0
    spur_mag[:dc_excl] = 0.0
    sfdr_linear = fund_mag / (np.max(spur_mag) + 1e-30)
    sfdr_db = float(20.0 * np.log10(sfdr_linear)) if sfdr_linear > 0 else 0.0

    # SNR (simple: signal power / total noise power)
    signal_power = fund_mag ** 2
    noise_mag = mag.copy()
    noise_mag[lo_blank:hi_blank] = 0.0
    noise_mag[:dc_excl] = 0.0
    noise_power = np.sum(noise_mag ** 2)
    snr_db = float(10.0 * np.log10(signal_power / (noise_power + 1e-30)))

    # THD -- first 5 harmonics
    harmonic_power = 0.0
    num_harmonics = 5
    for h in range(2, num_harmonics + 2):
        h_idx = fund_idx * h
        if h_idx >= len(mag):
            break
        lo_h = max(0, h_idx - 2)
        hi_h = min(len(mag), h_idx + 3)
        harmonic_power += np.max(mag[lo_h:hi_h]) ** 2

    thd_db = float(10.0 * np.log10(harmonic_power / (signal_power + 1e-30))) \
        if harmonic_power > 0 else -300.0

    # SINAD
    sinad_db = float(10.0 * np.log10(
        signal_power / (noise_power + harmonic_power + 1e-30)
    ))

    # ------------------------------------------------------------------
    # 3.  Settling time estimation
    # ------------------------------------------------------------------
    lsb = full_scale / (2 ** nbits) if nbits > 0 else full_scale / 4096
    settling_band = 0.5 * lsb  # +/- 0.5 LSB

    settling_time = _estimate_settling_time(data, t, settling_band)

    # ------------------------------------------------------------------
    # 4.  Slew rate
    # ------------------------------------------------------------------
    dt = 1.0 / fs
    dv = np.diff(data)
    slew_rate = float(np.max(np.abs(dv)) / dt)

    # ------------------------------------------------------------------
    # 5.  Step-response characteristics
    # ------------------------------------------------------------------
    # Detect if there is a dominant step: difference between first 10% mean
    # and last 10% mean.
    n10 = max(1, N // 10)
    initial_level = float(np.mean(data[:n10]))
    final_level = float(np.mean(data[-n10:]))
    step_size = final_level - initial_level

    overshoot = 0.0
    undershoot = 0.0
    if abs(step_size) > lsb:
        if step_size > 0:
            overshoot = float((np.max(data) - final_level) / step_size * 100.0)
            undershoot = float((initial_level - np.min(data)) / abs(step_size) * 100.0)
        else:
            overshoot = float((np.min(data) - final_level) / step_size * 100.0)
            undershoot = float((np.max(data) - initial_level) / abs(step_size) * 100.0)

    # ------------------------------------------------------------------
    # Build result
    # ------------------------------------------------------------------
    return AnalysisResult(
        name="DAC Dynamic Analysis",
        description=(
            f"Dynamic characterisation of DAC output waveform "
            f"({N} samples at {fs/1e6:.3g} MHz)."
        ),
        metrics={
            "mean": mean_val,
            "rms": rms_val,
            "peak_to_peak": pp_val,
            "fundamental_freq": fund_freq,
            "sfdr_db": sfdr_db,
            "snr_db": snr_db,
            "thd_db": thd_db,
            "sinad_db": sinad_db,
            "settling_time_s": settling_time,
            "slew_rate_v_per_s": slew_rate,
            "overshoot_pct": overshoot,
            "undershoot_pct": undershoot,
            "step_size_v": step_size,
        },
        plots_data={
            "time": t,
            "waveform": data,
            "freq_axis": freq_axis,
            "magnitude_db": mag_db,
            "fundamental_idx": fund_idx,
        },
        settings={
            "fs": fs,
            "nbits": nbits,
            "full_scale": full_scale,
            "window_type": dataset.window_type,
            "num_samples": N,
            "settling_band_lsb": 0.5,
        },
        formulas={
            "sfdr_db": "SFDR = 20*log10(A_fund / A_spur)  [dB]",
            "snr_db": "SNR = 10*log10(P_signal / P_noise)  [dB]",
            "thd_db": "THD = 10*log10(sum(P_harmonics) / P_signal)  [dB]",
            "sinad_db": "SINAD = 10*log10(P_signal / (P_noise + P_harmonics))  [dB]",
            "settling_time_s": "Time for signal to remain within +/-0.5 LSB of final value  [s]",
            "slew_rate_v_per_s": "max(|dV/dt|)  [V/s]",
            "overshoot_pct": "(peak - final) / step_size * 100  [%]",
        },
    )


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _estimate_settling_time(
    data: np.ndarray,
    time: np.ndarray,
    band: float,
) -> float:
    """Estimate settling time: last time the signal exits the settling band.

    The settling band is centred on the final value of the waveform.  The
    settling time is measured from the start of the record to the last
    sample that was **outside** the band.  If the signal is always inside
    the band, settling time is reported as 0.

    Parameters
    ----------
    data : ndarray
        Waveform samples.
    time : ndarray
        Corresponding time axis (same length as *data*).
    band : float
        Half-width of the settling band around the final value.

    Returns
    -------
    float
        Estimated settling time in seconds.
    """
    if data.size == 0:
        return 0.0

    n10 = max(1, data.size // 10)
    final_val = float(np.mean(data[-n10:]))

    outside = np.abs(data - final_val) > band
    if not np.any(outside):
        return 0.0

    last_outside_idx = int(np.max(np.where(outside)[0]))
    if last_outside_idx >= len(time):
        last_outside_idx = len(time) - 1

    return float(time[last_outside_idx] - time[0])
