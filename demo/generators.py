"""Synthetic data generators for testing the ADC/DAC Analysis Toolbox.

Each generator returns either a :class:`~core.data_model.DataSet` or raw
NumPy arrays, providing realistic waveforms that exercise every analysis
module in the toolbox.  All signals are reproducible via NumPy's default
random generator (pass a fixed seed through the generator if needed).

Typical usage::

    from demo.generators import generate_adc_output
    ds = generate_adc_output(fs=2e6, freq=50e3, nbits=14)
"""

from __future__ import annotations

import numpy as np
from typing import Optional, List, Tuple

from core.data_model import DataSet


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _quantize(signal: np.ndarray, nbits: int, full_scale: float) -> np.ndarray:
    """Quantize a continuous signal to *nbits* levels spanning *full_scale*.

    The quantizer is a mid-tread uniform quantizer centred at 0.

    Parameters
    ----------
    signal : ndarray
        Continuous-valued input signal in volts.
    nbits : int
        Number of quantization bits.
    full_scale : float
        Full-scale peak-to-peak range (e.g. 2.0 V means -1 V to +1 V).

    Returns
    -------
    ndarray
        Quantized voltage values (still floating-point, but with discrete
        levels).
    """
    num_levels = 2 ** nbits
    half_fs = full_scale / 2.0
    lsb = full_scale / num_levels

    # Clip to the converter range
    clipped = np.clip(signal, -half_fs, half_fs - lsb)

    # Map to code space, round, and map back
    codes = np.floor((clipped + half_fs) / lsb)
    codes = np.clip(codes, 0, num_levels - 1)
    quantized = codes * lsb - half_fs + lsb / 2.0
    return quantized


def _voltage_to_codes(signal: np.ndarray, nbits: int,
                      full_scale: float) -> np.ndarray:
    """Convert a voltage signal to integer ADC codes.

    Parameters
    ----------
    signal : ndarray
        Continuous-valued input signal in volts.
    nbits : int
        ADC resolution in bits.
    full_scale : float
        Full-scale peak-to-peak voltage range.

    Returns
    -------
    ndarray (int64)
        Integer codes in [0, 2^nbits - 1].
    """
    num_levels = 2 ** nbits
    half_fs = full_scale / 2.0
    lsb = full_scale / num_levels

    clipped = np.clip(signal, -half_fs, half_fs - lsb)
    codes = np.floor((clipped + half_fs) / lsb).astype(np.int64)
    codes = np.clip(codes, 0, num_levels - 1)
    return codes


def _dbc_to_amplitude(dbc_values: list, fundamental_amplitude: float) -> list:
    """Convert dBc levels to linear amplitudes relative to a fundamental.

    Parameters
    ----------
    dbc_values : list of float
        Harmonic levels in dBc (negative means below the fundamental).
    fundamental_amplitude : float
        Linear amplitude of the fundamental tone.

    Returns
    -------
    list of float
        Linear amplitudes for each harmonic.
    """
    return [fundamental_amplitude * 10.0 ** (dbc / 20.0) for dbc in dbc_values]


def _dbfs_to_amplitude(dbfs_values: list, full_scale: float) -> list:
    """Convert dBFS levels to linear amplitudes.

    Parameters
    ----------
    dbfs_values : list of float
        Levels in dBFS (0 dBFS = full_scale / 2 amplitude).
    full_scale : float
        Full-scale peak-to-peak range.

    Returns
    -------
    list of float
        Linear amplitudes for each component.
    """
    ref = full_scale / 2.0
    return [ref * 10.0 ** (dbfs / 20.0) for dbfs in dbfs_values]


# ---------------------------------------------------------------------------
#  Public generators
# ---------------------------------------------------------------------------

def generate_sine_wave(
    fs: float = 1e6,
    freq: float = 10e3,
    amplitude: float = 0.9,
    num_samples: int = 8192,
    noise_rms: float = 0.001,
    num_harmonics: int = 0,
    harmonic_levels: Optional[List[float]] = None,
    dc_offset: float = 0.0,
    nbits: Optional[int] = None,
    full_scale: float = 2.0,
) -> DataSet:
    """Generate a sine wave with optional noise, harmonics, and quantization.

    This is the most flexible generator and is useful for quickly creating
    test signals with known spectral characteristics.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz (default 1 MHz).
    freq : float
        Tone frequency in Hz (default 10 kHz).
    amplitude : float
        Peak amplitude of the fundamental, expressed as a fraction of
        ``full_scale / 2`` (default 0.9, i.e. -0.94 dBFS for a 2 Vpp
        full-scale).
    num_samples : int
        Number of samples to generate (default 8192).
    noise_rms : float
        RMS amplitude of additive white Gaussian noise in volts
        (default 1 mV).
    num_harmonics : int
        Number of harmonics to include (2nd, 3rd, ...).  Zero means a
        pure tone (default 0).
    harmonic_levels : list of float or None
        Levels of each harmonic in dBc (referenced to the fundamental).
        If *None* and *num_harmonics* > 0, harmonics decrease at
        -40 dBc, -60 dBc, -75 dBc, -85 dBc, -90 dBc, ... .
    dc_offset : float
        DC offset in volts (default 0).
    nbits : int or None
        If given, quantize the output to this many bits.  If *None*,
        return the continuous signal.
    full_scale : float
        Full-scale peak-to-peak range in volts (default 2.0 V).

    Returns
    -------
    DataSet
        A DataSet with the generated waveform. If *nbits* is given the
        data contains quantized voltage values; otherwise continuous.
    """
    half_fs = full_scale / 2.0
    peak = amplitude * half_fs
    t = np.arange(num_samples) / fs

    # Fundamental
    signal = peak * np.sin(2.0 * np.pi * freq * t) + dc_offset

    # Harmonics
    if num_harmonics > 0:
        if harmonic_levels is None:
            # Provide a default decreasing harmonic profile
            default_levels = [-40, -60, -75, -85, -90, -95, -100, -105, -110, -115]
            harmonic_levels = default_levels[:num_harmonics]
        else:
            harmonic_levels = list(harmonic_levels[:num_harmonics])

        # Pad if caller supplied fewer levels than num_harmonics
        while len(harmonic_levels) < num_harmonics:
            last = harmonic_levels[-1] if harmonic_levels else -80.0
            harmonic_levels.append(last - 10.0)

        harm_amps = _dbc_to_amplitude(harmonic_levels, peak)

        for k, amp in enumerate(harm_amps, start=2):
            harm_freq = k * freq
            # Only include harmonics below Nyquist
            if harm_freq < fs / 2.0:
                # Random phase for realism
                phase = np.random.uniform(0, 2.0 * np.pi)
                signal += amp * np.sin(2.0 * np.pi * harm_freq * t + phase)

    # Additive noise
    if noise_rms > 0:
        noise = np.random.normal(0.0, noise_rms, num_samples)
        signal += noise

    # Quantization
    resolved_nbits = 16  # default for metadata when not quantizing
    if nbits is not None:
        signal = _quantize(signal, nbits, full_scale)
        resolved_nbits = nbits

    return DataSet(
        name=f"Sine {freq / 1e3:.1f} kHz"
             + (f" ({nbits}-bit)" if nbits is not None else ""),
        data=signal.astype(np.float64),
        time=None,
        fs=fs,
        nbits=resolved_nbits,
        full_scale=full_scale,
        tone_freq=freq,
        differential=False,
        window_type="hann",
        metadata={
            "generator": "generate_sine_wave",
            "amplitude": amplitude,
            "noise_rms": noise_rms,
            "num_harmonics": num_harmonics,
            "harmonic_levels_dbc": harmonic_levels if num_harmonics > 0 else [],
            "dc_offset": dc_offset,
            "quantized": nbits is not None,
        },
    )


def generate_adc_output(
    fs: float = 1e6,
    freq: float = 10e3,
    amplitude: float = 0.95,
    num_samples: int = 65536,
    nbits: int = 12,
    noise_lsb: float = 0.5,
    num_harmonics: int = 5,
    harmonic_dbfs: Optional[List[float]] = None,
    full_scale: float = 2.0,
) -> DataSet:
    """Generate a realistic ADC output with quantization, noise, and harmonics.

    The output is integer codes in the range ``[0, 2^nbits - 1]``, stored as
    float64 in the DataSet (matching how real ADC data is typically loaded).

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz (default 1 MHz).
    freq : float
        Input sine frequency in Hz (default 10 kHz).
    amplitude : float
        Peak amplitude as a fraction of ``full_scale / 2``
        (default 0.95 = -0.45 dBFS).
    num_samples : int
        Number of output samples (default 65536 = 2^16, good for FFT).
    nbits : int
        ADC resolution in bits (default 12).
    noise_lsb : float
        RMS noise level expressed in LSBs (default 0.5 LSB).
    num_harmonics : int
        Number of harmonics to inject (default 5).
    harmonic_dbfs : list of float or None
        Harmonic levels in dBFS.  If *None*, a realistic decreasing
        profile is generated: -70, -80, -90, -95, -100 dBFS for up to
        5 harmonics.
    full_scale : float
        Full-scale peak-to-peak range in volts (default 2.0 V).

    Returns
    -------
    DataSet
        A DataSet containing integer ADC codes as float64 values.
        The ``tone_freq`` field is set so downstream analysis knows
        the expected fundamental.
    """
    half_fs = full_scale / 2.0
    lsb = full_scale / (2 ** nbits)
    peak = amplitude * half_fs
    t = np.arange(num_samples) / fs

    # Fundamental tone
    signal = peak * np.sin(2.0 * np.pi * freq * t)

    # Harmonics in dBFS
    if num_harmonics > 0:
        if harmonic_dbfs is None:
            # Realistic harmonic profile for a decent ADC
            base_levels = [-70, -80, -90, -95, -100, -105, -108, -110, -112, -115]
            harmonic_dbfs = base_levels[:num_harmonics]
        else:
            harmonic_dbfs = list(harmonic_dbfs[:num_harmonics])

        while len(harmonic_dbfs) < num_harmonics:
            last = harmonic_dbfs[-1] if harmonic_dbfs else -90.0
            harmonic_dbfs.append(last - 5.0)

        harm_amps = _dbfs_to_amplitude(harmonic_dbfs, full_scale)

        for k, amp in enumerate(harm_amps, start=2):
            harm_freq = k * freq
            if harm_freq < fs / 2.0:
                phase = np.random.uniform(0, 2.0 * np.pi)
                signal += amp * np.sin(2.0 * np.pi * harm_freq * t + phase)

    # Noise in LSB units -> convert to voltage
    noise_voltage_rms = noise_lsb * lsb
    if noise_voltage_rms > 0:
        noise = np.random.normal(0.0, noise_voltage_rms, num_samples)
        signal += noise

    # Convert to integer codes
    codes = _voltage_to_codes(signal, nbits, full_scale)

    return DataSet(
        name=f"ADC Output {nbits}-bit @ {fs / 1e6:.1f} MSPS",
        data=codes.astype(np.float64),
        time=None,
        fs=fs,
        nbits=nbits,
        full_scale=full_scale,
        tone_freq=freq,
        differential=False,
        window_type="hann",
        metadata={
            "generator": "generate_adc_output",
            "amplitude_fraction": amplitude,
            "noise_lsb": noise_lsb,
            "num_harmonics": num_harmonics,
            "harmonic_dbfs": harmonic_dbfs if num_harmonics > 0 else [],
            "lsb_voltage": lsb,
            "code_range": [0, 2 ** nbits - 1],
        },
    )


def generate_adc_ramp_codes(
    nbits: int = 12,
    num_samples_per_code: int = 100,
    missing_codes: Optional[List[int]] = None,
    noise_lsb: float = 0.3,
) -> DataSet:
    """Generate ADC output codes from a slow ramp input for static analysis.

    A perfect ramp would produce each code exactly *num_samples_per_code*
    times.  This generator adds noise to create realistic code-transition
    histograms suitable for DNL / INL analysis.

    Parameters
    ----------
    nbits : int
        ADC resolution in bits (default 12).
    num_samples_per_code : int
        Average number of samples per code (default 100).  Higher values
        give smoother histograms.
    missing_codes : list of int or None
        Code values to suppress completely (they will have zero hits in
        the histogram).  Useful for testing missing-code detection.
    noise_lsb : float
        RMS noise in LSBs added to the underlying ramp before
        quantization (default 0.3 LSB).  This smooths the histogram
        edges naturally.

    Returns
    -------
    DataSet
        A DataSet whose data contains integer ADC codes.  The
        ``metadata`` dictionary records generator parameters for
        reference.

    Notes
    -----
    The total number of samples is approximately
    ``2^nbits * num_samples_per_code``.  For a 12-bit ADC with 100
    samples per code this is ~409600 samples.
    """
    num_codes = 2 ** nbits
    full_scale = 2.0
    lsb = full_scale / num_codes
    half_fs = full_scale / 2.0

    if missing_codes is None:
        missing_codes = []

    # Total number of ramp samples
    total_samples = num_codes * num_samples_per_code

    # Generate a perfect ramp in voltage spanning the full ADC range
    # Ramp goes from just below code 0 to just above the max code
    ramp_voltage = np.linspace(
        -half_fs + lsb * 0.5,
        half_fs - lsb * 0.5,
        total_samples,
    )

    # Add noise (in voltage units derived from LSB)
    if noise_lsb > 0:
        noise = np.random.normal(0.0, noise_lsb * lsb, total_samples)
        ramp_voltage = ramp_voltage + noise

    # Convert to codes
    codes = _voltage_to_codes(ramp_voltage, nbits, full_scale)

    # Inject missing codes: any sample that landed on a missing code
    # gets pushed to the next valid code (simulates a wide DNL gap).
    if missing_codes:
        missing_set = set(missing_codes)
        for mc in sorted(missing_set):
            mask = codes == mc
            # Push to the code above (or below if at the top)
            replacement = mc + 1 if mc < num_codes - 1 else mc - 1
            codes[mask] = replacement

    # Effective "sampling rate" for the ramp: use 1 Hz per sample as a
    # placeholder since this is a static (non-timed) measurement.
    fs_placeholder = float(total_samples)

    return DataSet(
        name=f"ADC Ramp {nbits}-bit ({num_samples_per_code} hits/code)",
        data=codes.astype(np.float64),
        time=None,
        fs=fs_placeholder,
        nbits=nbits,
        full_scale=full_scale,
        tone_freq=0.0,
        differential=False,
        window_type="rectangular",
        metadata={
            "generator": "generate_adc_ramp_codes",
            "num_samples_per_code": num_samples_per_code,
            "missing_codes": missing_codes,
            "noise_lsb": noise_lsb,
            "total_samples": total_samples,
        },
    )


def generate_dac_transfer(
    nbits: int = 10,
    gain_error: float = 0.005,
    offset_error: float = 0.002,
    dnl_rms: float = 0.3,
    inl_shape: str = "bow",
    full_scale: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a DAC static transfer function (codes -> voltages).

    The output includes systematic gain/offset errors, random DNL, and
    shaped INL, making it suitable for testing DAC linearity analysis.

    Parameters
    ----------
    nbits : int
        DAC resolution in bits (default 10).
    gain_error : float
        Fractional gain error (default 0.005 = 0.5%).  Applied as a
        multiplicative factor: ``(1 + gain_error)``.
    offset_error : float
        Offset error as a fraction of full-scale (default 0.002 = 0.2%
        of FS).
    dnl_rms : float
        RMS of the random per-code DNL in LSBs (default 0.3 LSB).
    inl_shape : str
        Shape of the systematic INL component:

        - ``"bow"`` (default): parabolic (common in R-2R DACs),
          peak ~2-3 LSB at mid-scale.
        - ``"random"``: purely random walk INL.
        - ``"linear"``: a small linear tilt on top of random DNL.
    full_scale : float
        DAC full-scale output voltage range (default 2.0 V).

    Returns
    -------
    tuple of (ndarray, ndarray)
        ``(codes, voltages)`` where *codes* is ``[0, 1, ..., 2^nbits - 1]``
        and *voltages* is the corresponding DAC output in volts.

    Raises
    ------
    ValueError
        If *inl_shape* is not one of ``"bow"``, ``"random"``, ``"linear"``.
    """
    valid_shapes = ("bow", "random", "linear")
    if inl_shape not in valid_shapes:
        raise ValueError(
            f"inl_shape must be one of {valid_shapes}, got {inl_shape!r}"
        )

    num_codes = 2 ** nbits
    codes = np.arange(num_codes, dtype=np.float64)
    lsb = full_scale / num_codes

    # Ideal voltage: linear mapping from code 0 -> 0 V to code (N-1) -> FS - 1 LSB
    ideal_voltage = codes * lsb

    # Random DNL (independent per-code error in LSBs)
    dnl_errors = np.random.normal(0.0, dnl_rms, num_codes) * lsb

    # Systematic INL shape
    inl_lsb = np.zeros(num_codes)
    if inl_shape == "bow":
        # Parabolic: peak at mid-scale, zero at endpoints
        # Normalised x in [0, 1]
        x = codes / (num_codes - 1)
        # Parabola: 4 * peak * x * (1 - x), peak ~2.5 LSB
        bow_peak = 2.5 + np.random.uniform(-0.5, 0.5)
        inl_lsb = bow_peak * 4.0 * x * (1.0 - x)
    elif inl_shape == "random":
        # Random walk: cumulative sum of small random steps
        steps = np.random.normal(0.0, 0.15, num_codes)
        inl_lsb = np.cumsum(steps)
        # Remove linear trend so INL starts and ends near zero
        inl_lsb -= np.linspace(inl_lsb[0], inl_lsb[-1], num_codes)
    elif inl_shape == "linear":
        # Small linear tilt
        tilt_lsb = np.random.uniform(-1.0, 1.0)
        inl_lsb = np.linspace(0, tilt_lsb, num_codes)

    inl_errors = inl_lsb * lsb

    # Gain and offset errors
    gain_factor = 1.0 + gain_error
    offset_voltage = offset_error * full_scale

    # Compose the output
    voltages = gain_factor * ideal_voltage + offset_voltage + dnl_errors + inl_errors

    return codes.astype(np.int64), voltages


def generate_noise_signal(
    fs: float = 1e6,
    duration: float = 0.01,
    white_noise_rms: float = 1e-3,
    flicker_corner: float = 1e3,
    flicker_amplitude: float = 1e-3,
) -> DataSet:
    """Generate a noise signal with white and 1/f (flicker) components.

    The flicker noise is synthesized in the frequency domain by shaping
    white noise with a 1/sqrt(f) amplitude spectrum and applying a
    smooth transition at the corner frequency.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz (default 1 MHz).
    duration : float
        Signal duration in seconds (default 10 ms).
    white_noise_rms : float
        RMS amplitude of the white noise floor in volts (default 1 mV).
    flicker_corner : float
        1/f corner frequency in Hz (default 1 kHz).  Below this
        frequency, the power spectral density rises as 1/f.
    flicker_amplitude : float
        RMS amplitude scaling of the 1/f component in volts
        (default 1 mV).

    Returns
    -------
    DataSet
        A DataSet containing the combined noise signal.
    """
    num_samples = int(np.round(fs * duration))
    if num_samples < 2:
        num_samples = 2

    # --- White noise component ---
    white = np.random.normal(0.0, white_noise_rms, num_samples)

    # --- 1/f (flicker) noise component ---
    # Synthesize in the frequency domain
    n_fft = num_samples
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    # Random complex spectrum (white)
    random_spectrum = (
        np.random.normal(0, 1, len(freqs))
        + 1j * np.random.normal(0, 1, len(freqs))
    )

    # 1/f shaping: amplitude proportional to 1/sqrt(f)
    # Avoid division by zero at DC
    shaping = np.ones(len(freqs))
    nonzero = freqs > 0
    shaping[nonzero] = np.sqrt(flicker_corner / freqs[nonzero])
    # Cap the shaping at DC to the value at the lowest non-zero bin
    if len(freqs) > 1:
        shaping[0] = shaping[1]

    # Above the corner frequency the flicker contribution rolls off,
    # but the 1/sqrt(f) naturally handles this -- above f_corner the
    # shaping factor is < 1 and the white floor dominates.

    shaped_spectrum = random_spectrum * shaping
    flicker = np.fft.irfft(shaped_spectrum, n=n_fft)

    # Normalise flicker to the desired RMS
    flicker_rms_actual = np.sqrt(np.mean(flicker ** 2))
    if flicker_rms_actual > 0:
        flicker = flicker * (flicker_amplitude / flicker_rms_actual)

    signal = white + flicker

    return DataSet(
        name=f"Noise (white + 1/f, fc={flicker_corner / 1e3:.1f} kHz)",
        data=signal.astype(np.float64),
        time=None,
        fs=fs,
        nbits=16,
        full_scale=2.0,
        tone_freq=0.0,
        differential=False,
        window_type="hann",
        metadata={
            "generator": "generate_noise_signal",
            "white_noise_rms": white_noise_rms,
            "flicker_corner_hz": flicker_corner,
            "flicker_amplitude": flicker_amplitude,
            "duration": duration,
        },
    )


def generate_clock_signal(
    fs: float = 1e9,
    freq: float = 100e6,
    num_periods: int = 1000,
    jitter_rms_ps: float = 5.0,
    amplitude: float = 1.0,
) -> DataSet:
    """Generate a clock-like signal with timing jitter.

    The clock is modelled as a sine wave whose zero-crossing times are
    perturbed by Gaussian jitter.  This produces a signal suitable for
    jitter analysis (period jitter, cycle-to-cycle jitter, TIE, etc.).

    The approach constructs each half-period segment between consecutive
    (ideal + jitter) zero-crossing instants, so the jitter appears
    naturally in both the time and frequency domains.

    Parameters
    ----------
    fs : float
        Sampling frequency in Hz (default 1 GHz).
    freq : float
        Clock frequency in Hz (default 100 MHz).
    num_periods : int
        Number of full clock periods to generate (default 1000).
    jitter_rms_ps : float
        RMS timing jitter in picoseconds (default 5 ps).
    amplitude : float
        Peak amplitude in volts (default 1.0 V).

    Returns
    -------
    DataSet
        A DataSet containing the jittered clock signal.  The
        ``metadata`` dictionary stores the jitter parameters and the
        actual edge times for downstream verification.
    """
    period = 1.0 / freq
    jitter_rms_s = jitter_rms_ps * 1e-12

    # Total duration: enough to hold all requested periods
    total_duration = num_periods * period

    # Generate ideal edge times (both rising and falling)
    # Each period has two edges: rising at k*T, falling at k*T + T/2
    num_edges = 2 * num_periods + 1
    ideal_edge_times = np.arange(num_edges) * (period / 2.0)

    # Add Gaussian jitter to each edge
    jitter = np.random.normal(0.0, jitter_rms_s, num_edges)
    # Keep the first edge at t=0 for a clean start
    jitter[0] = 0.0
    actual_edge_times = ideal_edge_times + jitter

    # Ensure monotonically increasing (jitter should be small enough)
    actual_edge_times = np.maximum.accumulate(actual_edge_times)

    # Generate the sampled waveform using sine interpolation between edges
    num_samples = int(np.ceil(total_duration * fs))
    t = np.arange(num_samples) / fs
    signal = np.zeros(num_samples, dtype=np.float64)

    # For each sample, determine which half-period it belongs to
    # and compute the local phase based on the surrounding edge times.
    edge_indices = np.searchsorted(actual_edge_times, t, side='right') - 1
    edge_indices = np.clip(edge_indices, 0, len(actual_edge_times) - 2)

    t_start = actual_edge_times[edge_indices]
    t_end = actual_edge_times[edge_indices + 1]
    half_period_duration = t_end - t_start

    # Avoid division by zero for degenerate cases
    safe_duration = np.where(half_period_duration > 0,
                             half_period_duration, 1.0)

    # Local phase within each half-period: 0 at start, pi at end
    local_phase = np.pi * (t - t_start) / safe_duration

    # Determine polarity: even segments are positive half-cycles,
    # odd segments are negative half-cycles
    polarity = np.where(edge_indices % 2 == 0, 1.0, -1.0)

    signal = amplitude * polarity * np.sin(local_phase)

    # Store edge times in metadata for jitter analysis verification
    # Only store a summary to keep memory reasonable
    period_jitter = np.diff(actual_edge_times[::2])  # rising-to-rising
    c2c_jitter = np.diff(period_jitter)

    full_scale = 2.0 * amplitude

    return DataSet(
        name=f"Clock {freq / 1e6:.0f} MHz (jitter {jitter_rms_ps:.1f} ps rms)",
        data=signal,
        time=None,
        fs=fs,
        nbits=16,
        full_scale=full_scale,
        tone_freq=freq,
        differential=False,
        window_type="rectangular",
        metadata={
            "generator": "generate_clock_signal",
            "clock_freq_hz": freq,
            "num_periods": num_periods,
            "jitter_rms_ps": jitter_rms_ps,
            "jitter_rms_s": jitter_rms_s,
            "actual_edge_times": actual_edge_times,
            "period_jitter_rms_s": float(np.std(period_jitter)),
            "period_jitter_rms_ps": float(np.std(period_jitter) * 1e12),
            "c2c_jitter_rms_s": float(np.std(c2c_jitter)),
            "c2c_jitter_rms_ps": float(np.std(c2c_jitter) * 1e12),
        },
    )
