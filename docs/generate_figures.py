#!/usr/bin/env python3
"""Generate all documentation figures for the ADC/DAC Analysis Toolbox.

Each figure is saved as a 200-DPI PNG with white background into
docs/images/.  The script is self-contained: it inserts the project
root onto sys.path so that all toolbox modules are importable.

Usage:
    python docs/generate_figures.py
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
#  Path setup -- make project modules importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path.insert(0, _PROJECT_ROOT)

# Use non-interactive backend before importing pyplot
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Project imports
from demo.generators import (
    generate_sine_wave,
    generate_adc_output,
    generate_adc_ramp_codes,
    generate_dac_transfer,
    generate_noise_signal,
    generate_clock_signal,
)
from analysis.fft_analysis import analyze_fft
from analysis.time_domain import analyze_time_domain
from analysis.adc_static import analyze_adc_static
from analysis.dac_analysis import analyze_dac_static
from analysis.noise_analysis import analyze_noise
from analysis.jitter_analysis import analyze_jitter
from analysis.curve_fitting import fit_linear
from analysis.preprocessing import remove_mean, detrend_data, moving_average
from utils.helpers import format_engineering

# ---------------------------------------------------------------------------
#  Output directory
# ---------------------------------------------------------------------------
OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "images")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
#  Style constants
# ---------------------------------------------------------------------------
COLOR_MAIN   = "#1a5276"
COLOR_RED    = "#c0392b"
COLOR_ORANGE = "#e67e22"
COLOR_GREEN  = "#27ae60"
COLOR_GRAY   = "#7f8c8d"
DPI          = 200
TITLE_SIZE   = 12
LABEL_SIZE   = 10
TICK_SIZE    = 9

# Reproducibility
np.random.seed(42)


def _style_ax(ax, title="", xlabel="", ylabel=""):
    """Apply consistent styling to an Axes object."""
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(True, color="#cccccc", linewidth=0.5, linestyle="-")
    ax.set_facecolor("white")


def _save(fig, name):
    """Save figure and close."""
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white",
                edgecolor="none")
    plt.close(fig)
    print(f"  [OK] {name}")


def _textbox(ax, text, loc="upper right"):
    """Place a translucent text box on an Axes."""
    props = dict(boxstyle="round,pad=0.4", facecolor="white",
                 edgecolor="#888888", alpha=0.90)
    if loc == "upper right":
        x, y, ha, va = 0.97, 0.97, "right", "top"
    elif loc == "upper left":
        x, y, ha, va = 0.03, 0.97, "left", "top"
    elif loc == "lower right":
        x, y, ha, va = 0.97, 0.03, "right", "bottom"
    else:
        x, y, ha, va = 0.03, 0.03, "left", "bottom"
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8,
            verticalalignment=va, horizontalalignment=ha, bbox=props,
            family="monospace")


# ===================================================================
#  1.  fig_time_domain.png
# ===================================================================
def fig_time_domain():
    ds = generate_sine_wave(fs=1e6, freq=10e3, amplitude=0.9,
                            num_samples=8192, noise_rms=0.005,
                            nbits=None, full_scale=2.0)
    res = analyze_time_domain(ds)

    t, waveform = res.plots_data["waveform"]
    bin_edges, counts = res.plots_data["histogram"]
    m = res.metrics

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6),
                                    gridspec_kw={"height_ratios": [2, 1]})

    # -- Waveform --
    # Show only a few cycles for clarity
    n_show = min(1000, len(t))
    ts, ws = t[:n_show] * 1e6, waveform[:n_show]
    ax1.plot(ts, ws, color=COLOR_MAIN, linewidth=0.7, label="Waveform")
    ax1.axhline(m["mean"], color=COLOR_GREEN, ls="--", lw=1, label=f"Mean = {m['mean']:.4f} V")
    ax1.axhline(m["max"], color=COLOR_RED, ls=":", lw=1, label=f"Max = {m['max']:.4f} V")
    ax1.axhline(m["min"], color=COLOR_RED, ls=":", lw=1, label=f"Min = {m['min']:.4f} V")
    ax1.legend(fontsize=8, loc="lower right")
    _style_ax(ax1, "Time-Domain Analysis -- Sine Wave (10 kHz)",
              "Time (us)", "Amplitude (V)")

    stats_text = (
        f"RMS       = {m['rms']:.5f} V\n"
        f"Vpp       = {m['peak_to_peak']:.5f} V\n"
        f"Std       = {m['std']:.5f} V\n"
        f"Slew max  = {format_engineering(m['slew_rate_max'], 'V/s')}\n"
        f"ZC count  = {m['zero_crossing_count']}"
    )
    _textbox(ax1, stats_text, "upper right")

    # -- Histogram --
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    ax2.bar(bin_centers, counts, width=(bin_edges[1] - bin_edges[0]),
            color=COLOR_MAIN, alpha=0.75, edgecolor="none")
    _style_ax(ax2, "Amplitude Histogram", "Amplitude (V)", "Count")

    fig.tight_layout(pad=1.5)
    _save(fig, "fig_time_domain.png")


# ===================================================================
#  2.  fig_fft_spectrum.png
# ===================================================================
def fig_fft_spectrum():
    ds = generate_adc_output(fs=2e6, freq=50e3, nbits=12,
                             num_samples=65536, num_harmonics=5,
                             noise_lsb=0.5, amplitude=0.95)
    res = analyze_fft(ds, window_type="hann", num_harmonics=5)

    freq = res.plots_data["freq_axis"]
    spec = res.plots_data["spectrum_dB"]
    fund = res.plots_data["fundamental_info"]
    harmonics = res.plots_data["harmonics_info"]
    noise_line = res.plots_data["noise_floor_level"]
    m = res.metrics

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    # Spectrum
    freq_kHz = freq / 1e3
    ax.plot(freq_kHz, spec, color=COLOR_MAIN, linewidth=0.5)

    # Noise floor
    ax.plot(freq_kHz, noise_line, color=COLOR_GRAY, ls="--", lw=1,
            label=f"Noise floor = {m['noise_floor_dB']:.1f} dB")

    # Fundamental marker
    fund_freq_kHz = fund["freq"] / 1e3
    ax.plot(fund_freq_kHz, fund["amplitude_dBFS"], "o",
            color=COLOR_RED, markersize=7, zorder=5,
            label=f"Fundamental ({format_engineering(fund['freq'], 'Hz')})")
    ax.annotate(f"f0 = {format_engineering(fund['freq'], 'Hz')}\n{fund['amplitude_dBFS']:.1f} dBFS",
                xy=(fund_freq_kHz, fund["amplitude_dBFS"]),
                xytext=(fund_freq_kHz + 30, fund["amplitude_dBFS"] - 8),
                fontsize=8, color=COLOR_RED,
                arrowprops=dict(arrowstyle="->", color=COLOR_RED, lw=0.8))

    # Harmonic markers
    for h in harmonics:
        if h["bin"] is not None and h["amplitude"] > 0:
            h_freq_kHz = h["frequency"] / 1e3
            h_dB = spec[h["bin"]]
            ax.plot(h_freq_kHz, h_dB, "o", color=COLOR_ORANGE, markersize=5,
                    zorder=5)
            ax.annotate(f"H{h['harmonic']}", xy=(h_freq_kHz, h_dB),
                        xytext=(h_freq_kHz + 5, h_dB + 5), fontsize=7,
                        color=COLOR_ORANGE, fontweight="bold")

    _style_ax(ax, "FFT Spectrum -- 12-bit ADC Output (Hann Window)",
              "Frequency (kHz)", "Amplitude (dBFS)")
    ax.set_ylim(bottom=max(np.min(spec), -140), top=5)
    ax.legend(fontsize=8, loc="lower left")

    stats_text = (
        f"SNR   = {m['SNR_dB']:.2f} dB\n"
        f"THD   = {m['THD_dB']:.2f} dB\n"
        f"SINAD = {m['SINAD_dB']:.2f} dB\n"
        f"SFDR  = {m['SFDR_dBc']:.2f} dBc\n"
        f"ENOB  = {m['ENOB']:.2f} bits"
    )
    _textbox(ax, stats_text, "upper right")

    fig.tight_layout()
    _save(fig, "fig_fft_spectrum.png")


# ===================================================================
#  3.  fig_fft_windows.png
# ===================================================================
def fig_fft_windows():
    ds = generate_adc_output(fs=2e6, freq=50e3, nbits=12,
                             num_samples=65536, num_harmonics=5,
                             noise_lsb=0.5, amplitude=0.95)

    windows = ["rectangular", "hann", "blackman", "flattop"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes = axes.ravel()

    for i, wname in enumerate(windows):
        ax = axes[i]
        res = analyze_fft(ds, window_type=wname, num_harmonics=5)
        freq = res.plots_data["freq_axis"] / 1e3
        spec = res.plots_data["spectrum_dB"]
        enob = res.metrics["ENOB"]
        sinad = res.metrics["SINAD_dB"]

        ax.plot(freq, spec, color=COLOR_MAIN, linewidth=0.5)
        _style_ax(ax, f"{wname.capitalize()} Window",
                  "Frequency (kHz)", "Amplitude (dBFS)")
        ax.set_ylim(bottom=max(np.min(spec), -140), top=5)

        info_text = (
            f"ENOB  = {enob:.2f} bits\n"
            f"SINAD = {sinad:.2f} dB"
        )
        _textbox(ax, info_text, "upper right")

    fig.suptitle("Window Function Comparison -- Same 12-bit ADC Signal",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_fft_windows.png")


# ===================================================================
#  4.  fig_adc_static.png
# ===================================================================
def fig_adc_static():
    # Use 8-bit for clearer visualization
    ds = generate_adc_ramp_codes(nbits=8, num_samples_per_code=200,
                                  noise_lsb=0.3)
    res = analyze_adc_static(ds.data.astype(int), nbits=8)

    code_axis = res.plots_data["code_axis"]
    dnl = res.plots_data["dnl"]
    inl = res.plots_data["inl"]
    histogram = res.plots_data["histogram"]
    m = res.metrics

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # -- Histogram --
    ax1.bar(code_axis, histogram, width=1.0, color=COLOR_MAIN,
            edgecolor="none", alpha=0.8)
    _style_ax(ax1, "ADC Static Analysis -- 8-bit Ramp Test",
              "", "Hits per Code")

    # -- DNL --
    ax2.plot(code_axis, dnl, color=COLOR_MAIN, linewidth=0.7)
    ax2.axhline(+0.5, color=COLOR_GREEN, ls="--", lw=0.8, label="+/-0.5 LSB")
    ax2.axhline(-0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax2.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8, label="+/-1.0 LSB")
    ax2.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax2.legend(fontsize=7, loc="upper right")
    _style_ax(ax2, "", "", "DNL (LSB)")

    stats_dnl = f"Max DNL = {m['max_dnl']:+.3f} LSB\nMin DNL = {m['min_dnl']:+.3f} LSB"
    _textbox(ax2, stats_dnl, "upper left")

    # -- INL --
    ax3.plot(code_axis, inl, color=COLOR_MAIN, linewidth=0.7)
    ax3.axhline(+0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax3.axhline(-0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax3.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax3.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    _style_ax(ax3, "", "Code", "INL (LSB)")

    stats_inl = f"Max INL = {m['max_inl']:+.3f} LSB\nMin INL = {m['min_inl']:+.3f} LSB"
    _textbox(ax3, stats_inl, "upper left")

    fig.tight_layout(pad=1.0)
    _save(fig, "fig_adc_static.png")


# ===================================================================
#  5.  fig_adc_missing_codes.png
# ===================================================================
def fig_adc_missing_codes():
    missing = [50, 100, 150, 200]
    ds = generate_adc_ramp_codes(nbits=8, num_samples_per_code=200,
                                  missing_codes=missing, noise_lsb=0.3)
    res = analyze_adc_static(ds.data.astype(int), nbits=8)

    code_axis = res.plots_data["code_axis"]
    dnl = res.plots_data["dnl"]
    inl = res.plots_data["inl"]
    histogram = res.plots_data["histogram"]
    m = res.metrics

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

    # -- Histogram --
    colors = [COLOR_RED if c in missing else COLOR_MAIN for c in code_axis]
    ax1.bar(code_axis, histogram, width=1.0, color=colors,
            edgecolor="none", alpha=0.8)
    for mc in missing:
        ax1.axvline(mc, color=COLOR_RED, ls="--", lw=0.6, alpha=0.6)
    _style_ax(ax1, "ADC Static Analysis -- 8-bit with Missing Codes",
              "", "Hits per Code")
    _textbox(ax1, f"Missing codes: {missing}\nCount: {m['missing_codes_count']}", "upper right")

    # -- DNL --
    ax2.plot(code_axis, dnl, color=COLOR_MAIN, linewidth=0.7)
    for mc in missing:
        ax2.axvline(mc, color=COLOR_RED, ls="--", lw=0.6, alpha=0.6)
    ax2.axhline(+0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax2.axhline(-0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax2.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax2.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    _style_ax(ax2, "", "", "DNL (LSB)")

    stats_dnl = f"Max DNL = {m['max_dnl']:+.3f} LSB\nMin DNL = {m['min_dnl']:+.3f} LSB"
    _textbox(ax2, stats_dnl, "upper left")

    # -- INL --
    ax3.plot(code_axis, inl, color=COLOR_MAIN, linewidth=0.7)
    for mc in missing:
        ax3.axvline(mc, color=COLOR_RED, ls="--", lw=0.6, alpha=0.6)
    ax3.axhline(+0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax3.axhline(-0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax3.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax3.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    _style_ax(ax3, "", "Code", "INL (LSB)")

    stats_inl = f"Max INL = {m['max_inl']:+.3f} LSB\nMin INL = {m['min_inl']:+.3f} LSB"
    _textbox(ax3, stats_inl, "upper left")

    fig.tight_layout(pad=1.0)
    _save(fig, "fig_adc_missing_codes.png")


# ===================================================================
#  6.  fig_dac_transfer.png
# ===================================================================
def fig_dac_transfer():
    codes, voltages = generate_dac_transfer(nbits=10, gain_error=0.005,
                                            offset_error=0.002,
                                            dnl_rms=0.3, inl_shape="bow",
                                            full_scale=2.0)
    res = analyze_dac_static(codes, voltages, nbits=10, full_scale=2.0)

    pd = res.plots_data
    m = res.metrics

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8),
                                         gridspec_kw={"height_ratios": [2, 1, 1]})

    # -- Transfer curve --
    ax1.plot(pd["codes"], pd["voltages"], color=COLOR_MAIN, linewidth=0.6,
             label="Measured")
    ax1.plot(pd["codes"], pd["ideal_curve"], color=COLOR_GREEN, linewidth=1.0,
             ls="--", label="Ideal (endpoint)")
    if pd["non_monotonic_points_codes"].size > 0:
        ax1.plot(pd["non_monotonic_points_codes"],
                 pd["non_monotonic_points_voltages"], "x",
                 color=COLOR_RED, markersize=5, label="Non-monotonic")
    ax1.legend(fontsize=8, loc="upper left")
    _style_ax(ax1, "DAC Transfer Curve -- 10-bit", "Code", "Output (V)")

    info_text = (
        f"Gain error  = {m['gain_error']*100:.3f}%\n"
        f"Offset err  = {m['offset_error']*1000:.2f} mV\n"
        f"Monotonic   = {m['is_monotonic']}"
    )
    _textbox(ax1, info_text, "lower right")

    # -- DNL --
    # DNL has N-1 elements (from np.diff), so use codes[:-1]
    dnl_codes = pd["codes"][:-1]
    ax2.plot(dnl_codes, pd["dnl"], color=COLOR_MAIN, linewidth=0.5)
    ax2.axhline(+0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax2.axhline(-0.5, color=COLOR_GREEN, ls="--", lw=0.8)
    ax2.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax2.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    _style_ax(ax2, "", "Code", "DNL (LSB)")
    _textbox(ax2, f"Max DNL = {m['max_dnl']:+.3f}\nMin DNL = {m['min_dnl']:+.3f}", "upper right")

    # -- INL --
    ax3.plot(pd["codes"], pd["inl"], color=COLOR_MAIN, linewidth=0.5,
             label="Endpoint")
    ax3.plot(pd["codes"], pd["inl_bestfit"], color=COLOR_ORANGE,
             linewidth=0.5, ls="--", label="Best-fit")
    ax3.axhline(+1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax3.axhline(-1.0, color=COLOR_RED, ls=":", lw=0.8)
    ax3.legend(fontsize=7, loc="upper right")
    _style_ax(ax3, "", "Code", "INL (LSB)")
    _textbox(ax3, f"Max INL = {m['max_inl']:+.3f}\nMin INL = {m['min_inl']:+.3f}", "upper left")

    fig.tight_layout(pad=1.0)
    _save(fig, "fig_dac_transfer.png")


# ===================================================================
#  7.  fig_noise_psd.png
# ===================================================================
def fig_noise_psd():
    ds = generate_noise_signal(fs=1e6, duration=0.1,
                               white_noise_rms=1e-3,
                               flicker_corner=1e3,
                               flicker_amplitude=3e-3)
    res = analyze_noise(ds)

    freq = res.plots_data["freq_psd"]
    psd  = res.plots_data["psd_values"]
    m    = res.metrics

    fig, ax = plt.subplots(1, 1, figsize=(9, 5))

    # Mask out DC bin for log plot
    mask = freq > 0
    ax.loglog(freq[mask], psd[mask], color=COLOR_MAIN, linewidth=0.7,
              label="PSD (Welch)")

    # White noise floor line
    ax.axhline(m["white_noise_floor"], color=COLOR_GREEN, ls="--", lw=1.2,
               label=f"White floor = {format_engineering(m['white_noise_floor'], 'V^2/Hz')}")

    # 1/f corner
    corner = m["corner_freq_1f"]
    if np.isfinite(corner) and corner > 0:
        ax.axvline(corner, color=COLOR_RED, ls=":", lw=1.2,
                   label=f"1/f corner = {format_engineering(corner, 'Hz')}")
        # Shade 1/f region
        ax.axvspan(freq[mask][0], corner, alpha=0.06, color=COLOR_RED)
        ax.text(corner * 0.3, np.max(psd[mask]) * 0.5, "1/f region",
                fontsize=9, color=COLOR_RED, alpha=0.7,
                fontstyle="italic")

    ax.legend(fontsize=8, loc="upper right")
    _style_ax(ax, "Noise Power Spectral Density", "Frequency (Hz)",
              "PSD (V$^2$/Hz)")

    info_text = (
        f"RMS noise     = {format_engineering(m['rms_noise'], 'V')}\n"
        f"PP noise      = {format_engineering(m['pp_noise'], 'V')}\n"
        f"Noise density = {format_engineering(m['noise_density'], 'V/rtHz')}\n"
        f"1/f slope     = {m['oneoverf_slope']:.2f}"
    )
    _textbox(ax, info_text, "lower left")

    fig.tight_layout()
    _save(fig, "fig_noise_psd.png")


# ===================================================================
#  8.  fig_jitter.png
# ===================================================================
def fig_jitter():
    ds = generate_clock_signal(fs=10e9, freq=100e6,
                               num_periods=500, jitter_rms_ps=5.0)
    res = analyze_jitter(ds, threshold=0.0)

    pd = res.plots_data
    m  = res.metrics

    crossings = pd["crossings"]
    periods   = pd["periods"]
    tie       = pd["tie"]
    hist_cnt  = pd["histogram_counts"]
    hist_edg  = pd["histogram_edges"]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8))

    # -- TIE vs crossing index --
    ax1.plot(np.arange(len(tie)), tie * 1e12, color=COLOR_MAIN, linewidth=0.6)
    ax1.axhline(0, color=COLOR_GRAY, ls="-", lw=0.5)
    _style_ax(ax1, "Jitter Analysis -- 100 MHz Clock",
              "Crossing Index", "TIE (ps)")
    _textbox(ax1, f"TIE RMS = {m['tie_rms']*1e12:.2f} ps\n"
                  f"TIE PP  = {m['tie_pp']*1e12:.2f} ps", "upper right")

    # -- Period histogram --
    if hist_edg.size > 1:
        centers = 0.5 * (hist_edg[:-1] + hist_edg[1:])
        ax2.bar(centers * 1e9, hist_cnt,
                width=(hist_edg[1] - hist_edg[0]) * 1e9,
                color=COLOR_MAIN, edgecolor="none", alpha=0.8)
    _style_ax(ax2, "Period Histogram", "Period (ns)", "Count")
    _textbox(ax2, f"Period mean  = {m['period_mean']*1e9:.4f} ns\n"
                  f"Jitter RMS   = {m['period_jitter_rms']*1e12:.2f} ps\n"
                  f"Jitter PP    = {m['period_jitter_pp']*1e12:.2f} ps",
             "upper right")

    # -- Periods vs index --
    ax3.plot(np.arange(len(periods)), periods * 1e9, color=COLOR_MAIN,
             linewidth=0.5)
    ax3.axhline(m["period_mean"] * 1e9, color=COLOR_GREEN, ls="--", lw=1,
                label=f"Mean = {m['period_mean']*1e9:.4f} ns")
    ax3.legend(fontsize=8, loc="upper right")
    _style_ax(ax3, "Period vs. Crossing Index", "Period Index", "Period (ns)")

    fig.tight_layout(pad=1.5)
    _save(fig, "fig_jitter.png")


# ===================================================================
#  9.  fig_curve_fit.png
# ===================================================================
def fig_curve_fit():
    # Generate noisy linear data (e.g. DAC calibration measurement)
    np.random.seed(99)
    x = np.linspace(0, 1023, 200)
    true_slope = 1.953e-3   # ~ 2 V / 1024 codes
    true_intercept = 0.012  # 12 mV offset
    y = true_slope * x + true_intercept + np.random.normal(0, 0.002, len(x))

    res = fit_linear(x, y)
    pd = res.plots_data
    m  = res.metrics

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6),
                                    gridspec_kw={"height_ratios": [2, 1]})

    # -- Data + fit --
    ax1.plot(pd["x"], pd["y"], "o", color=COLOR_MAIN, markersize=2.5,
             alpha=0.6, label="Data")
    ax1.plot(pd["x"], pd["fit_line"], "-", color=COLOR_RED, linewidth=1.5,
             label="Linear fit")
    ax1.legend(fontsize=8, loc="upper left")
    _style_ax(ax1, "Linear Curve Fit", "", "Voltage (V)")

    info_text = (
        f"Slope     = {m['slope']:.6f}\n"
        f"Intercept = {m['intercept']:.6f}\n"
        f"R^2       = {m['R_squared']:.8f}\n"
        f"RMS res.  = {format_engineering(m['residual_rms'], 'V')}"
    )
    _textbox(ax1, info_text, "lower right")

    # -- Residuals --
    ax2.plot(pd["x"], pd["residuals"] * 1e3, color=COLOR_MAIN, linewidth=0.6)
    ax2.axhline(0, color=COLOR_RED, ls="-", lw=0.8)
    _style_ax(ax2, "", "Code", "Residual (mV)")

    fig.tight_layout(pad=1.5)
    _save(fig, "fig_curve_fit.png")


# ===================================================================
#  10.  fig_preprocessing.png
# ===================================================================
def fig_preprocessing():
    np.random.seed(77)
    # Create a signal with DC offset, linear trend, and noise
    N = 2048
    fs = 1e6
    t = np.arange(N) / fs
    # Base: sine with DC offset + slow linear drift + noise
    base = (0.3 * np.sin(2 * np.pi * 10e3 * t)
            + 0.2                            # DC offset
            + 0.5 * t / t[-1]               # linear drift
            + 0.02 * np.random.randn(N))    # noise

    processed = {
        "Original": base.copy(),
        "Remove Mean": remove_mean(base),
        "Moving Average (N=32)": moving_average(base, 32),
        "Detrend (linear)": detrend_data(base, type="linear"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 6))
    axes = axes.ravel()

    for i, (label, data) in enumerate(processed.items()):
        ax = axes[i]
        ax.plot(t * 1e6, data, color=COLOR_MAIN, linewidth=0.6)
        _style_ax(ax, label, "Time (us)", "Amplitude (V)")
        rms_val = np.sqrt(np.mean(data ** 2))
        _textbox(ax, f"RMS = {rms_val:.5f} V\nMean = {np.mean(data):.5f} V",
                 "upper right")

    fig.suptitle("Preprocessing Comparison", fontsize=13,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_preprocessing.png")


# ===================================================================
#  12.  fig_sine_generator.png
# ===================================================================
def fig_sine_generator():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6))

    # -- Clean sine --
    ax = axes[0, 0]
    ds1 = generate_sine_wave(fs=1e6, freq=10e3, amplitude=0.9,
                             num_samples=4096, noise_rms=0.0)
    t1 = ds1.time_axis * 1e6
    n_show = 500
    ax.plot(t1[:n_show], ds1.data[:n_show], color=COLOR_MAIN, linewidth=0.8)
    _style_ax(ax, "Clean Sine Wave", "Time (us)", "Amplitude (V)")

    # -- Noisy sine --
    ax = axes[0, 1]
    ds2 = generate_sine_wave(fs=1e6, freq=10e3, amplitude=0.9,
                             num_samples=4096, noise_rms=0.05)
    ax.plot(t1[:n_show], ds2.data[:n_show], color=COLOR_MAIN, linewidth=0.6)
    _style_ax(ax, "Noisy Sine Wave (50 mV RMS noise)", "Time (us)",
              "Amplitude (V)")

    # -- Quantized ADC output --
    ax = axes[1, 0]
    ds3 = generate_adc_output(fs=1e6, freq=10e3, nbits=6,
                              num_samples=4096, num_harmonics=0,
                              noise_lsb=0.3)
    # Convert codes back to voltage scale for visual clarity
    lsb = ds3.full_scale / (2 ** ds3.nbits)
    v3 = ds3.data * lsb - ds3.full_scale / 2
    t3 = ds3.time_axis * 1e6
    ax.step(t3[:n_show], v3[:n_show], where="mid", color=COLOR_MAIN,
            linewidth=0.6)
    _style_ax(ax, "Quantized ADC Output (6-bit)", "Time (us)",
              "Amplitude (V)")

    # -- Clock with jitter --
    ax = axes[1, 1]
    ds4 = generate_clock_signal(fs=10e9, freq=100e6, num_periods=10,
                                jitter_rms_ps=50.0, amplitude=1.0)
    t4 = ds4.time_axis * 1e9
    ax.plot(t4, ds4.data, color=COLOR_MAIN, linewidth=0.8)
    _style_ax(ax, "Clock Signal with Jitter (50 ps RMS)",
              "Time (ns)", "Amplitude (V)")

    fig.suptitle("Demo Signal Generators", fontsize=13,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_sine_generator.png")


# ===================================================================
#  Main
# ===================================================================
def main():
    print("Generating documentation figures...")
    print(f"Output directory: {OUTPUT_DIR}\n")

    generators = [
        ("1/11", "fig_time_domain",      fig_time_domain),
        ("2/11", "fig_fft_spectrum",      fig_fft_spectrum),
        ("3/11", "fig_fft_windows",       fig_fft_windows),
        ("4/11", "fig_adc_static",        fig_adc_static),
        ("5/11", "fig_adc_missing_codes", fig_adc_missing_codes),
        ("6/11", "fig_dac_transfer",      fig_dac_transfer),
        ("7/11", "fig_noise_psd",         fig_noise_psd),
        ("8/11", "fig_jitter",            fig_jitter),
        ("9/11", "fig_curve_fit",         fig_curve_fit),
        ("10/11", "fig_preprocessing",    fig_preprocessing),
        ("11/11", "fig_sine_generator",   fig_sine_generator),
    ]

    for num, name, func in generators:
        print(f"[{num}] Generating {name}...")
        try:
            func()
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nDone. All figures saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
