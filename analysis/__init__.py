"""Analysis subpackage for the ADC/DAC Analysis Toolbox.

Submodules
----------
time_domain     -- Time-domain waveform statistics and characterisation.
fft_analysis    -- FFT-based spectral / dynamic performance analysis.
adc_static      -- ADC static linearity (DNL, INL, offset/gain error).
dac_analysis    -- Static and dynamic DAC characterisation.
noise_analysis  -- Noise floor, PSD, 1/f corner detection.
jitter_analysis -- Jitter / timing analysis (period, cycle-to-cycle, TIE).
curve_fitting   -- Linear, polynomial, and ideal-vs-measured fitting.
preprocessing   -- Data conditioning utilities (detrend, resample, filter, etc.).
"""

from .time_domain import analyze_time_domain
from .fft_analysis import analyze_fft
from .adc_static import analyze_adc_static, analyze_adc_histogram

__all__ = [
    "analyze_time_domain",
    "analyze_fft",
    "analyze_adc_static",
    "analyze_adc_histogram",
]
