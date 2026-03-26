"""Analysis tab panels for the ADC/DAC Analysis Toolbox.

Exports
-------
HomeTab        -- Welcome / overview tab.
ImportTab      -- Data import and preview tab.
TimeDomainTab  -- Time-domain waveform analysis tab.
FFTTab         -- FFT spectral analysis tab (SNR, THD, SINAD, SFDR, ENOB).
ADCStaticTab   -- ADC static linearity analysis (DNL, INL, histogram).
DACTab         -- DAC static and dynamic characterisation.
NoiseTab       -- Noise analysis (PSD, 1/f corner, integrated noise).
JitterTab      -- Jitter / timing analysis (period, C2C, TIE).
CurveFitTab    -- Curve fitting (linear / polynomial) analysis.
PreprocessTab  -- Data preprocessing operations.
ReportTab      -- Report generation and export.
"""

from gui.tabs.home_tab import HomeTab
from gui.tabs.import_tab import ImportTab
from gui.tabs.time_domain_tab import TimeDomainTab
from gui.tabs.fft_tab import FFTTab
from gui.tabs.adc_static_tab import ADCStaticTab
from gui.tabs.dac_tab import DACTab
from gui.tabs.noise_tab import NoiseTab
from gui.tabs.jitter_tab import JitterTab
from gui.tabs.curve_fit_tab import CurveFitTab
from gui.tabs.preprocess_tab import PreprocessTab
from gui.tabs.report_tab import ReportTab

__all__ = [
    "HomeTab",
    "ImportTab",
    "TimeDomainTab",
    "FFTTab",
    "ADCStaticTab",
    "DACTab",
    "NoiseTab",
    "JitterTab",
    "CurveFitTab",
    "PreprocessTab",
    "ReportTab",
]
