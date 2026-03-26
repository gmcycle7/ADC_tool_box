"""Demo module for the ADC/DAC Analysis Toolbox.

Provides synthetic data generators for testing and demonstrating
the toolbox capabilities without requiring real hardware.
"""

from .generators import (
    generate_sine_wave,
    generate_adc_output,
    generate_adc_ramp_codes,
    generate_dac_transfer,
    generate_noise_signal,
    generate_clock_signal,
)

__all__ = [
    "generate_sine_wave",
    "generate_adc_output",
    "generate_adc_ramp_codes",
    "generate_dac_transfer",
    "generate_noise_signal",
    "generate_clock_signal",
]
