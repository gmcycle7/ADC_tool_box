"""Core data models for the ADC/DAC Analysis Toolbox."""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from datetime import datetime


@dataclass
class DataSet:
    """Represents a loaded dataset with metadata.

    Attributes:
        name:          Human-readable identifier for this dataset.
        data:          Raw sample values as a 1-D NumPy array.
        time:          Explicit time axis.  When *None* the axis is
                       auto-generated from *fs* and *num_samples*.
        fs:            Sampling rate in Hz.
        nbits:         ADC / DAC resolution in bits.
        full_scale:    Full-scale range (peak-to-peak voltage).
        tone_freq:     Expected input tone frequency in Hz (0 = unknown).
        differential:  Whether the ADC input is differential.
        window_type:   Default window function name for spectral analysis.
        metadata:      Arbitrary key/value pairs (instrument info, etc.).
    """

    name: str
    data: np.ndarray
    time: Optional[np.ndarray] = None
    fs: float = 1e6
    nbits: int = 12
    full_scale: float = 2.0
    tone_freq: float = 0.0
    differential: bool = False
    window_type: str = "hann"
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- basic properties ---------------------------------------------------

    @property
    def num_samples(self) -> int:
        """Number of samples in the dataset."""
        return int(self.data.size)

    @property
    def duration(self) -> float:
        """Total duration in seconds, derived from sample count and *fs*."""
        if self.fs <= 0:
            return 0.0
        return self.num_samples / self.fs

    @property
    def time_axis(self) -> np.ndarray:
        """Return the time array, auto-generating from *fs* if not set."""
        if self.time is not None:
            return self.time
        return np.arange(self.num_samples) / self.fs

    @property
    def mean(self) -> float:
        """Arithmetic mean of the data."""
        return float(np.mean(self.data))

    @property
    def rms(self) -> float:
        """Root-mean-square value of the data."""
        return float(np.sqrt(np.mean(self.data.astype(np.float64) ** 2)))

    @property
    def peak_to_peak(self) -> float:
        """Peak-to-peak amplitude."""
        return float(np.ptp(self.data))

    @property
    def data_min(self) -> float:
        """Minimum sample value."""
        return float(np.min(self.data))

    @property
    def data_max(self) -> float:
        """Maximum sample value."""
        return float(np.max(self.data))

    # -- helpers ------------------------------------------------------------

    def summary(self) -> dict:
        """Return a dict of basic statistics for quick inspection.

        Keys: num_samples, duration, fs, nbits, full_scale, tone_freq,
              mean, rms, peak_to_peak, data_min, data_max.
        """
        return {
            "name": self.name,
            "num_samples": self.num_samples,
            "duration": self.duration,
            "fs": self.fs,
            "nbits": self.nbits,
            "full_scale": self.full_scale,
            "tone_freq": self.tone_freq,
            "mean": self.mean,
            "rms": self.rms,
            "peak_to_peak": self.peak_to_peak,
            "data_min": self.data_min,
            "data_max": self.data_max,
        }


@dataclass
class AnalysisResult:
    """Container for the output of any analysis routine.

    Attributes:
        name:        Short label (e.g. ``"FFT Analysis"``).
        metrics:     Computed numeric / string metrics keyed by name.
        plots_data:  Intermediate data needed to regenerate plots.
        description: Human-readable one-liner summarising the result.
        settings:    Parameters that were used for the analysis.
        formulas:    Mapping of *metric_name* -> LaTeX / text formula.
        timestamp:   ISO-8601 string recorded at creation time.
    """

    name: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    plots_data: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    settings: Dict[str, Any] = field(default_factory=dict)
    formulas: Dict[str, str] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def get_metric(self, key: str, default: Any = None) -> Any:
        """Retrieve a single metric by *key*, returning *default* if absent."""
        return self.metrics.get(key, default)

    def summary_text(self) -> str:
        """Format all metrics as human-readable text.

        Returns a multi-line string where each line is
        ``metric_name: value [formula]``.
        """
        lines: list[str] = []
        lines.append(f"=== {self.name} ===")
        if self.description:
            lines.append(self.description)
        lines.append("")

        for key, value in self.metrics.items():
            # Format numeric values to reasonable precision
            if isinstance(value, float):
                formatted = f"{value:.6g}"
            else:
                formatted = str(value)

            formula_part = ""
            if key in self.formulas:
                formula_part = f"  [{self.formulas[key]}]"

            lines.append(f"  {key}: {formatted}{formula_part}")

        lines.append("")
        lines.append(f"Timestamp: {self.timestamp}")
        return "\n".join(lines)
