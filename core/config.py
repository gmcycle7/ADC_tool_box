"""Global configuration and default values for the ADC/DAC Analysis Toolbox."""

# ---------------------------------------------------------------------------
#  Sampling / converter defaults
# ---------------------------------------------------------------------------
DEFAULT_FS: float = 1e6            # 1 MHz default sampling rate
DEFAULT_NBITS: int = 12            # 12-bit ADC/DAC
DEFAULT_FULL_SCALE: float = 2.0    # 2 Vpp full-scale range

# ---------------------------------------------------------------------------
#  Window functions
# ---------------------------------------------------------------------------
WINDOW_TYPES: list[str] = [
    "rectangular",
    "hann",
    "hamming",
    "blackman",
    "flattop",
]
DEFAULT_WINDOW: str = "hann"

# ---------------------------------------------------------------------------
#  FFT / spectral analysis
# ---------------------------------------------------------------------------
MAX_HARMONICS: int = 10            # maximum number of harmonics to track
FFT_EXCLUDE_DC_BINS: int = 5       # bins around DC to exclude from searches

# ---------------------------------------------------------------------------
#  Plot colours
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "fundamental":   "#1f77b4",    # blue
    "harmonics":     "#d62728",    # red
    "noise":         "#7f7f7f",    # grey
    "signal":        "#2ca02c",    # green
    "background":    "#f0f0f0",    # light grey
    "grid":          "#cccccc",    # mid grey
    "annotation":    "#ff7f0e",    # orange
    "ideal":         "#9467bd",    # purple
    "measured":      "#1f77b4",    # blue  (same as fundamental)
    "highlight":     "#e377c2",    # pink
}

# ---------------------------------------------------------------------------
#  Plot style settings
# ---------------------------------------------------------------------------
PLOT_STYLE: dict[str, object] = {
    "figure_width":    10,         # inches
    "figure_height":   6,          # inches
    "dpi":             150,
    "font_size":       10,
    "title_size":      13,
    "label_size":      11,
    "tick_size":       9,
    "legend_size":     9,
    "line_width":      1.2,
    "marker_size":     4,
    "grid_alpha":      0.35,
    "grid_style":      "--",
    "tight_layout":    True,
}
