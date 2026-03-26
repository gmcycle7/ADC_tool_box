"""Curve-fitting utilities for the ADC/DAC Analysis Toolbox.

Provides linear regression, polynomial fitting, and ideal-vs-measured
comparison with residual analysis and R-squared computation.
"""

from __future__ import annotations

import numpy as np

from core.data_model import AnalysisResult


# ---------------------------------------------------------------------------
#  Linear fit
# ---------------------------------------------------------------------------

def fit_linear(
    x: np.ndarray,
    y: np.ndarray,
    fit_range: tuple | None = None,
) -> AnalysisResult:
    """Fit a straight line to (x, y) data using least-squares regression.

    Parameters
    ----------
    x : ndarray, shape (N,)
        Independent variable.
    y : ndarray, shape (N,)
        Dependent variable (same length as *x*).
    fit_range : tuple of (x_min, x_max) or None
        If provided, only data points where ``x_min <= x <= x_max`` are
        used for fitting.  The full dataset is still returned in
        *plots_data* with the fit evaluated at every *x* value.

    Returns
    -------
    AnalysisResult
        Metrics: slope, intercept, residual_rms, max_residual, R_squared.
        Plots data: x, y, fit_line, residuals.

    Raises
    ------
    ValueError
        If arrays are mismatched or too short.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _validate_xy(x, y, min_points=2)

    # Select fitting range
    x_fit, y_fit, mask = _apply_range(x, y, fit_range)

    if x_fit.size < 2:
        raise ValueError(
            "Fewer than 2 points in the specified fit_range; "
            "cannot perform linear regression."
        )

    # Fit
    coeffs = np.polyfit(x_fit, y_fit, 1)  # [slope, intercept]
    slope = float(coeffs[0])
    intercept = float(coeffs[1])

    # Evaluate fit over the full x range
    fit_line = np.polyval(coeffs, x)

    # Residuals (full dataset)
    residuals = y - fit_line
    residual_rms = float(np.sqrt(np.mean(residuals ** 2)))
    max_residual = float(np.max(np.abs(residuals)))

    # R-squared (computed on the fitting subset)
    r_sq = _r_squared(y_fit, np.polyval(coeffs, x_fit))

    return AnalysisResult(
        name="Linear Fit",
        description=(
            f"y = {slope:.6g} * x + {intercept:.6g}  "
            f"(R^2 = {r_sq:.8f})"
        ),
        metrics={
            "slope": slope,
            "intercept": intercept,
            "residual_rms": residual_rms,
            "max_residual": max_residual,
            "R_squared": r_sq,
        },
        plots_data={
            "x": x,
            "y": y,
            "fit_line": fit_line,
            "residuals": residuals,
        },
        settings={
            "fit_range": fit_range,
            "degree": 1,
            "num_points_total": int(x.size),
            "num_points_fitted": int(x_fit.size),
        },
        formulas={
            "fit": "y = slope * x + intercept  (least-squares, degree 1)",
            "R_squared": "R^2 = 1 - SS_res / SS_tot, where "
                         "SS_res = sum((y - y_fit)^2), "
                         "SS_tot = sum((y - mean(y))^2)",
            "residual_rms": "RMS_residual = sqrt(mean(residuals^2))",
        },
    )


# ---------------------------------------------------------------------------
#  Polynomial fit
# ---------------------------------------------------------------------------

def fit_polynomial(
    x: np.ndarray,
    y: np.ndarray,
    degree: int = 3,
    fit_range: tuple | None = None,
) -> AnalysisResult:
    """Fit a polynomial of given *degree* to (x, y) data.

    Parameters
    ----------
    x : ndarray, shape (N,)
        Independent variable.
    y : ndarray, shape (N,)
        Dependent variable (same length as *x*).
    degree : int
        Polynomial degree (default 3).
    fit_range : tuple of (x_min, x_max) or None
        If provided, restricts the fitting domain (see :func:`fit_linear`).

    Returns
    -------
    AnalysisResult
        Metrics: coefficients, residual_rms, max_residual, R_squared.
        Plots data: x, y, fit_curve, residuals.

    Raises
    ------
    ValueError
        If arrays are mismatched or too short for the requested degree.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _validate_xy(x, y, min_points=degree + 1)

    x_fit, y_fit, mask = _apply_range(x, y, fit_range)

    if x_fit.size < degree + 1:
        raise ValueError(
            f"Need at least {degree + 1} points for a degree-{degree} "
            f"polynomial, but only {x_fit.size} points are in the "
            f"specified fit_range."
        )

    # Fit
    coeffs = np.polyfit(x_fit, y_fit, degree)

    # Evaluate over full range
    fit_curve = np.polyval(coeffs, x)

    # Residuals
    residuals = y - fit_curve
    residual_rms = float(np.sqrt(np.mean(residuals ** 2)))
    max_residual = float(np.max(np.abs(residuals)))

    # R-squared on the fitted subset
    r_sq = _r_squared(y_fit, np.polyval(coeffs, x_fit))

    # Format coefficients as a readable list (highest degree first)
    coeff_list = [float(c) for c in coeffs]

    return AnalysisResult(
        name=f"Polynomial Fit (degree {degree})",
        description=(
            f"Degree-{degree} polynomial fit, "
            f"R^2 = {r_sq:.8f}, "
            f"RMS residual = {residual_rms:.6g}."
        ),
        metrics={
            "coefficients": coeff_list,
            "degree": degree,
            "residual_rms": residual_rms,
            "max_residual": max_residual,
            "R_squared": r_sq,
        },
        plots_data={
            "x": x,
            "y": y,
            "fit_curve": fit_curve,
            "residuals": residuals,
        },
        settings={
            "degree": degree,
            "fit_range": fit_range,
            "num_points_total": int(x.size),
            "num_points_fitted": int(x_fit.size),
        },
        formulas={
            "fit": (
                f"y = sum_{{k=0}}^{{{degree}}} c_k * x^k  "
                f"(least-squares, degree {degree})"
            ),
            "R_squared": "R^2 = 1 - SS_res / SS_tot",
            "residual_rms": "RMS_residual = sqrt(mean(residuals^2))",
        },
    )


# ---------------------------------------------------------------------------
#  Ideal vs. measured comparison
# ---------------------------------------------------------------------------

def compare_ideal_vs_measured(
    ideal: np.ndarray,
    measured: np.ndarray,
) -> AnalysisResult:
    """Compare measured data against an ideal reference.

    Parameters
    ----------
    ideal : ndarray, shape (N,)
        Ideal / expected values.
    measured : ndarray, shape (N,)
        Measured / actual values (same length as *ideal*).

    Returns
    -------
    AnalysisResult
        Metrics: max_error, rms_error, mean_error, min_error, max_abs_error.
        Plots data: ideal, measured, error.
    """
    ideal = np.asarray(ideal, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)

    if ideal.size != measured.size:
        raise ValueError(
            f"ideal and measured must have the same length "
            f"({ideal.size} vs {measured.size})."
        )
    if ideal.size == 0:
        raise ValueError("Arrays must not be empty.")

    error = measured - ideal

    max_error = float(np.max(error))
    min_error = float(np.min(error))
    mean_error = float(np.mean(error))
    rms_error = float(np.sqrt(np.mean(error ** 2)))
    max_abs_error = float(np.max(np.abs(error)))

    return AnalysisResult(
        name="Ideal vs. Measured Comparison",
        description=(
            f"RMS error = {rms_error:.6g}, "
            f"max |error| = {max_abs_error:.6g}, "
            f"mean error = {mean_error:.6g}."
        ),
        metrics={
            "max_error": max_error,
            "min_error": min_error,
            "mean_error": mean_error,
            "rms_error": rms_error,
            "max_abs_error": max_abs_error,
        },
        plots_data={
            "ideal": ideal,
            "measured": measured,
            "error": error,
        },
        settings={
            "num_points": int(ideal.size),
        },
        formulas={
            "error": "error[k] = measured[k] - ideal[k]",
            "rms_error": "RMS_error = sqrt(mean(error^2))",
            "mean_error": "mean_error = mean(error)",
            "max_abs_error": "max_abs_error = max(|error|)",
        },
    )


# ---------------------------------------------------------------------------
#  Internal helpers
# ---------------------------------------------------------------------------

def _validate_xy(
    x: np.ndarray,
    y: np.ndarray,
    min_points: int = 2,
) -> None:
    """Validate that *x* and *y* are compatible 1-D arrays."""
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1-D arrays.")
    if x.size != y.size:
        raise ValueError(
            f"x and y must have the same length ({x.size} vs {y.size})."
        )
    if x.size < min_points:
        raise ValueError(
            f"At least {min_points} data points are required, "
            f"but only {x.size} provided."
        )


def _apply_range(
    x: np.ndarray,
    y: np.ndarray,
    fit_range: tuple | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_sub, y_sub, boolean_mask) restricted to *fit_range*.

    If *fit_range* is ``None`` the full arrays are returned.
    """
    if fit_range is None:
        mask = np.ones(x.size, dtype=bool)
    else:
        x_min, x_max = fit_range
        mask = (x >= x_min) & (x <= x_max)

    return x[mask], y[mask], mask


def _r_squared(y_actual: np.ndarray, y_predicted: np.ndarray) -> float:
    """Compute R-squared (coefficient of determination).

    Parameters
    ----------
    y_actual : ndarray
        Observed values used in the fit.
    y_predicted : ndarray
        Fitted values at the same points.

    Returns
    -------
    float
        R^2 value.  Returns 1.0 if all *y_actual* values are identical
        (SS_tot == 0) to avoid division by zero.
    """
    ss_res = float(np.sum((y_actual - y_predicted) ** 2))
    ss_tot = float(np.sum((y_actual - np.mean(y_actual)) ** 2))
    if ss_tot == 0.0:
        return 1.0
    return 1.0 - ss_res / ss_tot
