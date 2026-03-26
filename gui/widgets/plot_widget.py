"""Reusable matplotlib canvas widget for PySide6.

Provides :class:`PlotWidget`, an embeddable widget that bundles a
Matplotlib ``Figure``, its Qt-Agg canvas, and a ``NavigationToolbar2QT``
into a single ``QWidget`` with a vertical layout (toolbar on top, canvas
below).

Usage::

    from gui.widgets.plot_widget import PlotWidget

    pw = PlotWidget()
    ax = pw.get_axes()
    ax.plot([1, 2, 3], [4, 5, 6])
    pw.refresh()
"""

from __future__ import annotations

from typing import Optional

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from PySide6.QtWidgets import QWidget, QVBoxLayout, QSizePolicy

from core.config import PLOT_STYLE, COLORS


class PlotWidget(QWidget):
    """Embeddable matplotlib plot widget with navigation toolbar.

    Parameters
    ----------
    parent : QWidget or None
        Parent widget (default *None*).
    figsize : tuple of (float, float) or None
        Figure size in inches ``(width, height)``.  When *None* the
        defaults from :data:`core.config.PLOT_STYLE` are used.
    dpi : int or None
        Figure resolution.  When *None* the config default is used.
    tight_layout : bool
        Whether to enable Matplotlib tight-layout on the figure
        (default *True*).
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        figsize: Optional[tuple] = None,
        dpi: Optional[int] = None,
        tight_layout: bool = True,
    ) -> None:
        super().__init__(parent)

        # ---- resolve defaults from config --------------------------------
        if figsize is None:
            figsize = (
                PLOT_STYLE.get("figure_width", 10),
                PLOT_STYLE.get("figure_height", 6),
            )
        if dpi is None:
            dpi = PLOT_STYLE.get("dpi", 150)

        # ---- create Matplotlib objects -----------------------------------
        self._figure = Figure(figsize=figsize, dpi=dpi)
        if tight_layout:
            self._figure.set_tight_layout(True)

        self._canvas = FigureCanvasQTAgg(self._figure)
        self._canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._canvas.updateGeometry()

        self._toolbar = NavigationToolbar2QT(self._canvas, self)

        # ---- apply default plot styling ----------------------------------
        self._apply_style()

        # ---- layout: toolbar on top, canvas below ------------------------
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)
        self.setLayout(layout)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Clear all axes and reset the figure to a blank state."""
        self._figure.clear()
        self._canvas.draw_idle()

    def get_figure(self) -> Figure:
        """Return the underlying :class:`~matplotlib.figure.Figure`."""
        return self._figure

    def get_axes(self) -> Axes:
        """Return the current axes, creating a single subplot if needed.

        If the figure already has axes the first one is returned.
        Otherwise a new ``(1, 1, 1)`` subplot is added.
        """
        axes_list = self._figure.get_axes()
        if axes_list:
            return axes_list[0]
        ax = self._figure.add_subplot(1, 1, 1)
        self._style_axes(ax)
        return ax

    def refresh(self) -> None:
        """Redraw the canvas to reflect any changes to the figure."""
        self._figure.tight_layout()
        self._canvas.draw_idle()

    def add_subplot(self, rows: int, cols: int, index: int) -> Axes:
        """Add a subplot to the figure and return the new axes.

        Parameters
        ----------
        rows : int
            Number of subplot rows.
        cols : int
            Number of subplot columns.
        index : int
            1-based subplot index (same convention as
            ``Figure.add_subplot``).

        Returns
        -------
        matplotlib.axes.Axes
        """
        ax = self._figure.add_subplot(rows, cols, index)
        self._style_axes(ax)
        return ax

    def get_canvas(self) -> FigureCanvasQTAgg:
        """Return the raw canvas for advanced use-cases."""
        return self._canvas

    def get_toolbar(self) -> NavigationToolbar2QT:
        """Return the navigation toolbar."""
        return self._toolbar

    # ------------------------------------------------------------------
    #  Internal helpers
    # ------------------------------------------------------------------

    def _apply_style(self) -> None:
        """Apply global PLOT_STYLE settings to the figure."""
        bg = COLORS.get("background", "#f0f0f0")
        self._figure.set_facecolor(bg)

    def _style_axes(self, ax: Axes) -> None:
        """Apply consistent styling to a newly created axes."""
        font_size = PLOT_STYLE.get("font_size", 10)
        tick_size = PLOT_STYLE.get("tick_size", 9)
        grid_alpha = PLOT_STYLE.get("grid_alpha", 0.35)
        grid_style = PLOT_STYLE.get("grid_style", "--")
        grid_color = COLORS.get("grid", "#cccccc")

        ax.set_facecolor("#ffffff")
        ax.tick_params(axis="both", labelsize=tick_size)
        ax.grid(True, linestyle=grid_style, alpha=grid_alpha, color=grid_color)
