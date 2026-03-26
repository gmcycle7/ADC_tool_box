"""Reusable GUI widgets for the ADC/DAC Analysis Toolbox.

Exports
-------
PlotWidget        -- Embeddable matplotlib canvas with navigation toolbar.
DataPreviewTable  -- QTableWidget for tabular data previews.
LogConsole        -- Read-only text console for log messages.
"""

from gui.widgets.plot_widget import PlotWidget
from gui.widgets.data_table import DataPreviewTable
from gui.widgets.log_console import LogConsole

__all__ = ["PlotWidget", "DataPreviewTable", "LogConsole"]
