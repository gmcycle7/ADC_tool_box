"""Main application window for the ADC/DAC Analysis Toolbox.

Provides :class:`MainWindow`, the top-level ``QMainWindow`` that hosts
the tab panel, shared dataset store, status bar, menu bar, and the
docked log console.

Launch::

    import sys
    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow

    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
"""

from __future__ import annotations

import sys
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QAction, QIcon, QFont
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QTabWidget,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QFileDialog,
    QMessageBox,
    QDockWidget,
    QStatusBar,
    QMenuBar,
    QSizePolicy,
    QComboBox,
)

from core.data_model import DataSet, AnalysisResult
from gui.widgets.log_console import LogConsole


def _import_io_module(module_name: str):
    """Import a module from the project's ``io`` package by file path.

    The project-level ``io/`` package shadows Python's built-in ``io``
    module, so standard ``from io.xxx import yyy`` fails.  This helper
    uses :mod:`importlib.util` to load the module directly from its
    file path on disk.
    """
    import importlib.util
    import os

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(project_root, "io", f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(
        f"io_{module_name}", file_path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

# ---------------------------------------------------------------------------
#  Version string
# ---------------------------------------------------------------------------
APP_TITLE = "ADC/DAC Analysis Toolbox v1.0"
APP_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
#  Placeholder tab used when a real tab module has not been written yet
# ---------------------------------------------------------------------------
class PlaceholderTab(QWidget):
    """Temporary stand-in for tabs that have not been implemented yet."""

    def __init__(self, name: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        title = QLabel(f"{name}")
        title.setFont(QFont("Segoe UI", 16, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #555555;")

        subtitle = QLabel("Coming Soon")
        subtitle.setFont(QFont("Segoe UI", 11))
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet("color: #999999;")

        desc = QLabel(
            "This analysis module is under development.\n"
            "It will appear here once the tab is implemented."
        )
        desc.setFont(QFont("Segoe UI", 9))
        desc.setAlignment(Qt.AlignCenter)
        desc.setStyleSheet("color: #aaaaaa;")
        desc.setWordWrap(True)

        layout.addStretch(1)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(20)
        layout.addWidget(desc)
        layout.addStretch(2)


# ---------------------------------------------------------------------------
#  Safe tab imports -- fall back to PlaceholderTab for each missing module
# ---------------------------------------------------------------------------

def _import_tab(module_path: str, class_name: str, display_name: str):
    """Try to import *class_name* from *module_path*.

    Returns the class on success or a factory that creates a
    :class:`PlaceholderTab` on failure.
    """
    try:
        mod = __import__(module_path, fromlist=[class_name])
        return getattr(mod, class_name)
    except Exception:
        # Return a factory that creates a placeholder with the right name
        def _factory(parent=None, _n=display_name):
            return PlaceholderTab(_n, parent)
        return _factory


# Import each tab module -- order matches the tab bar
HomeTab = _import_tab("gui.tabs.home_tab", "HomeTab", "Home")
ImportTab = _import_tab("gui.tabs.import_tab", "ImportTab", "Import Data")
TimeDomainTab = _import_tab("gui.tabs.time_domain_tab", "TimeDomainTab", "Time Domain")
FFTTab = _import_tab("gui.tabs.fft_tab", "FFTTab", "FFT / Dynamic")
ADCStaticTab = _import_tab("gui.tabs.adc_static_tab", "ADCStaticTab", "ADC Static")
DACTab = _import_tab("gui.tabs.dac_tab", "DACTab", "DAC Analysis")
NoiseTab = _import_tab("gui.tabs.noise_tab", "NoiseTab", "Noise")
JitterTab = _import_tab("gui.tabs.jitter_tab", "JitterTab", "Jitter")
CurveFitTab = _import_tab("gui.tabs.curve_fit_tab", "CurveFitTab", "Curve Fit")
PreprocessTab = _import_tab("gui.tabs.preprocess_tab", "PreprocessTab", "Preprocess")
ReportTab = _import_tab("gui.tabs.report_tab", "ReportTab", "Report")


# ---------------------------------------------------------------------------
#  Main Window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """Main application window for the ADC/DAC Analysis Toolbox.

    Hosts:
    * A **tab widget** with 11 analysis panels.
    * A **shared dataset store** (``self.datasets``) accessible by all tabs.
    * A dockable **log console** at the bottom.
    * A **menu bar** (File, Tools, Help).
    * A **status bar** showing current dataset information.
    """

    def __init__(self) -> None:
        super().__init__()

        # ---- window properties -------------------------------------------
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 900)
        self.setMinimumSize(900, 600)

        # ---- shared application state ------------------------------------
        self.datasets: Dict[str, DataSet] = {}
        self.current_dataset: Optional[DataSet] = None
        self.results: List[AnalysisResult] = []

        # ---- build UI ----------------------------------------------------
        self._create_menu_bar()
        self._create_status_bar()
        self._create_central_widget()
        self._create_log_dock()

        # ---- post-init ---------------------------------------------------
        self.log("Application started.", level="success")
        self.log(f"{APP_TITLE} ready.  Use Tools > Generate Demo Data to get started.")

    # ==================================================================
    #  UI construction
    # ==================================================================

    def _create_central_widget(self) -> None:
        """Build the central tab widget and instantiate all tabs."""
        self._tab_widget = QTabWidget()
        self._tab_widget.setTabPosition(QTabWidget.North)
        self._tab_widget.setDocumentMode(True)
        self._tab_widget.setMovable(False)

        # Style the tab bar for better readability
        self._tab_widget.setStyleSheet(
            "QTabBar::tab {"
            "  min-width: 90px; padding: 6px 14px;"
            "  font-size: 10pt;"
            "}"
        )

        # Instantiate tabs (order matters -- matches the spec)
        self._tabs: list[tuple[str, QWidget]] = [
            ("Home",          HomeTab(parent=self)),
            ("Import",        ImportTab(parent=self)),
            ("Time Domain",   TimeDomainTab(parent=self)),
            ("FFT / Dynamic", FFTTab(parent=self)),
            ("ADC Static",    ADCStaticTab(parent=self)),
            ("DAC Analysis",  DACTab(parent=self)),
            ("Noise",         NoiseTab(parent=self)),
            ("Jitter",        JitterTab(parent=self)),
            ("Curve Fit",     CurveFitTab(parent=self)),
            ("Preprocess",    PreprocessTab(parent=self)),
            ("Report",        ReportTab(parent=self)),
        ]

        for label, widget in self._tabs:
            self._tab_widget.addTab(widget, label)

        self.setCentralWidget(self._tab_widget)

        # Refresh the active tab whenever the user switches
        self._tab_widget.currentChanged.connect(self._on_tab_changed)

    def _create_menu_bar(self) -> None:
        """Create File, Tools, and Help menus."""
        menu_bar = self.menuBar()

        # ---- File menu ---------------------------------------------------
        file_menu = menu_bar.addMenu("&File")

        import_action = QAction("&Import Data...", self)
        import_action.setShortcut("Ctrl+O")
        import_action.setStatusTip("Import data from a file")
        import_action.triggered.connect(self._on_import_file)
        file_menu.addAction(import_action)

        export_action = QAction("&Export Results...", self)
        export_action.setShortcut("Ctrl+S")
        export_action.setStatusTip("Export analysis results to CSV")
        export_action.triggered.connect(self._on_export_results)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.setStatusTip("Exit the application")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        # ---- Tools menu --------------------------------------------------
        tools_menu = menu_bar.addMenu("&Tools")

        demo_action = QAction("&Generate Demo Data", self)
        demo_action.setShortcut("Ctrl+G")
        demo_action.setStatusTip("Generate synthetic demo datasets")
        demo_action.triggered.connect(self._on_generate_demo)
        tools_menu.addAction(demo_action)

        tools_menu.addSeparator()

        clear_log_action = QAction("Clear &Log", self)
        clear_log_action.setStatusTip("Clear the log console")
        clear_log_action.triggered.connect(self._on_clear_log)
        tools_menu.addAction(clear_log_action)

        clear_data_action = QAction("Clear All &Datasets", self)
        clear_data_action.setStatusTip("Remove all loaded datasets")
        clear_data_action.triggered.connect(self._on_clear_datasets)
        tools_menu.addAction(clear_data_action)

        # ---- Help menu ---------------------------------------------------
        help_menu = menu_bar.addMenu("&Help")

        about_action = QAction("&About", self)
        about_action.setStatusTip("About this application")
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)

    def _create_status_bar(self) -> None:
        """Create the status bar with a dataset selector and info labels."""
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)

        # Dataset selector combo box in the status bar
        self._dataset_selector_label = QLabel(" Dataset: ")
        self._dataset_selector_label.setStyleSheet("font-weight: bold;")
        self._status_bar.addPermanentWidget(self._dataset_selector_label)

        self._dataset_selector = QComboBox()
        self._dataset_selector.setMinimumWidth(200)
        self._dataset_selector.setStatusTip("Select the active dataset")
        self._dataset_selector.currentTextChanged.connect(
            self._on_dataset_selected
        )
        self._status_bar.addPermanentWidget(self._dataset_selector)

        # Info label
        self._dataset_info_label = QLabel("  No dataset loaded")
        self._dataset_info_label.setStyleSheet("color: #666666;")
        self._status_bar.addPermanentWidget(self._dataset_info_label)

        self._status_bar.showMessage("Ready")

    def _create_log_dock(self) -> None:
        """Create the bottom-docked log console."""
        self._log_console = LogConsole(parent=self)

        dock = QDockWidget("Log Console", self)
        dock.setWidget(self._log_console)
        dock.setAllowedAreas(Qt.BottomDockWidgetArea | Qt.TopDockWidgetArea)
        dock.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)

        # Set a reasonable initial height for the dock
        self._log_console.setMaximumHeight(200)

    # ==================================================================
    #  Public API -- used by tabs
    # ==================================================================

    def add_dataset(self, dataset: DataSet) -> None:
        """Add a dataset to the shared store and notify all tabs.

        If a dataset with the same name already exists a numeric suffix
        is appended to make the name unique.

        Parameters
        ----------
        dataset : DataSet
            The dataset to register.
        """
        # Ensure unique name
        base_name = dataset.name
        name = base_name
        counter = 1
        while name in self.datasets:
            counter += 1
            name = f"{base_name} ({counter})"
        dataset.name = name

        self.datasets[name] = dataset
        self.current_dataset = dataset

        # Update the selector
        self._dataset_selector.blockSignals(True)
        self._dataset_selector.addItem(name)
        self._dataset_selector.setCurrentText(name)
        self._dataset_selector.blockSignals(False)

        self.update_status_bar()
        self._notify_tabs_dataset_changed()

        self.log(
            f"Dataset added: '{name}' "
            f"({dataset.num_samples} samples, "
            f"fs={dataset.fs / 1e3:.1f} kHz, "
            f"{dataset.nbits}-bit)",
            level="success",
        )

    def remove_dataset(self, name: str) -> None:
        """Remove a dataset from the store by name."""
        if name not in self.datasets:
            return

        del self.datasets[name]

        # Update selector
        idx = self._dataset_selector.findText(name)
        if idx >= 0:
            self._dataset_selector.removeItem(idx)

        # Update current dataset
        if self.current_dataset and self.current_dataset.name == name:
            if self.datasets:
                first_name = next(iter(self.datasets))
                self.current_dataset = self.datasets[first_name]
                self._dataset_selector.setCurrentText(first_name)
            else:
                self.current_dataset = None

        self.update_status_bar()
        self._notify_tabs_dataset_changed()
        self.log(f"Dataset removed: '{name}'")

    def get_current_dataset(self) -> Optional[DataSet]:
        """Return the currently selected dataset, or *None*."""
        return self.current_dataset

    def get_dataset_names(self) -> List[str]:
        """Return a sorted list of all loaded dataset names."""
        return sorted(self.datasets.keys())

    def add_result(self, result: AnalysisResult) -> None:
        """Store an analysis result and log its summary."""
        self.results.append(result)
        self.log(
            f"Analysis result stored: '{result.name}' "
            f"({len(result.metrics)} metrics)",
            level="success",
        )

    def update_status_bar(self) -> None:
        """Update the status bar with current dataset information."""
        ds = self.current_dataset
        if ds is None:
            self._dataset_info_label.setText("  No dataset loaded")
            self._status_bar.showMessage("Ready -- no dataset loaded")
            return

        info = (
            f"  Samples: {ds.num_samples:,}  |  "
            f"fs: {ds.fs / 1e3:.1f} kHz  |  "
            f"{ds.nbits}-bit  |  "
            f"Duration: {ds.duration * 1e3:.2f} ms"
        )
        if ds.tone_freq > 0:
            info += f"  |  Tone: {ds.tone_freq / 1e3:.2f} kHz"

        self._dataset_info_label.setText(info)
        self._status_bar.showMessage(f"Active: {ds.name}")

    def log(self, message: str, level: str = "info") -> None:
        """Log a message to the console dock.

        Parameters
        ----------
        message : str
            Message text.
        level : str
            ``"info"``, ``"warning"``, ``"error"``, ``"success"``,
            or ``"debug"``.
        """
        if hasattr(self, "_log_console"):
            self._log_console.log(message, level=level)

    # ==================================================================
    #  Menu action slots
    # ==================================================================

    @Slot()
    def _on_import_file(self) -> None:
        """Open a file dialog and import the selected file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Import Data File",
            "",
            "All Supported (*.csv *.txt *.tsv *.dat *.xls *.xlsx);;"
            "CSV Files (*.csv);;"
            "Text Files (*.txt *.tsv *.dat);;"
            "Excel Files (*.xls *.xlsx);;"
            "All Files (*)",
        )
        if not filepath:
            return

        try:
            _data_import = _import_io_module("data_import")
            auto_import = _data_import.auto_import

            self.log(f"Importing: {filepath} ...")
            dataset = auto_import(filepath)
            self.add_dataset(dataset)
            # Switch to the Import tab if it exists
            self._tab_widget.setCurrentIndex(1)
        except Exception as exc:
            self.log(f"Import failed: {exc}", level="error")
            QMessageBox.warning(
                self, "Import Error", f"Could not import file:\n{exc}"
            )

    @Slot()
    def _on_export_results(self) -> None:
        """Export analysis results to a CSV file."""
        if not self.results:
            QMessageBox.information(
                self, "No Results", "No analysis results to export."
            )
            return

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Results",
            "analysis_results.csv",
            "CSV Files (*.csv);;All Files (*)",
        )
        if not filepath:
            return

        try:
            _data_export = _import_io_module("data_export")
            export_csv = _data_export.export_csv

            # Export the most recent result
            result = self.results[-1]
            export_csv(result, filepath)
            self.log(
                f"Exported '{result.name}' to {filepath}", level="success"
            )
        except Exception as exc:
            self.log(f"Export failed: {exc}", level="error")
            QMessageBox.warning(
                self, "Export Error", f"Could not export results:\n{exc}"
            )

    @Slot()
    def _on_generate_demo(self) -> None:
        """Generate synthetic demo datasets and add them to the store."""
        self.log("Generating demo datasets ...", level="info")
        self._log_console.log_separator()

        try:
            from demo.generators import (
                generate_sine_wave,
                generate_adc_output,
                generate_noise_signal,
                generate_clock_signal,
            )

            # 1. Clean sine wave (continuous)
            ds_sine = generate_sine_wave(
                fs=1e6, freq=10e3, amplitude=0.9,
                num_samples=8192, noise_rms=0.001,
                num_harmonics=3,
            )
            self.add_dataset(ds_sine)

            # 2. Realistic ADC output (quantised codes)
            ds_adc = generate_adc_output(
                fs=2e6, freq=50e3, amplitude=0.95,
                num_samples=65536, nbits=12,
                noise_lsb=0.5, num_harmonics=5,
            )
            self.add_dataset(ds_adc)

            # 3. Noise signal with 1/f component
            ds_noise = generate_noise_signal(
                fs=1e6, duration=0.01,
                white_noise_rms=1e-3,
                flicker_corner=1e3, flicker_amplitude=1e-3,
            )
            self.add_dataset(ds_noise)

            # 4. Clock signal with jitter
            ds_clock = generate_clock_signal(
                fs=1e9, freq=100e6,
                num_periods=1000, jitter_rms_ps=5.0,
            )
            self.add_dataset(ds_clock)

            self._log_console.log_separator()
            self.log(
                f"Demo data generation complete: "
                f"{len(self.datasets)} dataset(s) loaded.",
                level="success",
            )

        except Exception as exc:
            self.log(f"Demo generation failed: {exc}", level="error")
            QMessageBox.warning(
                self,
                "Generation Error",
                f"Could not generate demo data:\n{exc}",
            )

    @Slot()
    def _on_clear_log(self) -> None:
        """Clear the log console."""
        self._log_console.clear_log()

    @Slot()
    def _on_clear_datasets(self) -> None:
        """Remove all loaded datasets after user confirmation."""
        if not self.datasets:
            return

        reply = QMessageBox.question(
            self,
            "Confirm Clear",
            f"Remove all {len(self.datasets)} dataset(s)?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self.datasets.clear()
        self.current_dataset = None
        self.results.clear()

        self._dataset_selector.blockSignals(True)
        self._dataset_selector.clear()
        self._dataset_selector.blockSignals(False)

        self.update_status_bar()
        self._notify_tabs_dataset_changed()
        self.log("All datasets cleared.", level="warning")

    @Slot()
    def _on_about(self) -> None:
        """Show the About dialog."""
        QMessageBox.about(
            self,
            f"About {APP_TITLE}",
            f"<h2>{APP_TITLE}</h2>"
            f"<p>Version {APP_VERSION}</p>"
            "<p>A comprehensive toolbox for ADC and DAC characterisation "
            "and analysis.</p>"
            "<p>Built with Python, PySide6, NumPy, and Matplotlib.</p>"
            "<hr/>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>Time domain analysis</li>"
            "<li>FFT / dynamic performance (SFDR, SNDR, THD, ENOB)</li>"
            "<li>ADC static analysis (DNL, INL, histogram)</li>"
            "<li>DAC static and dynamic characterisation</li>"
            "<li>Noise analysis (PSD, 1/f, integrated noise)</li>"
            "<li>Jitter analysis (period, C2C, TIE)</li>"
            "<li>Curve fitting (linear, polynomial)</li>"
            "<li>Signal preprocessing</li>"
            "<li>Report generation</li>"
            "</ul>",
        )

    # ==================================================================
    #  Internal helpers
    # ==================================================================

    @Slot(str)
    def _on_dataset_selected(self, name: str) -> None:
        """Handle user changing the active dataset in the status bar."""
        if name and name in self.datasets:
            self.current_dataset = self.datasets[name]
            self.update_status_bar()
            self._notify_tabs_dataset_changed()

    @Slot(int)
    def _on_tab_changed(self, index: int) -> None:
        """Refresh the newly activated tab's dataset selector if it has one."""
        if 0 <= index < len(self._tabs):
            _, widget = self._tabs[index]
            # If the tab has an on_activated() method, call it
            if hasattr(widget, "on_activated"):
                try:
                    widget.on_activated()
                except Exception as exc:
                    self.log(
                        f"Tab activation error: {exc}", level="error"
                    )

    def _notify_tabs_dataset_changed(self) -> None:
        """Notify all tabs that the dataset list or selection has changed.

        Tabs that implement ``on_datasets_changed()`` or ``refresh_datasets()``
        will be called.
        """
        for _, widget in self._tabs:
            for method_name in ("on_datasets_changed", "refresh_datasets"):
                if hasattr(widget, method_name):
                    try:
                        getattr(widget, method_name)()
                    except Exception:
                        pass  # silently ignore -- tab may not be ready

    def closeEvent(self, event) -> None:
        """Confirm quit and perform cleanup."""
        reply = QMessageBox.question(
            self,
            "Confirm Quit",
            "Are you sure you want to quit?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            event.accept()
        else:
            event.ignore()


# ---------------------------------------------------------------------------
#  Standalone entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Launch the ADC/DAC Analysis Toolbox."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    # Global application style
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
