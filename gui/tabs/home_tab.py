"""Home / welcome tab for the ADC/DAC Analysis Toolbox.

Displays toolbox title, description, quick-start guide, a demo-data
generation button, loaded-dataset list, and quick-link buttons to
other analysis tabs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QGroupBox,
    QScrollArea,
    QFrame,
    QSizePolicy,
    QGridLayout,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QTabWidget


class HomeTab(QWidget):
    """Welcome / overview tab shown when the application starts.

    Parameters
    ----------
    parent : QWidget
        The main window (must expose ``datasets``, ``add_dataset``,
        ``log``, and ``_on_generate_demo``).
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._parent = parent

        # Main scrollable layout
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setAlignment(Qt.AlignTop | Qt.AlignHCenter)
        layout.setSpacing(18)
        layout.setContentsMargins(40, 30, 40, 30)

        # ---- Title -----------------------------------------------------------
        title_label = QLabel("ADC/DAC Analysis Toolbox v1.0")
        title_font = QFont()
        title_font.setPointSize(22)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #1a5276;")
        layout.addWidget(title_label)

        # ---- Subtitle / description ------------------------------------------
        desc = QLabel(
            "A comprehensive toolkit for characterising ADC and DAC converters.\n"
            "Import measurement data or generate synthetic signals, then analyse\n"
            "time-domain waveforms, FFT spectra, static linearity, noise, and jitter."
        )
        desc.setAlignment(Qt.AlignCenter)
        desc.setWordWrap(True)
        desc_font = QFont()
        desc_font.setPointSize(11)
        desc.setFont(desc_font)
        desc.setStyleSheet("color: #34495e; margin-bottom: 10px;")
        layout.addWidget(desc)

        # ---- Horizontal separator --------------------------------------------
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep)

        # ---- Quick-start guide -----------------------------------------------
        guide_box = QGroupBox("Quick-Start Guide")
        guide_box.setStyleSheet(
            "QGroupBox { font-weight: bold; font-size: 12pt; "
            "border: 1px solid #bdc3c7; border-radius: 6px; "
            "margin-top: 12px; padding-top: 18px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 10px; }"
        )
        guide_layout = QVBoxLayout(guide_box)
        guide_layout.setContentsMargins(16, 12, 16, 12)

        steps = [
            ("1.", "Import Data", "Go to the Import tab to load a CSV/TXT file, or click "
             "\"Generate Demo Data\" below to create synthetic test signals."),
            ("2.", "Select a Dataset", "Each analysis tab has a dataset selector at the top-left. "
             "Choose the dataset you want to analyse."),
            ("3.", "Configure & Analyse", "Set analysis parameters (window type, frequency hints, "
             "etc.) and click \"Analyse\" to run the computation."),
            ("4.", "Review Results", "Examine plots, metrics, and formulas. Use the matplotlib "
             "toolbar to zoom, pan, and save figures."),
            ("5.", "Export / Report", "Export results to CSV or generate a PDF report from the "
             "Reports menu."),
        ]

        for num, heading, detail in steps:
            step_layout = QHBoxLayout()
            step_layout.setSpacing(8)

            num_label = QLabel(num)
            num_label.setFixedWidth(24)
            num_font = QFont()
            num_font.setBold(True)
            num_font.setPointSize(11)
            num_label.setFont(num_font)
            num_label.setStyleSheet("color: #2980b9;")
            num_label.setAlignment(Qt.AlignTop | Qt.AlignRight)
            step_layout.addWidget(num_label)

            text_layout = QVBoxLayout()
            text_layout.setSpacing(2)

            heading_label = QLabel(heading)
            heading_font = QFont()
            heading_font.setBold(True)
            heading_font.setPointSize(10)
            heading_label.setFont(heading_font)
            text_layout.addWidget(heading_label)

            detail_label = QLabel(detail)
            detail_label.setWordWrap(True)
            detail_label.setStyleSheet("color: #555; font-size: 10pt;")
            text_layout.addWidget(detail_label)

            step_layout.addLayout(text_layout, 1)
            guide_layout.addLayout(step_layout)

        layout.addWidget(guide_box)

        # ---- Generate Demo Data button ---------------------------------------
        demo_btn_layout = QHBoxLayout()
        demo_btn_layout.setAlignment(Qt.AlignCenter)

        self._demo_btn = QPushButton("  Generate Demo Data  ")
        self._demo_btn.setMinimumHeight(40)
        self._demo_btn.setMinimumWidth(220)
        self._demo_btn.setStyleSheet(
            "QPushButton {"
            "  background-color: #2980b9; color: white; font-size: 12pt;"
            "  font-weight: bold; border: none; border-radius: 6px;"
            "  padding: 8px 24px;"
            "}"
            "QPushButton:hover { background-color: #3498db; }"
            "QPushButton:pressed { background-color: #1f6fa5; }"
        )
        self._demo_btn.clicked.connect(self._on_generate_demo)
        demo_btn_layout.addWidget(self._demo_btn)
        layout.addLayout(demo_btn_layout)

        # ---- Loaded Datasets table -------------------------------------------
        ds_box = QGroupBox("Loaded Datasets")
        ds_box.setStyleSheet(
            "QGroupBox { font-weight: bold; font-size: 11pt; "
            "border: 1px solid #bdc3c7; border-radius: 6px; "
            "margin-top: 12px; padding-top: 18px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 10px; }"
        )
        ds_layout = QVBoxLayout(ds_box)
        ds_layout.setContentsMargins(10, 8, 10, 8)

        self._ds_table = QTableWidget(0, 5)
        self._ds_table.setHorizontalHeaderLabels([
            "Name", "Samples", "Fs (Hz)", "Bits", "Tone Freq (Hz)",
        ])
        self._ds_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self._ds_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._ds_table.setAlternatingRowColors(True)
        self._ds_table.horizontalHeader().setStretchLastSection(True)
        self._ds_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self._ds_table.setMaximumHeight(200)
        self._ds_table.setStyleSheet(
            "QTableWidget { font-size: 10pt; }"
            "QTableWidget::item:alternate { background-color: #f5f7fa; }"
        )
        ds_layout.addWidget(self._ds_table)

        self._no_ds_label = QLabel(
            "No datasets loaded. Import data or generate demo signals."
        )
        self._no_ds_label.setAlignment(Qt.AlignCenter)
        self._no_ds_label.setStyleSheet("color: #888; font-style: italic;")
        ds_layout.addWidget(self._no_ds_label)

        layout.addWidget(ds_box)

        # ---- Quick-link buttons ----------------------------------------------
        links_box = QGroupBox("Quick Links")
        links_box.setStyleSheet(
            "QGroupBox { font-weight: bold; font-size: 11pt; "
            "border: 1px solid #bdc3c7; border-radius: 6px; "
            "margin-top: 12px; padding-top: 18px; }"
            "QGroupBox::title { subcontrol-origin: margin; "
            "subcontrol-position: top left; padding: 2px 10px; }"
        )
        links_grid = QGridLayout(links_box)
        links_grid.setSpacing(10)
        links_grid.setContentsMargins(16, 8, 16, 12)

        link_btn_style = (
            "QPushButton {"
            "  background-color: #ecf0f1; color: #2c3e50; font-size: 10pt;"
            "  font-weight: bold; border: 1px solid #bdc3c7; border-radius: 5px;"
            "  padding: 10px 16px; min-width: 140px;"
            "}"
            "QPushButton:hover { background-color: #d5dbdb; border-color: #95a5a6; }"
            "QPushButton:pressed { background-color: #bdc3c7; }"
        )

        self._link_buttons: dict[str, QPushButton] = {}
        tab_links = [
            ("Import Data", "import_tab", 0, 0),
            ("Time Domain", "time_domain_tab", 0, 1),
            ("FFT Analysis", "fft_tab", 0, 2),
            ("ADC Static", "adc_static_tab", 1, 0),
            ("DAC Analysis", "dac_tab", 1, 1),
            ("Noise Analysis", "noise_tab", 1, 2),
        ]

        for text, tab_key, row, col in tab_links:
            btn = QPushButton(text)
            btn.setStyleSheet(link_btn_style)
            btn.clicked.connect(lambda checked, k=tab_key: self._jump_to_tab(k))
            links_grid.addWidget(btn, row, col)
            self._link_buttons[tab_key] = btn

        layout.addWidget(links_box)

        # ---- Spacer at bottom ------------------------------------------------
        layout.addStretch(1)

        scroll.setWidget(content)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.addWidget(scroll)
        self.setLayout(outer_layout)

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def refresh_datasets(self) -> None:
        """Repopulate the loaded-datasets table from ``parent.datasets``."""
        datasets = getattr(self._parent, "datasets", {})
        self._ds_table.setRowCount(0)

        if not datasets:
            self._no_ds_label.setVisible(True)
            self._ds_table.setVisible(False)
            return

        self._no_ds_label.setVisible(False)
        self._ds_table.setVisible(True)
        self._ds_table.setRowCount(len(datasets))

        for row, (name, ds) in enumerate(datasets.items()):
            self._ds_table.setItem(row, 0, QTableWidgetItem(name))
            self._ds_table.setItem(
                row, 1, QTableWidgetItem(f"{ds.num_samples:,}")
            )
            self._ds_table.setItem(
                row, 2, QTableWidgetItem(f"{ds.fs:,.0f}")
            )
            self._ds_table.setItem(
                row, 3, QTableWidgetItem(str(ds.nbits))
            )
            tone_str = f"{ds.tone_freq:,.1f}" if ds.tone_freq > 0 else "--"
            self._ds_table.setItem(row, 4, QTableWidgetItem(tone_str))

    # ------------------------------------------------------------------
    #  Slots
    # ------------------------------------------------------------------

    def _on_generate_demo(self) -> None:
        """Forward to the main window's demo-generation handler."""
        if hasattr(self._parent, "_on_generate_demo"):
            self._parent._on_generate_demo()

    def _jump_to_tab(self, tab_key: str) -> None:
        """Switch the main window's tab widget to the tab named *tab_key*.

        The main window is expected to keep a mapping ``tab_key -> index``
        or expose a ``QTabWidget`` that can be searched.
        """
        # Strategy 1: parent has a tab_indices dict
        if hasattr(self._parent, "tab_indices") and tab_key in self._parent.tab_indices:
            idx = self._parent.tab_indices[tab_key]
            tw = getattr(self._parent, "_tab_widget", None) or getattr(self._parent, "tab_widget", None)
            if tw is not None:
                tw.setCurrentIndex(idx)
            return

        # Strategy 2: search parent's QTabWidget children by objectName
        tw = getattr(self._parent, "_tab_widget", None) or getattr(self._parent, "tab_widget", None)
        if tw is not None:
            for i in range(tw.count()):
                widget = tw.widget(i)
                if widget is not None and getattr(widget, "tab_key", None) == tab_key:
                    tw.setCurrentIndex(i)
                    return
            # Strategy 3: match by tab text (case insensitive partial match)
            text_map = {
                "import_tab": "Import",
                "time_domain_tab": "Time Domain",
                "fft_tab": "FFT",
                "adc_static_tab": "ADC Static",
                "dac_tab": "DAC",
                "noise_tab": "Noise",
            }
            search_text = text_map.get(tab_key, tab_key)
            for i in range(tw.count()):
                if search_text.lower() in tw.tabText(i).lower():
                    tw.setCurrentIndex(i)
                    return
