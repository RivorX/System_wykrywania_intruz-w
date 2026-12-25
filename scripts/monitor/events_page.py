from __future__ import annotations
from PyQt6.QtCore import QDate, Qt, QTime, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDateEdit,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QStackedLayout,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from monitor.widgets import VideoCanvas
from monitor.ui_parts import page_header, TimeField


class EventsPage:
    def _build_events_tab(self) -> QWidget:
        page = QWidget()
        self.events_tab_page = page
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        header = page_header("Zdarzenia", "Filtruj nagrania według czasu, kamery i trybu.", "history")
        layout.addWidget(header)

        filters_box = QGroupBox("Filtruj zdarzenia")
        filters_layout = QGridLayout(filters_box)
        filters_layout.setContentsMargins(14, 14, 14, 12)
        filters_layout.setHorizontalSpacing(10)
        filters_layout.setVerticalSpacing(9)

        self.events_period_combo = QComboBox()
        self.events_camera_combo = QComboBox()
        self._configure_events_camera_filter(self.events_camera_combo)
        self.events_mode_combo = QComboBox()
        self.events_mode_combo.addItem("Wszystkie tryby", "all")
        self.events_mode_combo.addItem("Tylko dzień", "day")
        self.events_mode_combo.addItem("Tylko noc", "night")

        self.events_exact_day_checkbox = QCheckBox("Wybrany dzień")
        self.events_exact_day_edit = QDateEdit()
        self.events_exact_day_edit.setCalendarPopup(True)
        self.events_exact_day_edit.setDisplayFormat("yyyy-MM-dd")
        self.events_exact_day_edit.setDate(QDate.currentDate())
        self.events_exact_day_edit.setKeyboardTracking(False)
        self.events_hour_filter_checkbox = QCheckBox("Konkretne godziny")
        self.events_hour_from_edit = TimeField()
        self.events_hour_from_edit.setDisplayFormat("HH:mm")
        self.events_hour_from_edit.setTime(QTime(0, 0))
        self.events_hour_from_edit.setKeyboardTracking(False)
        self.events_hour_to_edit = TimeField()
        self.events_hour_to_edit.setDisplayFormat("HH:mm")
        self.events_hour_to_edit.setTime(QTime(23, 59))
        self.events_hour_to_edit.setKeyboardTracking(False)

        filters_layout.addWidget(QLabel("Okres"), 0, 0)
        filters_layout.addWidget(self.events_period_combo, 0, 1)
        filters_layout.addWidget(QLabel("Kamera"), 0, 2)
        filters_layout.addWidget(self.events_camera_combo, 0, 3)
        filters_layout.addWidget(QLabel("Tryb"), 1, 0)
        filters_layout.addWidget(self.events_mode_combo, 1, 1)
        filters_layout.addWidget(self.events_exact_day_checkbox, 1, 2)
        filters_layout.addWidget(self.events_exact_day_edit, 1, 3)
        hours = QHBoxLayout()
        hours.setSpacing(12)
        hours.addWidget(self.events_hour_filter_checkbox)
        for label, field in (
            ("Od", self.events_hour_from_edit),
            ("Do", self.events_hour_to_edit),
        ):
            hours.addWidget(QLabel(label))
            hours.addWidget(field)
            field.setEnabled(False)
            self.events_hour_filter_checkbox.toggled.connect(field.setEnabled)
        self.events_exact_day_edit.setEnabled(False)
        self.events_exact_day_checkbox.toggled.connect(self.events_exact_day_edit.setEnabled)
        hours.addStretch()
        reset = QPushButton("Wyczyść filtry")
        reset.clicked.connect(self._reset_event_filters)
        hours.addWidget(reset)
        filters_layout.addLayout(hours, 2, 0, 1, 4)
        filters_layout.setColumnStretch(1, 1)
        filters_layout.setColumnStretch(3, 1)

        layout.addWidget(filters_box)

        self.events_table = QTableWidget(0, 7)
        self.events_table.setHorizontalHeaderLabels(
            ["Data", "Godzina", "Kamera", "Tryb", "Osoby", "Widoczność", "Plik"]
        )
        self.events_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.events_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.events_table.setAlternatingRowColors(True)
        self.events_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.events_table.verticalHeader().setVisible(False)
        self.events_table.itemSelectionChanged.connect(self._on_event_table_selection_changed)
        events_header = self.events_table.horizontalHeader()
        events_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        events_header.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.events_table.setColumnWidth(0, 118)
        self.events_table.setColumnWidth(1, 92)
        self.events_table.setColumnWidth(2, 170)
        self.events_table.setColumnWidth(3, 78)
        self.events_table.setColumnWidth(4, 68)
        self.events_table.setColumnWidth(5, 100)
        self.events_table.setMinimumHeight(140)
        self.events_table.setSortingEnabled(False)

        self.events_empty_label = QLabel()
        self.events_empty_label.setObjectName("archiveEmpty")
        self.events_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.events_empty_label.setWordWrap(True)
        self.events_empty_label.setText(
            "Brak zapisanych zdarzeń. Gdy detekcja coś zapisze, nagrania pojawią się tutaj."
        )
        table_host = QWidget()
        table_stack = QStackedLayout(table_host)
        self.events_stack = table_stack
        table_stack.setContentsMargins(0, 0, 0, 0)
        table_stack.addWidget(self.events_table)
        table_stack.addWidget(self.events_empty_label)
        table_stack.setCurrentIndex(1)

        self._events_filter_timer = QTimer(self)
        self._events_filter_timer.setSingleShot(True)
        self._events_filter_timer.timeout.connect(self._refresh_events_table)

        self.events_preview = VideoCanvas("event")
        self.events_preview.setObjectName("previewCanvas")
        self.events_preview.clicked.connect(self._noop_click)
        self.events_preview.right_clicked.connect(self._noop_click)
        self.events_preview.zoom_delta.connect(lambda _name, _delta: None)
        self.events_preview.pan_delta.connect(lambda _name, _dx, _dy: None)
        self.events_preview.empty_message = "Wybierz zdarzenie z listy, aby zobaczyć podgląd."
        self.events_preview.set_frame(None)
        self.events_preview.setMinimumHeight(140)

        self.events_status_label = QLabel("Zapisane zdarzenia: 0")
        self.events_status_label.setObjectName("mutedText")

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(table_host)
        splitter.addWidget(self.events_preview)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.setSizes([330, 220])

        controls = QHBoxLayout()
        refresh_btn = QPushButton("Odśwież")
        refresh_btn.clicked.connect(self._refresh_events_table)
        open_btn = self.events_open_btn = QPushButton("Odtwórz nagranie")
        open_btn.setObjectName("primaryAction")
        open_btn.clicked.connect(self._play_selected_event)
        self.events_table.itemDoubleClicked.connect(lambda _item: self._play_selected_event())
        self.events_external_btn = QPushButton("Otwórz w systemie")
        self.events_external_btn.clicked.connect(self._open_selected_event_file)
        clear_btn = self.events_clear_btn = QPushButton("Usuń wszystkie")
        clear_btn.setObjectName("dangerAction")
        clear_btn.clicked.connect(self._clear_all_events)
        self.events_table.itemSelectionChanged.connect(self._sync_event_actions)
        controls.addWidget(refresh_btn)
        controls.addWidget(open_btn)
        controls.addWidget(self.events_external_btn)
        controls.addWidget(clear_btn)
        self.events_show_more_btn = QPushButton("Pokaż starsze")
        self.events_show_more_btn.setToolTip("Dodaj kolejne starsze zdarzenia do listy")
        self.events_show_more_btn.clicked.connect(self._show_more_events)
        self.events_show_more_btn.setVisible(False)
        controls.addWidget(self.events_show_more_btn)
        controls.addStretch(1)
        header.layout().addWidget(self.events_status_label)

        self.events_period_combo.currentIndexChanged.connect(self._schedule_events_table_refresh)
        self.events_camera_combo.currentIndexChanged.connect(self._schedule_events_table_refresh)
        self.events_mode_combo.currentIndexChanged.connect(self._schedule_events_table_refresh)
        self.events_exact_day_checkbox.toggled.connect(self._schedule_events_table_refresh)
        self.events_exact_day_edit.dateChanged.connect(self._schedule_events_table_refresh)
        self.events_exact_day_edit.editingFinished.connect(self._schedule_events_table_refresh)
        self.events_hour_filter_checkbox.toggled.connect(self._schedule_events_table_refresh)
        self.events_hour_from_edit.timeChanged.connect(self._schedule_events_table_refresh)
        self.events_hour_to_edit.timeChanged.connect(self._schedule_events_table_refresh)
        self.events_hour_from_edit.editingFinished.connect(self._schedule_events_table_refresh)
        self.events_hour_to_edit.editingFinished.connect(self._schedule_events_table_refresh)

        layout.addWidget(splitter, stretch=1)
        layout.addLayout(controls)
        # Build the archive on first visit, after sources and saved filters are ready.
        self._archive_dirty = True
        self.events_open_btn.setEnabled(False)
        self.events_external_btn.setEnabled(False)
        self.events_clear_btn.setEnabled(False)
        return page

    @staticmethod
    def _configure_events_camera_filter(combo: QComboBox) -> None:
        combo.setEditable(True)
        combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        combo.setMaxVisibleItems(14)
        combo.setPlaceholderText("Wszystkie kamery")
        combo.lineEdit().setPlaceholderText("Szukaj kamery…")
        camera_completer = QCompleter(combo.model(), combo)
        camera_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        camera_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        combo.setCompleter(camera_completer)
        # A partial search is only a hint. Restore the actual filter on blur.
        combo.lineEdit().editingFinished.connect(
            lambda: combo.setEditText(combo.itemText(combo.currentIndex()))
        )
        combo.setToolTip("Wpisz fragment nazwy, aby znaleźć kamerę.")

    def _sync_event_actions(self):
        self.events_open_btn.setEnabled(self._get_selected_event_entry() is not None)
        self.events_external_btn.setEnabled(self.events_open_btn.isEnabled())
        self.events_clear_btn.setEnabled(bool(self.event_entries))

    def _reset_event_filters(self):
        for combo in (
            self.events_period_combo,
            self.events_camera_combo,
            self.events_mode_combo,
        ):
            combo.setCurrentIndex(0)
        self.events_exact_day_checkbox.setChecked(False)
        self.events_hour_filter_checkbox.setChecked(False)
        self.events_hour_from_edit.setTime(QTime(0, 0))
        self.events_hour_to_edit.setTime(QTime(23, 59))
        self.events_exact_day_edit.setDate(QDate.currentDate())
