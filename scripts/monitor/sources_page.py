from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCompleter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from monitor.ui_parts import page_header


class SourcesPage:
    def _build_camera_config_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addWidget(
            page_header(
                "Źródła obrazu",
                "Dodaj kamery, pliki wideo i strumienie, a następnie ustaw ich aktywność oraz maski.",
                "camera",
            )
        )

        table_box = self.sources_table_box = QGroupBox("Podłączone źródła")
        table_layout = QVBoxLayout(table_box)
        table_layout.setSpacing(10)
        table_heading = QHBoxLayout()
        table_intro = QLabel("Wybierz źródło, aby edytować maskę lub je usunąć.")
        table_intro.setObjectName("mutedText")
        self.sources_summary_label = QLabel("0 źródeł · 0 aktywnych")
        self.sources_summary_label.setObjectName("mutedText")
        table_heading.addWidget(table_intro, stretch=1)
        table_heading.addWidget(self.sources_summary_label)
        table_layout.addLayout(table_heading)

        self.source_search_edit = QLineEdit()
        self.source_search_edit.setObjectName("sourceSearch")
        self.source_search_edit.setPlaceholderText("Szukaj po nazwie, typie lub adresie…")
        self.source_search_edit.setClearButtonEnabled(True)
        self.source_search_edit.setAccessibleName("Szukaj źródła obrazu")
        self.source_search_edit.textChanged.connect(self._filter_source_rows)
        self.source_search_status = QLabel("Wszystkie źródła")
        self.source_search_status.setObjectName("mutedText")
        search_row = QHBoxLayout()
        search_row.addWidget(self.source_search_edit, stretch=1)
        search_row.addWidget(self.source_search_status)
        table_layout.addLayout(search_row)

        self.source_table = QTableWidget(0, 6)
        self.source_table.setHorizontalHeaderLabels(
            ["Nazwa", "Typ", "Adres lub plik", "Maska", "Losowy start", "Aktywne"]
        )
        self.source_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.source_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.source_table.setAlternatingRowColors(True)
        self.source_table.setObjectName("sourcesTable")
        self.source_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.source_table.verticalHeader().setVisible(False)
        self.source_table.verticalHeader().setDefaultSectionSize(30)
        self.source_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.source_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.source_table.setStyleSheet(
            "QTableWidget { font-size: 12px; }"
            "QHeaderView::section {"
            "font-size: 13px;"
            "font-weight: 600;"
            "padding: 6px;"
            "}"
        )

        header = self.source_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.source_table.setColumnWidth(0, 130)
        self.source_table.setColumnWidth(1, 100)
        self.source_table.setColumnWidth(3, 70)
        self.source_table.setColumnWidth(4, 115)
        self.source_table.setColumnWidth(5, 85)
        self._update_source_table_height()

        table_layout.addWidget(self.source_table)
        source_buttons = QHBoxLayout()
        remove_source_btn = self.remove_source_btn = QPushButton("Usuń wybrane źródło")
        remove_source_btn.setObjectName("dangerAction")
        remove_source_btn.clicked.connect(self._remove_selected_source)
        edit_mask_btn = self.edit_mask_btn = QPushButton("Edytuj maskę")
        edit_mask_btn.clicked.connect(self._open_source_mask_editor)
        save_source_btn = QPushButton("Zapisz konfigurację")
        self.source_table.itemSelectionChanged.connect(self._sync_source_actions)
        self._sync_source_actions()
        save_source_btn.clicked.connect(lambda: self._persist_config(show_message=True))
        source_buttons.addWidget(remove_source_btn)
        source_buttons.addWidget(edit_mask_btn)
        source_buttons.addStretch(1)
        source_buttons.addWidget(save_source_btn)
        table_layout.addLayout(source_buttons)

        layout.addWidget(table_box)

        add_box = QGroupBox("Dodaj nowe źródło")
        add_layout = QVBoxLayout(add_box)
        add_layout.setContentsMargins(12, 12, 12, 12)
        add_layout.setSpacing(7)
        self.source_type_tabs = QTabBar()
        self.source_type_tabs.setExpanding(False)
        self.source_type_tabs.setDrawBase(False)
        for label in ("Kamera USB", "Plik wideo", "Kamera sieciowa"):
            self.source_type_tabs.addTab(label)
        add_layout.addWidget(self.source_type_tabs)
        self.source_add_stack = QStackedWidget()
        self.source_add_stack.addWidget(self._build_add_camera_page())
        self.source_add_stack.addWidget(self._build_add_video_page())
        self.source_add_stack.addWidget(self._build_add_stream_page())
        add_layout.addWidget(self.source_add_stack)

        self.source_type_tabs.currentChanged.connect(self.source_add_stack.setCurrentIndex)
        self.source_type_tabs.currentChanged.connect(
            lambda: self.stream_show_credentials_checkbox.setChecked(False)
        )
        self.main_tabs.currentChanged.connect(lambda: self.stream_show_credentials_checkbox.setChecked(False))
        layout.insertWidget(1, add_box)
        layout.addStretch()
        return page

    def _filter_source_rows(self, _query: str | None = None) -> None:
        """Hide nonmatching rows without changing the source-to-row mapping."""
        if not hasattr(self, "source_table") or not hasattr(self, "source_search_edit"):
            return
        query = self.source_search_edit.text().strip().casefold()
        total = self.source_table.rowCount()
        visible = total
        if query or getattr(self, "_had_source_filter", False):
            for row in range(total):
                matches = not query or any(
                    query in item.text().casefold() for col in range(3)
                    if (item := self.source_table.item(row, col)) is not None
                )
                self.source_table.setRowHidden(row, not matches)
                visible -= int(not matches)
        self._had_source_filter = bool(query)
        if self.source_table.currentRow() >= 0 and self.source_table.isRowHidden(self.source_table.currentRow()):
            self.source_table.setCurrentCell(-1, -1)
        self.source_search_status.setText(
            f"Pokazano {visible} z {total} źródeł" if query else f"Wszystkie źródła: {total}"
        )

    def _sync_source_actions(self) -> None:
        selected = self.source_table.selectionModel().hasSelection()
        self.remove_source_btn.setEnabled(selected)
        self.edit_mask_btn.setEnabled(selected)

    def _build_add_camera_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.setEditable(True)
        self.camera_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.camera_combo.lineEdit().setPlaceholderText("Wyszukaj numer kamery…")
        camera_completer = QCompleter(self.camera_combo.model(), self.camera_combo)
        camera_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        camera_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.camera_combo.setCompleter(camera_completer)
        self.camera_combo.setToolTip("Wpisz numer kamery, aby szybciej znaleźć ją na liście.")
        refresh_btn = QPushButton("Odśwież")
        refresh_btn.clicked.connect(self._refresh_camera_list)
        refresh_btn.setToolTip("Wyszukaj podłączone kamery USB.")
        row.addWidget(self.camera_combo, stretch=1)
        row.addWidget(refresh_btn)
        layout.addLayout(row)

        self.camera_name_edit = QLineEdit()
        self.camera_name_edit.setPlaceholderText("Nazwa (opcjonalna)")
        layout.addWidget(self.camera_name_edit)

        add_btn = QPushButton("Dodaj kamerę")
        add_btn.setObjectName("primaryAction")
        add_btn.clicked.connect(self._add_camera_source)
        self.camera_add_btn = add_btn
        self.camera_combo.editTextChanged.connect(self._sync_camera_choice)
        self.camera_combo.currentIndexChanged.connect(self._sync_camera_choice)
        add_btn.setEnabled(False)
        add_row = QHBoxLayout()
        add_row.addWidget(add_btn)
        add_row.addStretch(1)
        layout.addLayout(add_row)

        layout.addStretch(1)
        if self.auto_scan_cameras_on_startup:
            self._refresh_camera_list()
        else:
            self.camera_combo.clear()
            self.camera_combo.addItem("Wybierz Odśwież, aby wyszukać kamery", -1)
        return page

    def _build_add_video_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        self.video_path_edit = QLineEdit()
        self.video_path_edit.setPlaceholderText("Ścieżka do pliku")
        self.video_path_edit.setToolTip("Wybierz lokalny plik wideo do analizy.")
        self.video_path_edit.textChanged.connect(self._update_video_duplicate_hint)
        browse_btn = QPushButton("Przeglądaj")
        browse_btn.clicked.connect(self._browse_video_file)
        row.addWidget(self.video_path_edit, stretch=1)
        row.addWidget(browse_btn)
        layout.addLayout(row)

        self.video_name_edit = QLineEdit()
        self.video_name_edit.setPlaceholderText("Nazwa (opcjonalna)")
        layout.addWidget(self.video_name_edit)

        self.video_random_start_checkbox = QCheckBox("Startuj od losowego momentu")
        self.video_random_start_checkbox.setToolTip(
            "Wybieraj losową pozycję początkową przy każdym otwarciu pliku."
        )
        layout.addWidget(self.video_random_start_checkbox)

        self.video_duplicate_label = QLabel("")
        self.video_duplicate_label.setStyleSheet("color: #f0b429;")
        self.video_duplicate_label.setVisible(False)
        layout.addWidget(self.video_duplicate_label)

        add_btn = QPushButton("Dodaj plik wideo")
        add_btn.setObjectName("primaryAction")
        add_btn.clicked.connect(self._add_video_source)
        add_row = QHBoxLayout()
        add_row.addWidget(add_btn)
        add_row.addStretch(1)
        layout.addLayout(add_row)

        layout.addStretch(1)
        return page

    def _build_add_stream_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)

        self.stream_url_edit = QLineEdit()
        self.stream_url_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.stream_url_edit.setPlaceholderText("rtsp://… lub https://…")
        self.stream_url_edit.setToolTip(
            "Adres RTSP lub HTTP(S). Dane logowania są ukryte podczas wpisywania."
        )
        stream_url_row = QHBoxLayout()
        stream_url_row.addWidget(self.stream_url_edit, stretch=1)
        self.stream_show_credentials_checkbox = QCheckBox("Pokaż adres")
        self.stream_show_credentials_checkbox.toggled.connect(
            lambda visible: self.stream_url_edit.setEchoMode(
                QLineEdit.EchoMode.Normal if visible else QLineEdit.EchoMode.Password
            )
        )
        stream_url_row.addWidget(self.stream_show_credentials_checkbox)
        layout.addLayout(stream_url_row)

        self.stream_name_edit = QLineEdit()
        self.stream_name_edit.setPlaceholderText("Nazwa (opcjonalna)")
        layout.addWidget(self.stream_name_edit)

        add_btn = QPushButton("Dodaj strumień")
        add_btn.setObjectName("primaryAction")
        add_btn.clicked.connect(self._add_stream_source)
        add_row = QHBoxLayout()
        add_row.addWidget(add_btn)
        add_row.addStretch(1)
        layout.addLayout(add_row)

        layout.addStretch(1)
        return page
