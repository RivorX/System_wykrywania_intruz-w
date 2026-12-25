from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QMenu,
    QSizePolicy,
    QScrollArea,
    QCheckBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from monitor.common import UNIFORM_COLOR_TOLERANCE_MIN, UNIFORM_COLOR_TOLERANCE_MAX
from monitor.widgets import UniformPreviewWidget
from monitor.ui_parts import page_header, DecimalField, IntegerField


class SettingsPage:
    def _build_settings_tab(self) -> QWidget:
        page = QWidget()
        root_layout = QVBoxLayout(page)
        root_layout.setContentsMargins(18, 16, 18, 16)
        root_layout.setSpacing(10)
        header = page_header("Ustawienia", "Modele, reguły wykrywania i zapis nagrań.", "settings")
        self.settings_unsaved_label = QLabel("Niezapisane zmiany")
        self.settings_unsaved_label.setObjectName("unsavedStatus")
        self.settings_unsaved_label.hide()
        profiles = QPushButton("Profile")
        profiles.setObjectName("profiles")
        menu = QMenu(profiles)
        menu.addAction("Wczytaj profil…", self._load_settings_preset)
        menu.addAction("Zapisz profil…", self._save_settings_preset)
        menu.addSeparator()
        menu.addAction("Przywróć ustawienia domyślne", self._reset_settings_to_defaults)
        profiles.setMenu(menu)
        self.settings_apply_btn = QPushButton("Zapisz zmiany")
        self.settings_apply_btn.setObjectName("primaryAction")
        self.settings_apply_btn.clicked.connect(self._confirm_and_save_settings)
        header.layout().addWidget(self.settings_unsaved_label)
        header.layout().addWidget(profiles)
        header.layout().addWidget(self.settings_apply_btn)
        root_layout.addWidget(header)

        def _make_toggle_row(label: str) -> tuple[QWidget, QCheckBox]:
            toggle = QCheckBox(label)
            return toggle, toggle

        security_box = QGroupBox("Progi alarmu — dzień i noc")
        security_grid = QGridLayout(security_box)

        self.security_mode_combo = QComboBox()
        self.security_mode_combo.addItem("Automatyczny według godzin", "auto")
        self.security_mode_combo.addItem("Zawsze dzień", "day")
        self.security_mode_combo.addItem("Zawsze noc", "night")

        self.night_start_spin = IntegerField()
        self.night_start_spin.setRange(0, 23)
        self.night_end_spin = IntegerField()
        self.night_end_spin.setRange(0, 23)

        self.day_threshold_spin = IntegerField()
        self.day_threshold_spin.setRange(1, 99)
        self.night_threshold_spin = IntegerField()
        self.night_threshold_spin.setRange(1, 99)

        security_grid.addWidget(QLabel("Tryb pracy:"), 0, 0)
        security_grid.addWidget(self.security_mode_combo, 0, 1)
        security_grid.addWidget(QLabel("Noc od (godzina):"), 1, 0)
        security_grid.addWidget(self.night_start_spin, 1, 1)
        security_grid.addWidget(QLabel("Noc do (godzina):"), 2, 0)
        security_grid.addWidget(self.night_end_spin, 2, 1)
        security_grid.addWidget(QLabel("Próg alarmu w dzień (intruzi):"), 3, 0)
        security_grid.addWidget(self.day_threshold_spin, 3, 1)
        security_grid.addWidget(QLabel("Próg alarmu w nocy (osoby):"), 4, 0)
        security_grid.addWidget(self.night_threshold_spin, 4, 1)

        inference_box = QGroupBox("Detekcja YOLO")
        inference_layout = QHBoxLayout(inference_box)
        inference_layout.setContentsMargins(12, 12, 12, 12)
        inference_layout.setSpacing(16)

        self.yolo_model_combo = QComboBox()
        self.yolo_model_combo.setMaxVisibleItems(20)
        self.yolo_model_combo.setToolTip("Model używany w trybie nocnym.")
        self.yolo_day_seg_model_combo = QComboBox()
        self.yolo_day_seg_model_combo.setMaxVisibleItems(20)
        self.yolo_day_seg_model_combo.setToolTip("Model segmentacji używany w trybie dziennym.")
        self.model_selection_mode_combo = QComboBox()
        self.model_selection_mode_combo.addItem("Automatyczny dobór", "auto")
        self.model_selection_mode_combo.addItem("Wybór ręczny", "manual")
        self.model_selection_mode_combo.setToolTip(
            "Automatycznie dobiera zalecany model. W trybie ręcznym można wskazać modele poniżej."
        )
        self.model_selection_status_label = QLabel("Dobór modelu: automatyczny")
        self.model_selection_status_label.setWordWrap(True)
        self.model_selection_status_label.setObjectName("mutedText")

        self.model_target_fps_spin = IntegerField()
        self.model_target_fps_spin.setRange(0, 60)
        self.model_target_fps_spin.setSpecialValueText("Automatycznie (bez limitu)")
        self.model_target_fps_spin.setSingleStep(1)
        self.model_target_fps_spin.setToolTip(
            "Wartość 0 pozwala analizować każdą nową klatkę. Przy przeciążeniu tryb Auto dopasowuje jakość modelu."
        )

        self.conf_spin = DecimalField()
        self.conf_spin.setRange(0.01, 0.99)
        self.conf_spin.setSingleStep(0.01)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setToolTip("Minimalna pewność detekcji. Wyższa wartość ogranicza słabsze wskazania.")

        self.max_det_spin = IntegerField()
        self.max_det_spin.setRange(1, 300)
        self.max_det_spin.setToolTip("Maksymalna liczba osób wykrywanych w jednej klatce.")
        startmax_row, self.start_maximized_checkbox = _make_toggle_row(
            "Start aplikacji w trybie zmaksymalizowanym"
        )
        self.runtime_info_label = QLabel(self._provider_label)
        self.runtime_info_label.setWordWrap(True)
        self.runtime_info_label.setObjectName("mutedText")
        self.device_combo = QComboBox()
        self.device_combo.addItem("GPU (DirectML) lub CPU", "auto")
        self.device_combo.addItem("Tylko CPU", "cpu")
        self.device_id_spin = IntegerField()
        self.device_id_spin.setRange(0, 31)
        self.device_id_spin.setToolTip("Numer karty według DXGI. 0 oznacza domyślną kartę.")
        self.device_combo.currentIndexChanged.connect(
            lambda: self.device_id_spin.setEnabled(self.device_combo.currentData() == "auto")
        )

        inference_left_widget = QWidget()
        inference_left_grid = QGridLayout(inference_left_widget)
        inference_left_grid.setContentsMargins(0, 0, 0, 0)
        inference_left_grid.setHorizontalSpacing(10)
        inference_left_grid.setVerticalSpacing(8)
        inference_left_grid.addWidget(QLabel("Dobór modeli:"), 0, 0)
        inference_left_grid.addWidget(self.model_selection_mode_combo, 0, 1)
        inference_left_grid.addWidget(self.model_selection_status_label, 1, 0, 1, 2)
        inference_left_grid.addWidget(QLabel("Model nocny:"), 2, 0)
        inference_left_grid.addWidget(self.yolo_model_combo, 2, 1)
        inference_left_grid.addWidget(QLabel("Model dzienny:"), 3, 0)
        inference_left_grid.addWidget(self.yolo_day_seg_model_combo, 3, 1)
        inference_left_grid.addWidget(QLabel("Limit FPS modelu:"), 4, 0)
        inference_left_grid.addWidget(self.model_target_fps_spin, 4, 1)
        inference_left_grid.addWidget(self.runtime_info_label, 5, 0, 1, 2)
        inference_left_grid.addWidget(startmax_row, 6, 0, 1, 2)

        inference_right_widget = QWidget()
        inference_right_grid = QGridLayout(inference_right_widget)
        inference_right_grid.setContentsMargins(0, 0, 0, 0)
        inference_right_grid.setHorizontalSpacing(10)
        inference_right_grid.setVerticalSpacing(8)
        inference_right_grid.addWidget(QLabel("Próg pewności:"), 0, 0)
        inference_right_grid.addWidget(self.conf_spin, 0, 1)
        inference_right_grid.addWidget(QLabel("Maks. liczba detekcji:"), 1, 0)
        inference_right_grid.addWidget(self.max_det_spin, 1, 1)
        inference_right_grid.addWidget(QLabel("Urządzenie:"), 2, 0)
        inference_right_grid.addWidget(self.device_combo, 2, 1)
        inference_right_grid.addWidget(QLabel("Numer GPU:"), 3, 0)
        inference_right_grid.addWidget(self.device_id_spin, 3, 1)
        inference_right_grid.setRowStretch(4, 1)

        inference_layout.addWidget(inference_left_widget, stretch=11)
        inference_layout.addWidget(inference_right_widget, stretch=9)

        events_box = QGroupBox("Zapisywanie zdarzeń")
        events_grid = QGridLayout(events_box)

        events_enabled_row, self.events_enabled_checkbox = _make_toggle_row(
            "Zapisuj klip, gdy osoba jest widoczna dłużej niż ustawiony czas"
        )
        self.events_min_visible_spin = DecimalField()
        self.events_min_visible_spin.setRange(0.3, 120.0)
        self.events_min_visible_spin.setSingleStep(0.2)
        self.events_min_visible_spin.setDecimals(1)

        self.events_cooldown_spin = DecimalField()
        self.events_cooldown_spin.setRange(0.0, 3600.0)
        self.events_cooldown_spin.setSingleStep(0.5)
        self.events_cooldown_spin.setDecimals(1)

        self.events_linger_spin = DecimalField()
        self.events_linger_spin.setRange(0.0, 30.0)
        self.events_linger_spin.setSingleStep(0.2)
        self.events_linger_spin.setDecimals(1)

        self.events_min_person_spin = IntegerField()
        self.events_min_person_spin.setRange(1, 20)

        self.events_clip_fps_spin = IntegerField()
        self.events_clip_fps_spin.setRange(1, 120)
        self.events_clip_fps_spin.setSingleStep(1)

        self.events_prebuffer_spin = DecimalField()
        self.events_prebuffer_spin.setRange(0.0, 10.0)
        self.events_prebuffer_spin.setSingleStep(0.5)
        self.events_prebuffer_spin.setDecimals(1)

        self.events_max_saved_spin = IntegerField()
        self.events_max_saved_spin.setRange(0, 20000)
        self.events_max_saved_spin.setSpecialValueText("0 (bez limitu)")

        save_annotated_row, self.events_save_annotated_checkbox = _make_toggle_row(
            "Dodawaj ramki i opisy do klipu"
        )
        once_row, self.events_once_per_streak_checkbox = _make_toggle_row(
            "Zapisuj tylko raz podczas ciągłego wykrycia"
        )

        self.events_output_dir_edit = QLineEdit()
        self.events_output_dir_edit.setPlaceholderText("logs/app/events")
        self.events_output_dir_browse_btn = QPushButton("Przeglądaj")
        self.events_output_dir_browse_btn.clicked.connect(self._browse_events_output_dir)
        output_row = QHBoxLayout()
        output_row.setContentsMargins(0, 0, 0, 0)
        output_row.addWidget(self.events_output_dir_edit, stretch=1)
        output_row.addWidget(self.events_output_dir_browse_btn)
        output_row_widget = QWidget()
        output_row_widget.setLayout(output_row)

        events_grid.addWidget(events_enabled_row, 0, 0, 1, 2)
        events_grid.addWidget(QLabel("Minimalny czas widoczności (s):"), 1, 0)
        events_grid.addWidget(self.events_min_visible_spin, 1, 1)
        events_grid.addWidget(QLabel("Przerwa między zapisami (s):"), 2, 0)
        events_grid.addWidget(self.events_cooldown_spin, 2, 1)
        events_grid.addWidget(QLabel("Czas nagrania po zaniku (s):"), 3, 0)
        events_grid.addWidget(self.events_linger_spin, 3, 1)
        events_grid.addWidget(QLabel("Minimalna liczba osób:"), 4, 0)
        events_grid.addWidget(self.events_min_person_spin, 4, 1)
        events_grid.addWidget(QLabel("FPS zapisu klipu:"), 5, 0)
        events_grid.addWidget(self.events_clip_fps_spin, 5, 1)
        events_grid.addWidget(QLabel("Nagranie przed zdarzeniem (s):"), 6, 0)
        events_grid.addWidget(self.events_prebuffer_spin, 6, 1)
        events_grid.addWidget(QLabel("Maks. liczba zapisanych zdarzeń:"), 7, 0)
        events_grid.addWidget(self.events_max_saved_spin, 7, 1)
        events_grid.addWidget(save_annotated_row, 8, 0, 1, 2)
        events_grid.addWidget(once_row, 9, 0, 1, 2)
        events_grid.addWidget(QLabel("Folder zapisu zdarzeń:"), 10, 0)
        events_grid.addWidget(output_row_widget, 10, 1)

        uniform_box = QGroupBox("Wzorzec ubioru dziennego")
        uniform_layout = QHBoxLayout(uniform_box)
        uniform_layout.setContentsMargins(12, 12, 12, 12)
        uniform_layout.setSpacing(18)

        uniform_left_widget = QWidget()
        uniform_left_grid = QGridLayout(uniform_left_widget)
        uniform_left_grid.setContentsMargins(0, 0, 0, 0)
        uniform_left_grid.setHorizontalSpacing(10)
        uniform_left_grid.setVerticalSpacing(8)

        uniform_enabled_row, self.uniform_enabled_checkbox = _make_toggle_row(
            "W dzień wykrywaj intruza po niezgodnym ubiorze"
        )

        self.uniform_tolerance_spin = DecimalField()
        self.uniform_tolerance_spin.setRange(UNIFORM_COLOR_TOLERANCE_MIN, UNIFORM_COLOR_TOLERANCE_MAX)
        self.uniform_tolerance_spin.setSingleStep(1.0)
        self.uniform_tolerance_spin.setDecimals(1)

        self.uniform_min_pixels_spin = IntegerField()
        self.uniform_min_pixels_spin.setRange(20, 50000)
        self.uniform_min_pixels_spin.setSingleStep(20)

        self.uniform_partial_hold_spin = DecimalField()
        self.uniform_partial_hold_spin.setRange(0.0, 3.0)
        self.uniform_partial_hold_spin.setSingleStep(0.1)
        self.uniform_partial_hold_spin.setDecimals(1)
        self.uniform_partial_hold_spin.setToolTip(
            "Po trzech potwierdzeniach całego stroju śledzenie może uzupełnić brakującą część. "
            "Widoczna część musi nadal pasować. Wpisz 0, aby wyłączyć."
        )

        self.uniform_top_color_btn = QPushButton()
        self.uniform_top_color_btn.clicked.connect(lambda: self._choose_uniform_color("top"))
        self.uniform_bottom_color_btn = QPushButton()
        self.uniform_bottom_color_btn.clicked.connect(lambda: self._choose_uniform_color("bottom"))
        self.uniform_top_camera_btn = QPushButton("Pobierz z kamery")
        self.uniform_top_camera_btn.setToolTip(
            "Wskaż fragment obrazu, aby pobrać kolor górnej części ubioru."
        )
        self.uniform_top_camera_btn.clicked.connect(lambda: self._pick_camera_color("top"))
        self.uniform_bottom_camera_btn = QPushButton("Pobierz z kamery")
        self.uniform_bottom_camera_btn.setToolTip(
            "Wskaż fragment obrazu, aby pobrać kolor dolnej części ubioru."
        )
        self.uniform_bottom_camera_btn.clicked.connect(lambda: self._pick_camera_color("bottom"))

        self.uniform_help_label = QLabel(
            "Pobierz oba kolory z jednolitych fragmentów stroju. Na podglądzie G oznacza górę, "
            "a D dół. Każda część wymaga co najmniej 68% zgodności i odpowiedniej liczby pikseli. "
            "Gwiazdka przy etykiecie pracownika oznacza ocenę z pomocą historii śledzenia."
        )
        self.uniform_help_label.setWordWrap(True)
        self.uniform_help_label.setObjectName("mutedText")

        uniform_left_grid.addWidget(uniform_enabled_row, 0, 0, 1, 3)
        uniform_left_grid.addWidget(QLabel("Góra stroju:"), 1, 0)
        uniform_left_grid.addWidget(self.uniform_top_color_btn, 1, 1)
        uniform_left_grid.addWidget(self.uniform_top_camera_btn, 1, 2)
        uniform_left_grid.addWidget(QLabel("Dół stroju:"), 2, 0)
        uniform_left_grid.addWidget(self.uniform_bottom_color_btn, 2, 1)
        uniform_left_grid.addWidget(self.uniform_bottom_camera_btn, 2, 2)
        uniform_left_grid.addWidget(QLabel("Tolerancja koloru:"), 3, 0)
        uniform_left_grid.addWidget(self.uniform_tolerance_spin, 3, 1)
        uniform_left_grid.addWidget(QLabel("Minimalna liczba pikseli:"), 4, 0)
        uniform_left_grid.addWidget(self.uniform_min_pixels_spin, 4, 1)
        uniform_left_grid.addWidget(QLabel("Pamięć stroju (s):"), 5, 0)
        uniform_left_grid.addWidget(self.uniform_partial_hold_spin, 5, 1)
        uniform_left_grid.addWidget(self.uniform_help_label, 6, 0, 1, 3)

        uniform_right_widget = QWidget()
        uniform_right_layout = QVBoxLayout(uniform_right_widget)
        uniform_right_layout.setContentsMargins(0, 0, 0, 0)
        uniform_right_layout.setSpacing(8)
        self.uniform_preview_widget = UniformPreviewWidget()
        self.uniform_preview_title = QLabel("Podgląd wzorca ubioru")
        self.uniform_preview_title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.uniform_preview_title.setObjectName("mutedText")
        uniform_right_layout.addWidget(self.uniform_preview_title)
        uniform_right_layout.addWidget(self.uniform_preview_widget, alignment=Qt.AlignmentFlag.AlignHCenter)
        uniform_right_layout.addStretch(1)

        uniform_layout.addWidget(uniform_left_widget, stretch=12)
        uniform_layout.addWidget(uniform_right_widget, stretch=7)
        refresh_models = QPushButton("Odśwież listę lokalnych modeli ONNX")
        refresh_models.clicked.connect(self._refresh_model_catalog)

        self.settings_sections = QTabWidget()
        self.settings_sections.setDocumentMode(True)
        self.settings_sections.setMinimumSize(0, 0)

        def add_section(title, *widgets):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setObjectName("pageViewport")
            area.setMinimumSize(0, 0)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            section = QWidget()
            group = QVBoxLayout(section)
            group.setContentsMargins(0, 12, 0, 0)
            group.setSpacing(12)
            for widget in widgets:
                group.addWidget(widget)
            group.addStretch()
            area.setWidget(section)
            self.settings_sections.addTab(area, title)

        refresh_models.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        add_section("Modele i wydajność", inference_box, refresh_models)
        add_section("Kolory ubioru", uniform_box)
        add_section("Alarmy", security_box)
        add_section("Zapis zdarzeń", events_box)
        root_layout.addWidget(self.settings_sections, 1)
        return page
