from __future__ import annotations
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPalette, QPen, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QStyle,
    QStyleOptionButton,
    QVBoxLayout,
    QWidget,
)


from monitor.settings_page import SettingsPage
from monitor.sources_page import SourcesPage
from monitor.recordings_page import RecordingsPage
from monitor.events_page import EventsPage
from monitor.logs_page import LogsPage
from monitor.ui_parts import header_icon


from monitor.landing import CameraMark, SourceChoice


class HeaderIconButton(QToolButton):
    def __init__(self, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setFixedSize(34, 34)
        self.setAutoRaise(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            "QToolButton { background: transparent; border: 1px solid transparent; border-radius: 7px; } QToolButton:hover { background:#162b3e; border-color:#31536a; } QToolButton:focus { border: 2px solid #66e4d4; }"
        )

    def paintEvent(self, event: object) -> None:  # noqa: ANN401
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#c7d4e5"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if self.kind == "close":
            painter.drawLine(12, 12, 22, 22)
            painter.drawLine(22, 12, 12, 22)
        else:
            painter.drawLine(10, 11, 24, 11)
            painter.drawLine(10, 17, 24, 17)
            painter.drawLine(10, 23, 24, 23)
        painter.end()


class CameraSwitch(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionButton()
        self.initStyleOption(option)
        track = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#f5fbff"))
        x = track.right() - 9 if self.isChecked() else track.left() + 10
        painter.drawEllipse(QPointF(x, track.y() + track.height() / 2), 6.5, 6.5)


class MainNavigationButton(QPushButton):
    def __init__(self, label: str, index: int, parent: QWidget | None = None) -> None:
        super().__init__(" " + label, parent)
        self.setAccessibleName(label)
        self.index = index
        self.setAutoExclusive(True)
        self.setIcon(header_icon(("grid", "camera", "history", "settings", "logs")[index]))
        self.setCheckable(True)
        self.setObjectName("primaryNavButton")
        self.setMinimumHeight(38)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def sizeHint(self):
        # Leave room for the checked font even before Qt polishes the button.
        hint = super().sizeHint()
        hint.setWidth(hint.width() + 10)
        return hint


class LayoutMixin(SettingsPage, SourcesPage, RecordingsPage, EventsPage, LogsPage):
    def _build_ui(self) -> None:
        self.setWindowTitle(str(self.runtime_cfg.get("window_title", "System wykrywania intruzów")))
        self.resize(1360, 840)

        root = QWidget(self)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("mainNavigation")
        self.main_tabs.setTabPosition(QTabWidget.TabPosition.North)
        self.main_tabs.addTab(self._build_preview_tab(), "Podgląd")
        camera_config_page = self._build_camera_config_tab()
        events_page = self._build_events_tab()
        self.camera_tab_index = self.main_tabs.addTab(self._wrap_main_tab_page(camera_config_page), "Źródła")
        self.events_index = self.main_tabs.addTab(self._wrap_main_tab_page(events_page), "Zdarzenia")
        self.settings_tab_page = self._build_settings_tab()
        self._settings_tab_index = self.main_tabs.addTab(
            self._wrap_main_tab_page(self.settings_tab_page), "Ustawienia"
        )
        logs_page = self._build_logs_tab()
        self.logs_index = self.main_tabs.addTab(self._wrap_main_tab_page(logs_page), "Logi")
        self.main_tabs.currentChanged.connect(self._on_main_tab_changed)
        self.main_tabs.currentChanged.connect(self._sync_main_navigation_buttons)
        self.main_tabs.tabBar().hide()

        masthead = QFrame(root)
        masthead.setObjectName("masthead")
        self.navigation_corner_widget = QWidget(masthead)
        navigation_corner_layout = QHBoxLayout(self.navigation_corner_widget)
        navigation_corner_layout.setContentsMargins(14, 0, 8, 0)
        navigation_corner_layout.setSpacing(8)
        self.brand_camera_icon = CameraMark(self.navigation_corner_widget, compact=True)
        self.brand_label = QLabel("SYSTEM\nMONITORINGU")
        self.brand_label.setObjectName("brandLabel")
        self.brand_label.setStyleSheet(
            "font-size: 11px; font-weight: 800; letter-spacing: 1px; color: #e4edf9;"
        )
        navigation_corner_layout.addWidget(self.brand_camera_icon)
        navigation_corner_layout.addWidget(self.brand_label)
        self.navigation_toggle_btn = HeaderIconButton("menu", self.navigation_corner_widget)
        self.navigation_toggle_btn.setAccessibleName("Pokaż lub ukryj pasek nawigacji")
        self.navigation_toggle_btn.clicked.connect(self._toggle_navigation_tabs_visibility)
        navigation_corner_layout.addWidget(self.navigation_toggle_btn)
        self.main_navigation_buttons: list[MainNavigationButton] = []
        self.main_navigation_widget = QWidget(root)
        nav_layout = QHBoxLayout(self.main_navigation_widget)
        nav_layout.setContentsMargins(4, 0, 4, 0)
        nav_layout.setSpacing(4)
        for index, label in enumerate(("Podgląd", "Źródła", "Zdarzenia", "Ustawienia", "Logi")):
            button = MainNavigationButton(label, index, self.main_navigation_widget)
            button.setMinimumWidth(42)
            button.clicked.connect(
                lambda _checked=False, target=index: self.main_tabs.setCurrentIndex(target)
            )
            shortcut = QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self)
            shortcut.activated.connect(button.click)
            button.setToolTip(f"{label}  ·  Ctrl+{index + 1}")
            self.main_navigation_buttons.append(button)
            nav_layout.addWidget(button)
        nav_layout.addStretch(1)

        self._update_navigation_toggle_button()

        self.exit_app_btn = HeaderIconButton("close", root)
        self.exit_app_btn.setAccessibleName("Zamknij aplikację")
        self.exit_app_btn.clicked.connect(self.close)
        self.exit_app_btn.setToolTip("Zamknij aplikację")
        header_layout = QHBoxLayout(masthead)
        header_layout.setContentsMargins(0, 7, 12, 7)
        header_layout.setSpacing(4)
        header_layout.addWidget(self.navigation_corner_widget)
        header_layout.addWidget(self.main_navigation_widget)
        header_layout.addStretch(1)
        self.monitor_jump = QPushButton()
        self.monitor_jump.setObjectName("statusJump")
        self.monitor_jump.setToolTip("Przejdź do podglądu na żywo")
        self.monitor_jump.setCursor(Qt.CursorShape.PointingHandCursor)
        self.monitor_jump.clicked.connect(self._show_live_preview)
        self.monitor_jump.hide()
        header_layout.addWidget(self.monitor_jump)
        header_layout.addWidget(self.exit_app_btn)
        layout.addWidget(masthead)
        layout.addWidget(self.main_tabs, stretch=1)

        self._set_controls_from_config()
        self._bind_setting_autosave()
        self.main_tabs.setCurrentIndex(0)
        self._sync_main_navigation_buttons(0)
        self._last_main_tab_index = 0
        self.preview_tabs.setCurrentIndex(0)
        self._apply_theme()
        self._set_navigation_tabs_visibility(self.navigation_tabs_visible, persist=False)

    def _wrap_main_tab_page(self, page: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("pageViewport")
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(page)
        return scroll

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "brand_label"):
            compact = event.size().width() < 970
            self.brand_label.setVisible(not compact)
            for button in getattr(self, "main_navigation_buttons", []):
                button.setText("" if compact else " " + button.accessibleName())

    def _show_live_preview(self):
        self.main_tabs.setCurrentIndex(0)
        if self.main_tabs.currentIndex() == 0:
            self.preview_tabs.setCurrentIndex(0)

    def _open_source_form(self, index):
        self.main_tabs.setCurrentIndex(self.camera_tab_index)
        self.source_type_tabs.setCurrentIndex(index)
        area = self.main_tabs.currentWidget()
        area.ensureWidgetVisible(self.source_add_stack, 0, 12)
        (self.camera_combo, self.video_path_edit, self.stream_url_edit)[index].setFocus()

    def _sync_main_navigation_buttons(self, active_index: int) -> None:
        index = self.main_tabs.currentIndex()
        self.monitor_jump.setVisible(index != 0)
        if index == self.events_index and getattr(self, "_archive_dirty", False):
            self._refresh_events_table()
        if index != 0 and self.recording_playing:
            self._recording_pause()
        if index == self.logs_index:
            self._flush_logs_widget()
        for button in getattr(self, "main_navigation_buttons", []):
            button.setChecked(button.index == self.main_tabs.currentIndex())

    def _apply_theme(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.setStyle("Fusion")
            palette = QPalette()
            palette.setColor(QPalette.ColorRole.Window, QColor("#080f1c"))
            palette.setColor(QPalette.ColorRole.WindowText, QColor("#e5eaf4"))
            palette.setColor(QPalette.ColorRole.Base, QColor("#0a1422"))
            palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#101e30"))
            palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#14263a"))
            palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#e5eaf4"))
            palette.setColor(QPalette.ColorRole.Text, QColor("#e5eaf4"))
            palette.setColor(QPalette.ColorRole.Button, QColor("#14243a"))
            palette.setColor(QPalette.ColorRole.ButtonText, QColor("#e5eaf4"))
            palette.setColor(QPalette.ColorRole.BrightText, QColor("#ffffff"))
            palette.setColor(QPalette.ColorRole.Highlight, QColor("#087e83"))
            palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
            palette.setColor(QPalette.ColorRole.Light, QColor("#2b3342"))
            palette.setColor(QPalette.ColorRole.Midlight, QColor("#222835"))
            palette.setColor(QPalette.ColorRole.Dark, QColor("#0d1117"))
            palette.setColor(QPalette.ColorRole.Mid, QColor("#303743"))
            palette.setColor(QPalette.ColorRole.Shadow, QColor("#000000"))
            palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#94a2b8"))
            app.setPalette(palette)

        self.setStyleSheet(
            "QMainWindow { background: #080f1c; }"
            "QFrame#masthead { background: #0d1928; border: 0; border-bottom: 1px solid #263a50; }"
            "QLabel#brandLabel { color: #e7f2fb; font-size: 10px; font-weight: 800; letter-spacing: 1.15px; }"
            "QPushButton#statusJump { background: #14283b; color: #d3e2ef; border: 1px solid #2b465e; border-radius: 7px; padding: 5px 9px; font-size: 12px; font-weight: 600; }"
            "QPushButton#statusJump[running='true'] { background: #12363a; color: #9ceadd; border-color: #287c7a; }"
            "QPushButton#statusJump[attention='alarm'] { background: #49232f; color: #ffc0c9; border-color: #9c4354; }"
            "QPushButton#statusJump[attention='pending'] { background: #3b3020; color: #ffda95; border-color: #81643a; }"
            "QPushButton#statusJump:hover { background:#1b3a51; border-color: #3a8990; }"
            "QPushButton#sourceChoice { background: #142338; border: 1px solid #304762; border-radius: 14px; }"
            "QPushButton#sourceChoice:hover, QPushButton#sourceChoice:focus { background: #1b314f; border-color: #69b4ff; }"
            "QPushButton#sourceChoice:pressed { background: #244366; }"
            "QWidget { color: #e5eaf4; font-family: 'Segoe UI'; font-size: 13px; }"
            "QLabel#pageTitle { color: #f2f6ff; font-size: 23px; font-weight: 700; }"
            "QLabel#pageMark { border-radius: 12px; background: #18314b; border: 1px solid #2b4c6a; }"
            "QLabel#mutedText { color: #a4b7ce; }"
            "QLabel:disabled, QCheckBox:disabled { color: #8696ab; }"
            "QMenu { background: #122238; padding: 5px; border: 1px solid #365169; border-radius: 7px; }"
            "QMenu::item { padding: 8px 20px; }"
            "QMenu::item:selected { background: #24466f; border-radius: 5px; }"
            "QPushButton#profiles { padding-right: 23px; }"
            "QToolTip { color: #edf5ff; background: #1c3049; border: 1px solid #40628b; padding: 5px; }"
            "QScrollArea#pageViewport { border: none; background: #0b1120; }"
            "QPlainTextEdit#logConsole { font-family: 'Consolas', monospace; color: #c3d6ec; padding: 12px; background: #0c1524; border: 1px solid #293d57; }"
            "QComboBox QAbstractItemView { background: #142138; selection-background-color: #24466f; padding: 4px; }"
            "QSlider::groove:horizontal { height: 5px; background: #344967; border-radius: 2px; }"
            "QSlider::sub-page:horizontal { background: #529ef2; border-radius: 2px; }"
            "QSlider::handle:horizontal { width: 14px; margin: -5px 0; background: #c7e1ff; border-radius: 7px; }"
            "QTabWidget::pane { border: 1px solid #2a4057; top: -1px; background: #0c1726; }"
            "QTabWidget#mainNavigation::pane { border: 0px; background: #0b1120; }"
            "QTabBar::tab {"
            "background: transparent; color: #9cacc1; padding: 11px 15px; margin-right: 2px;"
            "border: 0px; border-bottom: 2px solid transparent;"
            "}"
            "QTabBar::tab:selected {"
            "background: transparent; color: #e7fbfa; font-weight: 700; border-bottom: 2px solid #4bd7c7;"
            "}"
            "QTabBar::tab:hover:!selected { color: #dce8f8; background: #142137; }"
            "QTabWidget#previewNavigation::pane { border: 0px; background: #0d1626; }"
            "QTabWidget#previewNavigation QTabBar::tab { background: #121e30; color: #a9b8cb; padding: 7px 14px; border: 1px solid #25364e; border-bottom: 1px solid #25364e; border-radius: 6px; margin: 6px 2px; }"
            "QTabWidget#previewNavigation QTabBar::tab:first { margin-left: 14px; }"
            "QTabWidget#previewNavigation QTabBar::tab:selected { background: #12363f; color: #e4fffc; border-color: #298984; }"
            "QPushButton#primaryNavButton { background: transparent; color: #b1c2d3; border: 1px solid transparent; border-radius: 7px; padding: 6px 9px; font-weight: 600; }"
            "QPushButton#primaryNavButton:hover { background: #162a3d; color: #e8f4fa; }"
            "QPushButton#primaryNavButton:checked { color: #d9fffb; border: 1px solid #23666c; border-bottom: 2px solid #42d4c3; background: #12313b; font-weight: 700; }"
            "QPushButton#monitorStop { background:#a7434f; border-color:#c25b67; }"
            "QPushButton#monitorStop:hover { background:#ba4e5b; }"
            "QPushButton#monitorStart { background:#147b70; border-color:#25a68e; }"
            "QPushButton#monitorStart:hover { background:#199785; }"
            "QPushButton#monitorStart:disabled { background:#263449; border-color:#35445a; color:#8290a4; }"
            "QToolButton { background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 4px; }"
            "QToolButton:hover { background: #17263b; border-color: #344a66; }"
            "QCheckBox#cameraHeadersToggle { spacing: 7px; color: #cbd7e8; font-weight: 600; }"
            "QCheckBox#cameraHeadersToggle::indicator { width: 34px; height: 18px; border-radius: 9px; background: #26364b; border: 1px solid #405570; }"
            "QCheckBox#cameraHeadersToggle::indicator:checked { background: #187b78; border-color: #40bcb3; }"
            "QToolBox { background: #101a2b; border: 1px solid #2a3a52; }"
            "QToolBox > QWidget { background: #101a2b; border: 1px solid #2a3a52; }"
            "QToolBox::tab {"
            "background: #142137; color: #d4dceb; border: 1px solid #2a3a52; border-radius: 5px; padding: 8px 12px;"
            "}"
            "QToolBox::tab:selected { background: #203c61; color: #ffffff; font-weight: 700; }"
            "QToolBox::tab:hover:!selected { background: #1a2a42; }"
            "QGroupBox {"
            "border: 1px solid #2b435a; border-radius: 10px; margin-top: 0px; padding: 30px 8px 8px; background: #101d2d; font-weight: 600;"
            "}"
            "QGroupBox::title { subcontrol-origin: padding; subcontrol-position: top left; left: 14px; top: 10px; padding: 0; color: #edf3fc; font-weight: 700; }"
            "QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit, QTimeEdit, QTextEdit, QTableWidget {"
            "background: #0a1524; border: 1px solid #3a526a; border-radius: 6px; padding: 6px;"
            "selection-background-color: #3278d4; selection-color: #ffffff; min-height: 22px;"
            "}"
            "QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus { border: 1px solid #4d9af0; }"
            "QTableWidget { padding: 0; border-color: #2d455d; gridline-color: #263d53; alternate-background-color: #112033; }"
            "QTableWidget::item { color: #e5eaf4; padding: 4px; }"
            "QTableWidget::item:selected { background: #24466f; color: #ffffff; }"
            "QPushButton {"
            "background: #1c2c43; color: #e3edfa; border: 1px solid #344d6d; border-radius: 7px; padding: 7px 13px; font-weight: 650;"
            "}"
            "QPushButton:hover { background: #263f60; border-color: #5075a2; }"
            "QPushButton:pressed { background: #1a548f; }"
            "QPushButton:disabled { background: #263449; color: #8290a4; border: 1px solid #35445a; }"
            "QPushButton#primaryAction { background: #087e83; border-color: #31aaa8; color: #f2fffe; }"
            "QPushButton#primaryAction:hover { background: #099597; border-color: #59d5c9; }"
            "QPushButton#dangerAction { background: #321f2d; color: #ffabb7; border-color: #733747; }"
            "QPushButton#dangerAction:hover { background: #7e3344; color: white; }"
            "QHeaderView::section {"
            "background: #15263a; color: #e0edf5; border: 0; border-bottom: 1px solid #38536a; padding: 8px; font-weight: 650;"
            "}"
            "QHeaderView::section:horizontal { background: #17243a; color: #dce5f2; }"
            "QHeaderView::section:vertical { background: #17243a; color: #dce5f2; }"
            "QTableCornerButton::section { background: #17243a; border: 1px solid #2a3b54; }"
            "QCheckBox { spacing: 8px; }"
            "QPushButton#primaryAction:disabled, QPushButton#dangerAction:disabled { background: #1b293c; border-color: #2a394f; color: #8696ab; }"
            "QPushButton:focus, QCheckBox:focus, QTabBar::tab:focus { border: 2px solid #66e4d4; }"
            "QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QDateEdit:focus, QTimeEdit:focus, QTextEdit:focus, QTableWidget:focus { border: 2px solid #66e4d4; }"
            "QPushButton:checked { }"
            "QCheckBox::indicator { width: 17px; height: 17px; }"
            "QLabel[muted='true'] { color: #9eacc1; }"
            "QLabel#archiveEmpty { background: #101b2c; border-radius: 10px; border: 1px solid #253850; color: #b6c8df; font-size: 15px; padding: 18px; }"
            "QDateEdit:disabled, QTimeEdit:disabled, QComboBox:disabled { background: #142031; border-color: #27394f; color: #8597b0; }"
            "QSpinBox::up-button, QDoubleSpinBox::up-button, QTimeEdit::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button, QTimeEdit::down-button { background: #213550; width: 21px; border: 1px solid #162339; }"
            "QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QTimeEdit::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover, QTimeEdit::down-button:hover { background: #315377; }"
            "QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QTimeEdit::up-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow, QTimeEdit::down-arrow { width: 0; height: 0; }"
            "QWidget#emptyState { background: qradialgradient(cx:0.5,cy:0.39,radius:0.6,fx:0.5,fy:0.39,stop:0 #142a42,stop:1 #0b1321); border: 1px solid #203249; margin: 5px 14px 14px; border-radius: 16px; }"
            "QWidget#previewCanvas { border: 1px solid #2a3b54; border-radius: 9px; }"
            "QScrollArea { background: #0b1220; border: 1px solid #24344a; border-radius: 8px; }"
            "QScrollBar:vertical { background: #111b2b; width: 11px; margin: 0px; border: 0px; }"
            "QScrollBar::handle:vertical { background: #344a66; min-height: 24px; border-radius: 5px; }"
            "QScrollBar::handle:vertical:hover { background: #4b6688; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
            "QScrollBar:horizontal { background: #161c27; height: 12px; margin: 0px; border: 1px solid #2b3341; }"
            "QScrollBar::handle:horizontal { background: #3a4659; min-width: 18px; border-radius: 5px; }"
            "QScrollBar::handle:horizontal:hover { background: #4b5c73; }"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }"
            "QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: transparent; }"
        )

    def _build_preview_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.preview_tabs = QTabWidget()
        self.preview_tabs.setObjectName("previewNavigation")
        self.preview_tabs.currentChanged.connect(self._on_preview_subtab_changed)
        self.preview_tabs.addTab(self._build_live_tab(), "Podgląd na żywo")
        self.preview_tabs.addTab(self._build_recordings_tab(), "Nagrania")
        self.monitor_controls = QWidget()
        controls = QHBoxLayout(self.monitor_controls)
        controls.setContentsMargins(8, 0, 14, 5)
        controls.setSpacing(8)
        self.monitor_status = QLabel()
        self.monitor_status.setMaximumWidth(220)
        self.monitor_status.setMinimumWidth(90)
        self.monitor_status.setTextFormat(Qt.TextFormat.PlainText)
        self.monitor_status.setStyleSheet("font-weight: 700; color: #b7c8dc; padding-right: 6px;")
        self.monitor_icons = (header_icon("play"), header_icon("stop"))
        self.monitor_button = QPushButton()
        self.monitor_button.setObjectName("primaryAction")
        self.monitor_button.clicked.connect(self._toggle_monitor)
        self.camera_overview = self._make_camera_overview()
        controls.addWidget(self.camera_overview)
        controls.addWidget(self.live_header_toggle_btn)
        controls.addWidget(self.monitor_status)
        controls.addWidget(self.monitor_button)
        self.preview_tabs.setCornerWidget(self.monitor_controls, Qt.Corner.TopRightCorner)
        layout.addWidget(self.preview_tabs)
        return page

    def _build_live_tab(self) -> QWidget:
        page = QWidget()
        self.live_tab_page = page
        layout = QVBoxLayout(page)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)

        self.live_view_container = QWidget(page)
        self.live_view_layout = QVBoxLayout(self.live_view_container)
        self.live_view_layout.setSpacing(0)
        self.live_view_layout.setContentsMargins(0, 0, 0, 0)

        self.live_placeholder = QWidget()
        self.live_placeholder.setObjectName("emptyState")
        empty = QVBoxLayout(self.live_placeholder)
        empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.setSpacing(10)
        camera_icon = CameraMark(self.live_placeholder)
        empty.addWidget(camera_icon, alignment=Qt.AlignmentFlag.AlignCenter)
        title = self.live_empty_title = QLabel()
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet("font-size: 26px; font-weight: 700; color: #e6edf7;")
        empty.addWidget(title)
        hint = self.live_empty_hint = QLabel()
        hint.setWordWrap(True)
        hint.setFixedWidth(620)
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #a4b5cb; font-size: 14px;")
        empty.addWidget(hint, alignment=Qt.AlignmentFlag.AlignCenter)
        empty.addSpacing(14)
        self.setup_choices = QWidget()
        choices = QHBoxLayout(self.setup_choices)
        choices.setContentsMargins(0, 0, 0, 0)
        choices.setSpacing(14)
        for index, (name, detail) in enumerate(
            (
                ("Kamera USB", "Wyszukaj urządzenie"),
                ("Plik wideo", "Analizuj lokalny plik"),
                ("Kamera sieciowa", "Połącz przez RTSP lub HTTP"),
            )
        ):
            choice = SourceChoice(index, name, detail)
            choice.clicked.connect(lambda checked=False, i=index: self._open_source_form(i))
            choices.addWidget(choice)
        empty.addWidget(self.setup_choices, alignment=Qt.AlignmentFlag.AlignCenter)
        empty.addSpacing(8)
        configure = self.live_configure = QPushButton()
        configure.setObjectName("primaryAction")
        configure.clicked.connect(lambda: self.main_tabs.setCurrentIndex(self.camera_tab_index))
        actions = QHBoxLayout()
        actions.setSpacing(10)
        actions.addStretch()
        actions.addWidget(configure)
        recordings = QPushButton("Przeglądaj nagrania")
        recordings.setIcon(header_icon("play"))
        recordings.clicked.connect(lambda: self.preview_tabs.setCurrentIndex(1))
        actions.addWidget(recordings)
        actions.addStretch()
        empty.addLayout(actions)

        self.live_scroll = QScrollArea()
        self.live_scroll.setWidgetResizable(True)
        self.live_scroll.viewport().installEventFilter(self)

        self.live_grid_widget = QWidget()
        self.live_grid_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.live_grid_layout = QGridLayout(self.live_grid_widget)
        self.live_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.live_grid_layout.setHorizontalSpacing(self.live_tile_spacing)
        self.live_grid_layout.setVerticalSpacing(self.live_tile_spacing)
        self.live_scroll.setWidget(self.live_grid_widget)

        self.live_view_layout.addWidget(self.live_placeholder, stretch=1)
        self.live_view_layout.addWidget(self.live_scroll, stretch=10)
        self.live_scroll.hide()

        self.live_header_toggle_btn = CameraSwitch("Opisy kamer", self.preview_tabs)
        self.live_header_toggle_btn.setObjectName("cameraHeadersToggle")
        self.live_header_toggle_btn.setAccessibleName("Pasek informacji kafelków")
        self.live_header_toggle_btn.setChecked(self.live_tile_header_visible)
        self.live_header_toggle_btn.clicked.connect(self._toggle_live_tile_header_visibility)
        self._update_live_header_toggle_button()

        self._update_live_overlay_margin()
        self._on_preview_subtab_changed(0)

        layout.addWidget(self.live_view_container, stretch=1)
        return page
