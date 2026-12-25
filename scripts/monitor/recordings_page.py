from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from monitor.widgets import VideoCanvas
from monitor.ui_parts import page_header, header_icon


class RecordingsPage:
    def _build_recordings_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addWidget(
            page_header(
                "Nagrania",
                "Otwórz zapis wideo, przewijaj klatki i dopasuj powiększenie podglądu.",
                "play",
            )
        )

        source_row = QHBoxLayout()
        source_row.setSpacing(8)
        self.recording_path_edit = QLineEdit()
        self.recording_path_edit.setPlaceholderText("Ścieżka do pliku nagrania")
        self.recording_path_edit.setClearButtonEnabled(True)
        self.recording_path_edit.setMinimumWidth(180)
        browse_btn = QPushButton("Wybierz plik…")
        browse_btn.setToolTip("Wybierz plik nagrania z dysku")
        browse_btn.clicked.connect(self._browse_recording_file)
        load_btn = QPushButton("Wczytaj ścieżkę")
        load_btn.setObjectName("primaryAction")
        load_btn.setToolTip("Otwórz wskazane nagranie")
        load_btn.clicked.connect(self._load_recording_from_input)
        source_row.addWidget(self.recording_path_edit, stretch=1)
        source_row.addWidget(browse_btn)
        source_row.addWidget(load_btn)
        layout.addLayout(source_row)

        self.recording_status_label = QLabel(
            "Nie wczytano nagrania. Wybierz plik, aby rozpocząć."
        )
        self.recording_status_label.setObjectName("mutedText")
        self.recording_status_label.setWordWrap(True)
        layout.addWidget(self.recording_status_label)

        self.recording_canvas = VideoCanvas("recording")
        self.recording_canvas.setObjectName("previewCanvas")
        self.recording_canvas.clicked.connect(self._noop_click)
        self.recording_canvas.right_clicked.connect(self._noop_click)
        self.recording_canvas.zoom_delta.connect(self._on_recording_zoom_delta)
        self.recording_canvas.pan_delta.connect(self._on_recording_pan_delta)
        self.recording_canvas.empty_message = "Wybierz plik wideo lub otwórz klip z zakładki Zdarzenia."
        self.recording_canvas.set_frame(None)
        layout.addWidget(self.recording_canvas, stretch=1)

        navigation_box = QGroupBox("Sterowanie odtwarzaniem")
        navigation_layout = QVBoxLayout(navigation_box)
        navigation_layout.setSpacing(8)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.recording_play_btn = QPushButton("Odtwórz")
        self.recording_play_btn.setObjectName("primaryAction")
        self.recording_play_btn.setIcon(header_icon("play"))
        self.recording_play_btn.setToolTip("Odtwórz nagranie")
        self.recording_pause_btn = QPushButton("Pauza")
        self.recording_pause_btn.setEnabled(False)
        self.recording_stop_btn = QPushButton("Zatrzymaj")
        self.recording_stop_btn.setIcon(header_icon("stop"))
        self.recording_stop_btn.setToolTip("Zatrzymaj odtwarzanie i wróć na początek")
        self.recording_zoom_out_btn = QPushButton("−")
        self.recording_zoom_in_btn = QPushButton("+")
        self.recording_zoom_reset_btn = QPushButton("Dopasuj")
        self.recording_zoom_out_btn.setToolTip("Pomniejsz podgląd")
        self.recording_zoom_in_btn.setToolTip("Powiększ podgląd")
        self.recording_zoom_reset_btn.setToolTip(
            "Przywróć domyślne powiększenie i położenie"
        )
        self.recording_time_label = QLabel("00:00 / 00:00")
        self.recording_time_label.setMinimumWidth(142)
        self.recording_time_label.setStyleSheet("color:#b4d7ff; font-weight:600;")
        self.recording_time_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

        self.recording_play_btn.clicked.connect(self._recording_play)
        self.recording_pause_btn.clicked.connect(self._recording_pause)
        self.recording_stop_btn.clicked.connect(self._recording_stop)
        self.recording_zoom_out_btn.clicked.connect(
            lambda: self._change_recording_zoom(-1)
        )
        self.recording_zoom_in_btn.clicked.connect(
            lambda: self._change_recording_zoom(1)
        )
        self.recording_zoom_reset_btn.clicked.connect(self._reset_recording_zoom)

        controls.addWidget(self.recording_play_btn)
        controls.addWidget(self.recording_pause_btn)
        controls.addWidget(self.recording_stop_btn)
        controls.addSpacing(8)
        controls.addWidget(self.recording_zoom_out_btn)
        controls.addWidget(self.recording_zoom_in_btn)
        controls.addWidget(self.recording_zoom_reset_btn)
        controls.addStretch(1)
        controls.addWidget(self.recording_time_label)
        navigation_layout.addLayout(controls)

        self.recording_slider = QSlider(Qt.Orientation.Horizontal)
        self.recording_slider.setRange(0, 0)
        self.recording_slider.setToolTip("Przeciągnij, aby przejść do wybranej klatki")
        self.recording_slider.sliderPressed.connect(self._on_recording_slider_pressed)
        self.recording_slider.sliderReleased.connect(self._on_recording_slider_released)
        self.recording_slider.valueChanged.connect(self._on_recording_slider_changed)
        navigation_layout.addWidget(self.recording_slider)
        help_label = QLabel(
            "Przewijaj suwakiem. Kółko myszy powiększa obraz, a przeciąganie przesuwa podgląd."
        )
        help_label.setWordWrap(True)
        help_label.setObjectName("mutedText")
        navigation_layout.addWidget(help_label)
        self.playback_controls = navigation_box
        navigation_box.setEnabled(False)
        self.recording_path_edit.returnPressed.connect(self._load_recording_from_input)
        layout.addWidget(navigation_box)

        return page
