from __future__ import annotations
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut, QTextCursor, QTextDocument, QSyntaxHighlighter, QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)


from monitor.ui_parts import page_header


class LogColors(QSyntaxHighlighter):
    def highlightBlock(self, text):
        if not text:
            return
        if text.startswith("[") and text[9:10] == "]":
            self.setFormat(0, 10, QColor("#7aa8d8"))
        message = text[11:].lower()
        if any(tag in message for tag in ("[error]", "błąd", "failed", "awaria")):
            self.setFormat(11, len(message), QColor("#ff9d9d"))
        elif any(tag in message for tag in ("[warn]", "ostrzeżenie", "timeout")):
            self.setFormat(11, len(message), QColor("#efc17d"))
        elif "[info]" in message:
            self.setFormat(11, len(message), QColor("#7ddcc9"))


class LogsPage:
    def _build_logs_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        header = page_header(
            "Dziennik aplikacji",
            "Sprawdź połączenia, działanie modeli i komunikaty o błędach.",
            "logs",
        )
        export = QPushButton("Eksportuj logi")
        export.setObjectName("primaryAction")
        export.clicked.connect(self._export_logs)
        header.layout().addWidget(export)
        layout.addWidget(header)

        search_row = QHBoxLayout()
        self.logs_search_edit = QLineEdit()
        self.logs_search_edit.setPlaceholderText("Szukaj w logach…  Ctrl+F")
        self.logs_search_edit.setClearButtonEnabled(True)
        self.logs_search_edit.returnPressed.connect(self._find_next_log)
        previous = QPushButton("Poprzedni")
        previous.clicked.connect(lambda: self._find_next_log(backwards=True))
        self.logs_find_next_btn = QPushButton("Następny")
        self.logs_find_next_btn.clicked.connect(self._find_next_log)
        self.logs_follow_checkbox = QCheckBox("Śledź nowe wpisy")
        self.logs_follow_checkbox.setChecked(True)
        search_row.addWidget(self.logs_search_edit, stretch=1)
        search_row.addWidget(previous)
        search_row.addWidget(self.logs_find_next_btn)
        search_row.addSpacing(12)
        search_row.addWidget(self.logs_follow_checkbox)
        layout.addLayout(search_row)

        self.logs_text = QPlainTextEdit()
        self.logs_text.setUndoRedoEnabled(False)
        self.log_colors = LogColors(self.logs_text.document())
        self.logs_text.setReadOnly(True)
        self.logs_text.setObjectName("logConsole")
        self.logs_text.setAccessibleName("Wpisy dziennika")
        self.logs_follow_checkbox.toggled.connect(self._follow_logs)
        layout.addWidget(self.logs_text, stretch=1)

        self.logs_find_shortcut = QShortcut(QKeySequence.StandardKey.Find, page)
        self.logs_find_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.logs_find_shortcut.activated.connect(self._focus_log_search)

        button_row = QHBoxLayout()
        self.logs_feedback = QLabel()
        self.logs_feedback.setObjectName("mutedText")
        self.logs_search_edit.textChanged.connect(self.logs_feedback.clear)
        clear_btn = QPushButton("Wyczyść dziennik")
        clear_btn.setObjectName("dangerAction")
        clear_btn.clicked.connect(self._confirm_clear_logs)
        self.logs_count = QLabel()
        self.logs_count.setObjectName("mutedText")
        self.logs_text.blockCountChanged.connect(self._update_log_count)
        button_row.addWidget(self.logs_count)
        button_row.addSpacing(10)
        button_row.addWidget(self.logs_feedback)
        button_row.addStretch()
        button_row.addWidget(clear_btn)
        layout.addLayout(button_row)

        self.logs_text.setPlainText("".join(f"{line}\n" for line in self._log_entries))
        cursor = self.logs_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.logs_text.setTextCursor(cursor)

        self._update_log_count()
        return page

    def _update_log_count(self):
        self.logs_count.setText(f"Wiersze: {max(0, self.logs_text.blockCount() - 1)}")

    def _focus_log_search(self) -> None:
        self.logs_search_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.logs_search_edit.selectAll()

    def _confirm_clear_logs(self) -> None:
        reply = QMessageBox.question(
            self,
            "Wyczyścić dziennik?",
            "Wpisy bieżącej sesji zostaną usunięte. Zapisane pliki pozostaną na dysku.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.logs_search_edit.clear()
            self.logs_feedback.clear()
            self._clear_logs()

    def _follow_logs(self, enabled: bool) -> None:
        if enabled:
            self.logs_text.moveCursor(QTextCursor.MoveOperation.End)
            self.logs_text.ensureCursorVisible()
            self.logs_feedback.clear()

    def _find_next_log(self, *, backwards: bool = False) -> None:
        query = self.logs_search_edit.text().strip()
        self.logs_search_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        if not query:
            return
        document = self.logs_text.document()
        flags = QTextDocument.FindFlag.FindBackward if backwards else QTextDocument.FindFlag(0)
        found = document.find(query, self.logs_text.textCursor(), flags)
        if found.isNull():
            start = QTextCursor(document)
            if backwards:
                start.movePosition(QTextCursor.MoveOperation.End)
            found = document.find(query, start, flags)
        if found.isNull():
            self.logs_feedback.setText("Brak wyników. Spróbuj innej frazy.")
            return
        self.logs_follow_checkbox.setChecked(False)
        self.logs_text.setTextCursor(found)
        self.logs_text.ensureCursorVisible()
        self.logs_feedback.setText(f"Wiersz {found.blockNumber() + 1}  ·  Śledzenie nowych wpisów wstrzymane")
