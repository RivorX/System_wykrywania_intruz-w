"""Focused widget checks for dense operator source lists."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Keep the production application's Windows import order (ORT before Qt).
import onnxruntime  # noqa: F401
from PyQt6.QtWidgets import QApplication, QComboBox, QLineEdit, QTableWidget, QTableWidgetItem

from monitor.events_page import EventsPage
from monitor.sources_page import SourcesPage


class _SourceFilterHarness:
    _filter_source_rows = SourcesPage._filter_source_rows

    def __init__(self):
        self.source_search_edit = QLineEdit()
        self.source_search_status = QLineEdit()
        self.source_table = QTableWidget(3, 3)
        for row, values in enumerate(
            (
                ("Wejście", "Kamera sieciowa", "rtsp://hall/cam1"),
                ("Magazyn", "Kamera USB", "0"),
                ("Parking", "Plik wideo", "parking.mp4"),
            )
        ):
            for column, value in enumerate(values):
                self.source_table.setItem(row, column, QTableWidgetItem(value))


class MonitorSourceFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_search_filters_by_any_visible_source_column(self):
        page = _SourceFilterHarness()

        page.source_search_edit.setText("hall")
        page._filter_source_rows()
        self.assertFalse(page.source_table.isRowHidden(0))
        self.assertTrue(page.source_table.isRowHidden(1))
        self.assertTrue(page.source_table.isRowHidden(2))
        self.assertEqual(page.source_search_status.text(), "Pokazano 1 z 3 źródeł")

        page.source_search_edit.clear()
        page._filter_source_rows()
        self.assertFalse(any(page.source_table.isRowHidden(row) for row in range(3)))
        self.assertEqual(page.source_search_status.text(), "Wszystkie źródła: 3")

    def test_hiding_selected_row_clears_selection(self):
        page = _SourceFilterHarness()
        page.source_table.selectRow(0)
        page.source_search_edit.setText("parking")
        page._filter_source_rows()
        self.assertFalse(page.source_table.selectionModel().hasSelection())
        self.assertFalse(page.source_table.isRowHidden(2))

    def test_event_camera_filter_supports_case_insensitive_substring_search(self):
        combo = QComboBox()
        combo.addItems(["Wszystkie kamery", "Wejście główne", "Parking nocny"])
        EventsPage._configure_events_camera_filter(combo)
        completer = combo.completer()
        completer.setCompletionPrefix("PARK")
        matches = [
            completer.completionModel().index(row, 0).data()
            for row in range(completer.completionModel().rowCount())
        ]
        self.assertEqual(matches, ["Parking nocny"])
        self.assertEqual(combo.currentIndex(), 0)
        self.assertEqual(combo.count(), 3)
        combo.setCurrentIndex(1)
        combo.setEditText("PARK")
        combo.lineEdit().editingFinished.emit()
        self.assertEqual(combo.currentText(), "Wejście główne")


if __name__ == "__main__":
    unittest.main()
