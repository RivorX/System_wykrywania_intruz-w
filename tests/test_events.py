from pathlib import Path
from collections import deque
from threading import Condition
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from unittest.mock import Mock, patch
import monitor.events_recording as events_module

from monitor.events import EventsMixin
from PyQt6.QtWidgets import QMessageBox


class WriterPressureTests(unittest.TestCase):
    def test_burst_does_not_throttle_grid_or_grow_for_one_clip(self):
        owner = EventsMixin()
        owner._event_writer_cond = Condition()
        owner._event_writer_stop = False
        owner._event_writer_latest_frames = {}
        owner._event_writer_prebuffer_frames = {}
        owner._event_writer_inflight_keys = set()
        owner._event_writer_queued_keys = set()
        owner._event_writer_queue = deque()
        owner._event_writer_threads = [object()]
        owner._writer_capacity = 8
        owner._writer_pressure_start = owner._writer_pressure_last = owner._writer_next_growth = 0
        owner._register_event_writer_pressure = Mock()
        owner._add_event_writer = Mock()
        rt = SimpleNamespace(event_clip_generation=1, frame_ts=1.0, event_writer_overruns=0)
        with patch("monitor.events_recording.time.monotonic", return_value=10.0) as clock:
            for _ in range(10):
                owner._enqueue_event_clip_frame("a", rt, object())
            owner._add_event_writer.assert_not_called()
            for _ in range(10):
                owner._enqueue_event_clip_frame("b", rt, object())
            owner._add_event_writer.assert_called_once()
            owner._register_event_writer_pressure.assert_not_called()
            for t in (10.7, 11.4, 12.1):
                clock.return_value = t
                for _ in range(3):
                    owner._enqueue_event_clip_frame("b", rt, object())
            owner._register_event_writer_pressure.assert_called_once()
            self.assertEqual(len(owner._event_writer_queue), 2)


class EventPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name) / "events"
        self.root.mkdir()
        self.owner = SimpleNamespace(events_output_dir=self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_only_media_inside_event_folder_is_managed(self) -> None:
        media = self.root / "clip.mp4"
        media.touch()
        outside = Path(self.temp.name) / "private.mp4"
        outside.touch()

        self.assertEqual(EventsMixin._managed_event_path(self.owner, str(media)), media.resolve())
        self.assertIsNone(EventsMixin._managed_event_path(self.owner, str(outside)))
        self.assertIsNone(EventsMixin._managed_event_path(self.owner, str(self.root / "index.json")))

    def test_symlink_cannot_escape_event_folder(self) -> None:
        outside = Path(self.temp.name) / "outside.mp4"
        outside.touch()
        link = self.root / "linked.mp4"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation is unavailable")
        self.assertIsNone(EventsMixin._managed_event_path(self.owner, str(link)))

    def test_prebuffer_stays_within_64_mib(self) -> None:
        from collections import deque

        class Owner(EventsMixin):
            events_prebuffer_seconds = 10.0
            events_clip_fps = 20.0
            events_save_annotated = False
            events_enabled = True

        owner = Owner()
        runtime = SimpleNamespace(event_prebuffer_frames=deque(), event_prebuffer_last_store_ts=0.0)
        frame = np.zeros((1500, 1500, 3), dtype=np.uint8)
        with patch.object(events_module.time, "perf_counter", side_effect=[float(i) * 2 for i in range(20)]):
            for _index in range(20):
                EventsMixin._store_event_prebuffer_frame(owner, runtime, frame, None)
        self.assertIs(runtime.event_prebuffer_frames[-1][1], frame)
        self.assertLessEqual(
            sum(stored.nbytes for _ts, stored in runtime.event_prebuffer_frames), 64 * 1024 * 1024
        )

    def test_prebuffer_budget_scales_with_sources_and_available_ram(self) -> None:
        budget = events_module._event_prebuffer_budget
        self.assertEqual(budget(1, 8 * 1024**3), 64 * 1024 * 1024)
        self.assertEqual(budget(8, 8 * 1024**3), 256 * 1024 * 1024)
        self.assertEqual(budget(8, 2 * 1024**3), 64 * 1024 * 1024)
        self.assertEqual(budget(1, 32 * 1024**2), 8 * 1024 * 1024)

    def test_prebuffer_sampling_uses_aggregate_per_source_limit(self) -> None:
        from collections import deque

        class Owner(EventsMixin):
            events_prebuffer_seconds = 10.0
            events_clip_fps = 20.0
            events_save_annotated = False
            events_enabled = True

        owner = Owner()
        runtime = SimpleNamespace(
            event_prebuffer_frames=deque(), event_prebuffer_last_store_ts=0.0, frame_ts=1.0
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch.object(owner, "_event_prebuffer_source_limit", return_value=40_000):
            owner._store_event_prebuffer_frame(runtime, frame, None)
            self.assertEqual(runtime.event_prebuffer_bytes, frame.nbytes)
            self.assertFalse(owner._event_needs_annotation(runtime))

    def test_annotation_hook_tracks_sampling_and_never_falls_back_to_raw(self) -> None:
        from collections import deque

        class Owner(EventsMixin):
            events_enabled = True
            events_save_annotated = True
            events_prebuffer_seconds = 2.0
            events_clip_fps = 10.0

        owner = Owner()
        frame = np.zeros((20, 20, 3), dtype=np.uint8)
        runtime = SimpleNamespace(
            frame_ts=5.0,
            last_input=frame,
            person_visible_since_ts=0.0,
            event_prebuffer_last_store_ts=0.0,
            event_prebuffer_frames=deque(),
        )
        self.assertTrue(owner._event_needs_annotation(runtime))
        owner._store_event_prebuffer_frame(runtime, frame, None)
        self.assertEqual(len(runtime.event_prebuffer_frames), 0)
        runtime.event_prebuffer_last_store_ts = 5.0
        self.assertFalse(owner._event_needs_annotation(runtime))

    def test_unindexed_media_is_preserved_and_not_imported(self) -> None:
        class Owner(EventsMixin):
            events_output_dir = self.root
            events_index_path = self.root / "index.json"
            events_max_saved = 1

        owner = Owner()
        owner.event_entries = []
        unrelated = self.root / "unindexed.mp4"
        unrelated.write_bytes(b"user data")
        owner._load_event_entries()

        self.assertEqual(owner.event_entries, [])
        self.assertEqual(unrelated.read_bytes(), b"user data")

    def test_clear_preserves_unindexed_media(self) -> None:
        class Owner(EventsMixin):
            events_output_dir = self.root
            events_index_path = self.root / "index.json"

            def _refresh_events_table(self):
                pass

            def _log(self, _message):
                pass

        owner = Owner()
        owner.event_entries = []
        unrelated = self.root / "unindexed.mp4"
        unrelated.write_bytes(b"user data")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            owner._clear_all_events()

        self.assertEqual(unrelated.read_bytes(), b"user data")

    def test_writer_timing_accounts_for_dropped_frames(self) -> None:
        self.assertEqual(EventsMixin._event_frame_repeat_schedule(5.0, 5.1, 30.0, 0.0)[0], 3)
        self.assertEqual(EventsMixin._event_frame_repeat_schedule(5.0, 5.5, 30.0, 0.0)[0], 15)
        self.assertEqual(EventsMixin._event_frame_repeat_schedule(5.0, 8.0, 30.0, 0.0)[0], 1)

        repeats = 1
        remainder = 0.0
        last_ts = 1.0
        for index in range(1, 101):
            timestamp = 1.0 + index * 0.1
            count, remainder = EventsMixin._event_frame_repeat_schedule(last_ts, timestamp, 30.0, remainder)
            repeats += count
            last_ts = timestamp
        self.assertEqual(repeats, 301)
        self.assertAlmostEqual(remainder, 0.0, places=6)

    def test_event_archive_renders_older_rows_incrementally(self) -> None:
        class Owner(EventsMixin):
            def __init__(self):
                self.refreshes = 0
                self._events_render_limit = 900
                self._events_filter_timer = None

            def _refresh_events_table(self, *_args, **_kwargs):
                self.refreshes += 1

        owner = Owner()
        owner._schedule_events_table_refresh()
        self.assertEqual(owner._events_render_limit, 300)
        self.assertEqual(owner.refreshes, 1)
        owner._show_more_events()
        self.assertEqual(owner._events_render_limit, 600)
        self.assertEqual(owner.refreshes, 2)

    def test_event_archive_filter_returns_parsed_datetime_for_render_reuse(self) -> None:
        from datetime import datetime

        class Owner(EventsMixin):
            def __init__(self):
                self.event_entries = [
                    {"timestamp": 1_700_000_000 + i, "source": "cam", "mode": "day"}
                    for i in range(5)
                ]
                self.parsed = 0

            def _event_datetime(self, entry):
                self.parsed += 1
                return datetime.fromtimestamp(entry["timestamp"])

        owner = Owner()

        rows = owner._filtered_event_rows()

        self.assertEqual(owner.parsed, len(owner.event_entries))
        self.assertEqual(len(rows), len(owner.event_entries))
        self.assertTrue(all(isinstance(row[2], datetime) for row in rows))
        self.assertEqual(
            [(index, entry) for index, entry, _dt in rows], owner._filtered_event_entries()
        )

    def test_archive_uses_one_time_range_for_overnight_filter_and_unique_periods(self):
        from datetime import datetime, time

        owner = EventsMixin()
        owner.event_entries = [
            {"timestamp": datetime(2020, 12, 31, hour).timestamp()}
            for hour in (1, 6, 12, 22, 23)
        ]
        owner.events_hour_filter_checkbox = Mock()
        owner.events_hour_from_edit, owner.events_hour_to_edit = Mock(), Mock()
        owner.events_hour_from_edit.time.return_value.toPyTime.return_value = time(22)
        owner.events_hour_to_edit.time.return_value.toPyTime.return_value = time(6)
        self.assertEqual([dt.hour for _, _, dt in owner._filtered_event_rows()], [23, 22, 6, 1])
        owner.events_hour_from_edit.time.assert_called_once()
        owner.events_hour_to_edit.time.assert_called_once()
        self.assertEqual([p["value"] for _, p in owner._event_period_options()],
                         ["all", "2020-W53", "2020-12", "2020"])

    def test_visibility_uses_distinct_fresh_evidence_and_resets_after_gap(self) -> None:
        class Owner(EventsMixin):
            events_min_person_count = 1
            events_linger_seconds = 0.0

        owner = Owner()
        runtime = SimpleNamespace(
            intruder_count=1,
            person_count=1,
            mode="day",
            last_infer_ts=10.1,
            infer_fps=2.0,
            evidence_ts=10.0,
            person_visible_since_ts=0.0,
            person_visible_duration_sec=0.0,
            event_saved_in_streak=False,
            event_clip_started_wall_ts=0.0,
            event_last_seen_ts=0.0,
            event_max_person_count=0,
            event_max_intruder_count=0,
            event_last_visibility_infer_ts=0.0,
            event_clip_writer=None,
            event_clip_temp_path=None,
            event_clip_frames_written=0,
        )
        owner._update_event_visibility_state("cam", runtime, 10.1)
        owner._update_event_visibility_state("cam", runtime, 10.2)
        self.assertEqual(runtime.person_visible_duration_sec, 0.0)
        runtime.evidence_ts = 10.5
        runtime.last_infer_ts = 10.6
        owner._update_event_visibility_state("cam", runtime, 10.6)
        self.assertAlmostEqual(runtime.person_visible_duration_sec, 0.5)
        with patch.object(owner, "_finalize_event_clip") as finalize:
            owner._update_event_visibility_state("cam", runtime, 12.7)
        finalize.assert_called_once()
        self.assertEqual(runtime.person_visible_since_ts, 0.0)

    def test_long_evidence_gap_finalizes_previous_clip_without_crediting_gap(self) -> None:
        class Owner(EventsMixin):
            events_min_person_count = 1
            events_linger_seconds = 0.0

        owner = Owner()
        runtime = SimpleNamespace(
            intruder_count=1,
            person_count=1,
            mode="day",
            last_infer_ts=10.1,
            infer_fps=2.0,
            evidence_ts=10.0,
            person_visible_since_ts=0.0,
            person_visible_duration_sec=0.0,
            event_saved_in_streak=False,
            event_clip_started_wall_ts=0.0,
            event_last_seen_ts=0.0,
            event_max_person_count=0,
            event_max_intruder_count=0,
            event_last_visibility_infer_ts=0.0,
            event_clip_writer=None,
            event_clip_temp_path=None,
            event_clip_frames_written=0,
        )
        owner._update_event_visibility_state("cam", runtime, 10.1)
        runtime.evidence_ts = 10.5
        runtime.last_infer_ts = 10.6
        owner._update_event_visibility_state("cam", runtime, 10.6)
        captured_duration = []
        with patch.object(
            owner,
            "_finalize_event_clip",
            side_effect=lambda _source, clip_runtime, _now: captured_duration.append(
                clip_runtime.person_visible_duration_sec
            ),
        ) as finalize:
            runtime.evidence_ts = 12.5
            runtime.last_infer_ts = 12.6
            owner._update_event_visibility_state("cam", runtime, 12.6)
        finalize.assert_called_once()
        self.assertAlmostEqual(captured_duration[0], 0.5)
        self.assertEqual(runtime.person_visible_since_ts, 12.5)
        self.assertEqual(runtime.person_visible_duration_sec, 0.0)


if __name__ == "__main__":
    unittest.main()
