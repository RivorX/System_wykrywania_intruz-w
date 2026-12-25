import numpy as np
import unittest

from monitor.tracking import IoUTracker


class IoUTrackerTests(unittest.TestCase):
    def test_keeps_ids_for_overlapping_boxes_deterministically(self):
        tracker = IoUTracker(iou_threshold=0.2)
        first = np.array([[0, 0, 10, 10, 0.9, 0], [30, 0, 40, 10, 0.8, 0]], dtype=np.float32)
        tracks = tracker.update(first)
        ids = [track_id for _, track_id in tracks]

        moved = np.array([[31, 0, 41, 10, 0.8, 0], [1, 0, 11, 10, 0.9, 0]], dtype=np.float32)
        updated = tracker.update(moved)
        self.assertEqual([track_id for _, track_id in updated], [ids[1], ids[0]])

    def test_expires_missed_tracks_and_handles_empty_frames(self):
        tracker = IoUTracker(iou_threshold=0.2, max_age=2)
        row = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
        old_id = tracker.update(row)[0][1]
        self.assertEqual(tracker.update(np.empty((0, 6), dtype=np.float32)), [])
        self.assertEqual(tracker.update(np.empty((0, 6), dtype=np.float32)), [])
        new_id = tracker.update(row)[0][1]
        self.assertNotEqual(new_id, old_id)

    def test_reset_starts_fresh_namespace(self):
        tracker = IoUTracker()
        row = np.array([[0, 0, 10, 10, 0.9, 0]], dtype=np.float32)
        self.assertEqual(tracker.update(row)[0][1], 1)
        tracker.reset()
        self.assertEqual(tracker.update(row)[0][1], 1)

    def test_motion_prediction_preserves_ids_through_crossing(self):
        tracker = IoUTracker(iou_threshold=0.15, max_age=3)

        def rows(left, right):
            return np.array(
                [[left, 0, left + 10, 10, 0.9, 0], [right, 0, right + 10, 10, 0.9, 0]], dtype=np.float32
            )

        ids = [tid for _, tid in tracker.update(rows(0, 30))]
        tracker.update(rows(7, 23))
        crossed = tracker.update(rows(14, 16))
        self.assertEqual([tid for _, tid in crossed], ids)

    def test_motion_prediction_recovers_after_short_occlusion(self):
        tracker = IoUTracker(iou_threshold=0.1, max_age=3)
        row = lambda x: np.array([[x, 0, x + 10, 10, 0.9, 0]], dtype=np.float32)
        track_id = tracker.update(row(0))[0][1]
        tracker.update(row(5))
        tracker.update(np.empty((0, 6), dtype=np.float32))
        recovered = tracker.update(row(15))[0][1]
        self.assertEqual(recovered, track_id)

    def test_assignment_keeps_both_ids_when_one_detection_is_ambiguous(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                tracker = IoUTracker(iou_threshold=0.2)
                initial = np.array(
                    [[0, 0, 10, 10, 0.9, 0], [10, 0, 20, 10, 0.9, 0]], dtype=np.float32
                )
                ids = [track_id for _, track_id in tracker.update(initial)]

                # One detection is eligible for either track; the other only
                # for the first. Keep both identities in either row order.
                moved = np.array(
                    [[4, 0, 14, 10, 0.9, 0], [-6, 0, 4, 10, 0.9, 0]], dtype=np.float32
                )
                if reverse:
                    moved = moved[::-1]
                updated = tracker.update(moved)
                expected = [ids[0], ids[1]] if reverse else [ids[1], ids[0]]
                self.assertEqual([track_id for _, track_id in updated], expected)

    def test_ambiguous_neighbor_does_not_displace_an_exact_match(self):
        for reverse in (False, True):
            tracker = IoUTracker()
            initial = np.array([[0, 0, 10, 10, .9, 0], [10, 0, 20, 10, .9, 0]], np.float32)
            tracker.update(initial)
            moved = initial.copy()
            moved[1, [0, 2]] -= 6
            tracks = tracker.update(moved[::-1] if reverse else moved)
            self.assertEqual([tid for _, tid in tracks], [2, 1] if reverse else [1, 2])

    def test_reliable_ids_only_include_clean_consecutive_matches(self):
        tracker = IoUTracker(iou_threshold=0.2)
        row = lambda x: np.array([[x, 0, x + 20, 40, 0.9, 0]], dtype=np.float32)

        track_id = tracker.update(row(0))[0][1]
        self.assertEqual(tracker.reliable_ids, set())
        self.assertEqual(tracker.update(row(2))[0][1], track_id)
        self.assertEqual(tracker.reliable_ids, {track_id})

        tracker.update(np.empty((0, 6), dtype=np.float32))
        self.assertEqual(tracker.reliable_ids, set())
        self.assertEqual(tracker.update(row(6))[0][1], track_id)
        self.assertEqual(tracker.reliable_ids, set())

    def test_reliable_ids_are_cleared_on_reset(self):
        tracker = IoUTracker()
        rows = np.array([[0, 0, 20, 40, 0.9, 0]], dtype=np.float32)
        tracker.update(rows)
        tracker.update(rows)
        self.assertEqual(tracker.reliable_ids, {1})
        tracker.reset()
        self.assertEqual(tracker.reliable_ids, set())

    def test_half_width_truncation_remains_reliable(self):
        tracker = IoUTracker(iou_threshold=0.5)
        full = np.array([[10, 0, 50, 80, 0.9, 0]], dtype=np.float32)
        truncated = np.array([[20, 0, 40, 80, 0.9, 0]], dtype=np.float32)
        track_id = tracker.update(full)[0][1]
        matched = tracker.update(truncated)
        self.assertEqual(matched[0][1], track_id)
        self.assertEqual(tracker.reliable_ids, {track_id})
        self.assertEqual(tracker.update(truncated)[0][1], track_id)
        self.assertEqual(tracker.reliable_ids, {track_id})

    def test_crossing_overlap_keeps_ids_but_marks_frame_unreliable(self):
        tracker = IoUTracker(iou_threshold=0.15, max_age=3)
        rows = lambda left, right: np.array(
            [[left, 0, left + 20, 40, 0.9, 0], [right, 0, right + 20, 40, 0.9, 0]],
            dtype=np.float32,
        )
        ids = [tid for _, tid in tracker.update(rows(0, 60))]
        tracker.update(rows(12, 48))
        crossed = tracker.update(rows(24, 36))
        self.assertEqual([tid for _, tid in crossed], ids)
        self.assertEqual(tracker.reliable_ids, set())

    def test_timestamp_prediction_handles_variable_frame_intervals(self):
        tracker = IoUTracker(iou_threshold=0.1, max_age=4)
        row = lambda x: np.array([[x, 0, x + 20, 40, 0.9, 0]], dtype=np.float32)
        track_id = tracker.update(row(0), timestamp=100.0)[0][1]
        tracker.update(row(10), timestamp=100.1)
        tracker.update(np.empty((0, 6), dtype=np.float32), timestamp=100.2)
        recovered = tracker.update(row(30), timestamp=100.3)
        self.assertEqual(recovered[0][1], track_id)
        self.assertEqual(tracker.reliable_ids, set())

    def test_large_jump_is_not_reliable(self):
        tracker = IoUTracker(iou_threshold=0.1)
        row = lambda x: np.array([[x, 0, x + 20, 40, 0.9, 0]], dtype=np.float32)
        track_id = tracker.update(row(0))[0][1]
        tracker.update(row(8))
        moved = tracker.update(row(90))
        self.assertEqual(tracker.reliable_ids, set())
        self.assertNotEqual(moved[0][1], track_id)

    def test_timestamp_must_be_finite_and_increasing(self):
        tracker = IoUTracker()
        rows = np.array([[0, 0, 20, 40, 0.9, 0]], dtype=np.float32)
        tracker.update(rows, timestamp=1.0)
        with self.assertRaises(ValueError):
            tracker.update(rows, timestamp=1.0)
        with self.assertRaises(ValueError):
            tracker.update(rows, timestamp=float("nan"))

    def test_partial_halves_after_three_full_frames_stay_reliable_at_10_fps(self):
        tracker = IoUTracker(iou_threshold=0.25, max_age=4)
        full = np.array(
            [[50, 20, 90, 220, 0.9, 0], [130, 20, 170, 220, 0.9, 0]], dtype=np.float32
        )
        for frame in range(3):
            tracks = tracker.update(full, timestamp=frame / 10.0)
        ids = [track_id for _, track_id in tracks]

        partial = np.array(
            [[50, 20, 90, 120, 0.9, 0], [130, 120, 170, 220, 0.9, 0]], dtype=np.float32
        )
        updated = tracker.update(partial, timestamp=0.3)
        self.assertEqual([track_id for _, track_id in updated], ids)
        self.assertEqual(tracker.reliable_ids, set(ids))

    def test_partial_half_side_relocation_does_not_keep_old_identity(self):
        tracker = IoUTracker(iou_threshold=0.25, max_age=4)
        full = np.array(
            [[50, 20, 90, 220, 0.9, 0], [130, 20, 170, 220, 0.9, 0]], dtype=np.float32
        )
        for frame in range(3):
            tracks = tracker.update(full, timestamp=frame / 10.0)
        ids = [track_id for _, track_id in tracks]
        top_bottom = np.array(
            [[50, 20, 90, 120, 0.9, 0], [130, 120, 170, 220, 0.9, 0]], dtype=np.float32
        )
        tracker.update(top_bottom, timestamp=0.3)

        swapped_halves = np.array(
            [[50, 120, 90, 220, 0.9, 0], [130, 20, 170, 120, 0.9, 0]], dtype=np.float32
        )
        relocated = tracker.update(swapped_halves, timestamp=0.4)
        self.assertTrue(all(track_id not in ids for _, track_id in relocated))
        self.assertEqual(tracker.reliable_ids, set())

    def test_new_track_in_mixed_frame_does_not_start_with_a_miss(self):
        tracker = IoUTracker(iou_threshold=0.2, max_age=1)
        first = np.array([[0, 0, 20, 40, 0.9, 0]], dtype=np.float32)
        original_id = tracker.update(first)[0][1]
        mixed = np.array(
            [[2, 0, 22, 40, 0.9, 0], [100, 0, 120, 40, 0.9, 0]], dtype=np.float32
        )
        mixed_tracks = tracker.update(mixed)
        new_id = mixed_tracks[1][1]
        self.assertNotEqual(new_id, original_id)

        next_frame = np.array([[102, 0, 122, 40, 0.9, 0]], dtype=np.float32)
        self.assertEqual(tracker.update(next_frame)[0][1], new_id)

    def test_exact_overlap_with_reordered_detections_is_never_reliable(self):
        tracker = IoUTracker()
        def pair(x, y):
            return np.array([[a, 0, a + 20, 50, .9, 0] for a in (x, y)], np.float32)
        tracker.update(pair(0, 40))
        tracker.update(pair(10, 30))
        crossing = tracker.update(pair(20, 20))
        self.assertEqual(len({tid for _, tid in crossing}), 2)
        self.assertFalse(tracker.reliable_ids)
        self.assertEqual([tid for _, tid in tracker.update(pair(10, 30))], [2, 1])

    def test_stopped_person_can_recover_id_but_not_trust_after_gap(self):
        tracker = IoUTracker()
        def row(x):
            return np.array([[x, 0, x + 20, 80, .9, 0]], np.float32)
        original = tracker.update(row(0))[0][1]
        tracker.update(row(18))
        for _ in range(4):
            tracker.update(np.empty((0, 6), np.float32))
        self.assertEqual(tracker.update(row(18))[0][1], original)
        self.assertFalse(tracker.reliable_ids)
