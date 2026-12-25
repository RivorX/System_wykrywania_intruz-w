from types import SimpleNamespace
import unittest

import numpy as np

from monitor.common import PendingAnnotation
from monitor.live import LiveMixin


class PendingAnnotationTests(unittest.TestCase):
    def test_capture_is_lazy_and_keeps_option_snapshot(self):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        frame[0, 0] = (1, 2, 3)
        calls = []

        def render(source, **options):
            calls.append(options)
            result = source.copy()
            result[0, 0] = options["color"]
            return result

        annotation = PendingAnnotation.capture(frame, render, color=(4, 5, 6), boxes=[])
        self.assertEqual(calls, [])
        self.assertEqual(annotation.shape, frame.shape)
        self.assertEqual(annotation.nbytes, frame.nbytes)
        self.assertIs(annotation.frame, frame)
        rendered = annotation.render()
        self.assertEqual(calls, [{"color": (4, 5, 6), "boxes": ()}])
        self.assertEqual(tuple(rendered[0, 0]), (4, 5, 6))
        self.assertEqual(tuple(frame[0, 0]), (1, 2, 3))

    def test_small_grid_defers_clip_annotation(self):
        owner, runtime, frame = self._owner(50)
        owner._process_live_source("cam", runtime, "day", 0.0, 1.0)
        clip = owner.captured_clip
        self.assertIsInstance(clip, PendingAnnotation)
        self.assertEqual(owner.draws, 0)
        self.assertEqual(tuple(clip.render()[0, 0]), (9, 8, 7))
        self.assertEqual(owner.draws, 1)

    def test_tick_submits_both_cameras_before_drawing_or_recording(self):
        owner, first, _ = self._owner(50)
        _, second, _ = self._owner(50)
        owner.runtimes = {"cam": first, "other": second}
        owner.tiles["other"] = owner.tiles["cam"]
        owner.security_cfg = {"mode": "day"}
        owner._get_enabled_sources = lambda: [{"name": name} for name in owner.runtimes]
        owner._effective_model_target_fps = lambda: float("inf")
        owner._active_inference_model = lambda mode: None
        for name in ("_publish_finished_clips", "_refresh_provider_status", "_maybe_adjust_live_timer_interval",
                     "_maybe_flush_debug_profile", "_apply_async_inference_updates", "_tick_quality"):
            setattr(owner, name, lambda *_: None)
        calls = []
        owner._prepare_camera_frame = lambda name, *_: name
        def publish(names):
            self.assertEqual(names, ["cam", "other"])
            calls.extend(("infer", name) for name in names)
        owner._publish_inference_frames = publish
        owner._maybe_capture_event_snapshot = lambda name, *_: calls.append(("record", name))
        owner._refresh_tile = lambda name: calls.append(("draw", name))
        owner._tick_live()
        self.assertEqual(calls, [
            ("infer", "cam"), ("infer", "other"), ("record", "cam"), ("draw", "cam"),
            ("record", "other"), ("draw", "other"),
        ])

    def test_large_grid_uses_one_synchronous_annotation_for_display_and_clip(self):
        owner, runtime, _frame = self._owner(80)
        owner._process_live_source("cam", runtime, "day", 0.0, 1.0)
        self.assertEqual(owner.draws, 1)
        self.assertIs(owner.displayed, owner.captured_clip)
        self.assertIsInstance(owner.captured_clip, np.ndarray)

    @staticmethod
    def _owner(canvas_size):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        class Owner(LiveMixin):
            def __init__(self):
                self.events_enabled = True
                self.zoom_levels = {"cam": 1.0}
                self.focused_source = ""
                self.tiles = {"cam": SimpleNamespace(isVisible=lambda: True, canvas=SimpleNamespace(
                    width=lambda: canvas_size, height=lambda: canvas_size
                ))}
                self.draws = 0
                self.captured_clip = None
                self.displayed = None

            def _read_frame(self, _runtime):
                return frame, True

            def _enqueue_inference_frame(self, *_args):
                pass

            def _update_event_visibility_state(self, *_args):
                pass

            def _event_needs_annotation(self, _runtime):
                return True

            def _decorate_live_frame(self, source, **_options):
                self.draws += 1
                result = source.copy()
                result[0, 0] = (9, 8, 7)
                return result

            def _maybe_capture_event_snapshot(self, _name, _runtime, _raw, clip):
                self.captured_clip = clip

            def _store_event_prebuffer_frame(self, *_args):
                pass

            def _grid_preview(self, _frame, _canvas, _runtime, _name, decorated):
                self.displayed = decorated
                return decorated

            def _refresh_tile(self, *_args):
                pass

            def isMinimized(self):
                return False

            def _is_fullscreen_visible(self):
                return False

        owner = Owner()
        runtime = SimpleNamespace(
            last_input=frame,
            mode="day",
            last_tick_ts=0.0,
            fps=0.0,
            next_infer_ts=0.0,
            last_infer_ts=0.0,
            evidence_ts=0.0,
            last_decorated_infer_ts=0.0,
            inference_error="",
            status="AI ...",
            person_count=0,
            intruder_count=0,
            alert=False,
            last_boxes=[],
            frame_ts=1.0,
            capture_last_consumed_seq=1,
            last_render_ts=0.0,
            last_output=None,
        )
        return owner, runtime, frame


if __name__ == "__main__":
    unittest.main()
