from __future__ import annotations
import time
from typing import Any
import numpy as np
from monitor.common import (
    UNIFORM_TOP_DEFAULT,
    UNIFORM_BOTTOM_DEFAULT,
    UNIFORM_COLOR_TOLERANCE_DEFAULT,
    UNIFORM_MIN_MASK_PIXELS_DEFAULT,
    PersonDetection,
    _normalize_hex_color,
    _hex_to_bgr,
    _mask_row_percentile_bounds,
    _extract_mask_roi_for_detection,
    _clamp,
    _uniform_color_tolerance,
    SourceRuntime,
)
from monitor.uniform_color import RegionEvidence, distinct_garments, region_evidence
from monitor.native_uniform import classify
from monitor.uniform_history import UniformHistory
from monitor.outlines import silhouette


def _classify_uniform_evidence(upper: bool | None, lower: bool | None) -> tuple[bool, bool | None]:
    if upper is False or lower is False:
        return True, False
    if upper is True and lower is True:
        return False, True
    return True, None


def _apply_uniform_evidence(
    detection: PersonDetection,
    valid: bool,
    upper: RegionEvidence,
    lower: RegionEvidence,
    top: tuple[int, int, int],
    bottom: tuple[int, int, int],
) -> None:
    """Make one alarm decision for both the native and OpenCV paths."""
    if not valid:
        upper = lower = RegionEvidence()
    elif detection.uniform_partial:
        # Near the waist a sliver of belt or hem can contain thousands of
        # pixels but is not representative of the missing garment. Keep an
        # outright color conflict; discard inconclusive narrow strips.
        start, end = detection.uniform_span
        old_start, old_end = detection.uniform_reference
        height = old_end - old_start
        if abs(start - old_start) <= abs(end - old_end):
            visible = end - start - height * .55
            if visible < height * .32 / 3 and (lower.support is None or lower.support >= .25):
                lower = RegionEvidence()
        else:
            visible = end - start - height * .54
            if visible < height * .27 / 3 and (upper.support is None or upper.support >= .25):
                upper = RegionEvidence()
    detection.has_segmentation = valid
    detection.upper_match, detection.lower_match = upper.match, lower.match
    detection.upper_support, detection.lower_support = upper.support, lower.support
    detection.visible_section_count = int(upper.match is not None) + int(lower.match is not None)
    intruder, match = _classify_uniform_evidence(upper.match, lower.match)
    # Two overlapping color ranges can both accept a single fabric. Keep the
    # per-section measurements for diagnostics, but never clear the alarm then.
    detection.uniform_ambiguous = match is True and not distinct_garments(upper, lower, top, bottom)
    if detection.uniform_ambiguous:
        intruder, match = True, None
    detection.is_intruder, detection.uniform_match = intruder, match
    detection.label = "nieznany" if match is None else ("intruz" if intruder else "pracownik")


class DetectionMixin:
    def _predict_detection_batch(self, frames: list[np.ndarray]) -> list[Any]:
        if self.model is None:
            raise RuntimeError("Model not loaded.")
        if not frames:
            return []

        with self._model_lock:
            return self._results_to_list(self.model.predict(source=frames, **self.predict_kwargs))

    @staticmethod
    def _results_to_list(results: Any) -> list[Any]:
        if isinstance(results, list):
            return results
        return list(results)

    def _extract_person_box_arrays(
        self,
        result: Any,
    ) -> tuple[list[PersonDetection], np.ndarray | None, np.ndarray | None]:
        box_extract_started_ts = time.perf_counter()
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is None:
            self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
            return [], None, None

        try:
            xyxy = np.asarray(raw_boxes.xyxy, dtype=np.float32)
            conf = np.asarray(raw_boxes.conf, dtype=np.float32).reshape(-1)
            cls = np.asarray(raw_boxes.cls, dtype=np.float32).reshape(-1)
        except Exception:  # noqa: BLE001
            self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
            return [], None, None

        if xyxy.ndim != 2 or xyxy.shape[1] < 4:
            self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
            return [], None, None

        row_count = int(xyxy.shape[0])
        if row_count <= 0:
            self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
            return [], None, None

        if (
            conf.size != row_count
            or cls.size != row_count
            or not (np.isfinite(xyxy).all() and np.isfinite(conf).all() and np.isfinite(cls).all())
        ):
            raise ValueError("Invalid detection output")
        keep_mask = (cls == 0) & (xyxy[:, 2] > xyxy[:, 0]) & (xyxy[:, 3] > xyxy[:, 1])
        keep_indices = np.flatnonzero(keep_mask).astype(np.int32)
        if keep_indices.size == 0:
            self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
            return [], None, None

        # The model normally returns people only. Avoid three advanced-index
        # copies, column_stack and a dtype conversion on this common path.
        selected = slice(None) if keep_indices.size == row_count else keep_indices
        raw_box_array = np.empty((keep_indices.size, 6), dtype=np.float32)
        raw_box_array[:, :4] = xyxy[selected, :4]
        raw_box_array[:, 4] = conf[selected]
        raw_box_array[:, 5] = 0  # keep_mask accepts only the person class.
        detections = [
            PersonDetection(int(x1), int(y1), int(x2), int(y2), score, track_id=None)
            for x1, y1, x2, y2, score, _ in raw_box_array.tolist()
        ]

        self._profile_add("box_extract", time.perf_counter() - box_extract_started_ts)
        return detections, keep_indices, raw_box_array

    def _predict_batch_for_mode(self, frames: list[np.ndarray], mode: str) -> list[Any]:
        predict_started_ts = time.perf_counter()
        if mode == "day" and self._uniform_detection_enabled() and self.day_seg_model is not None:
            with self._model_lock:
                results = self._results_to_list(
                    self.day_seg_model.predict(source=frames, **self.day_seg_predict_kwargs)
                )
            self._profile_add("predict", time.perf_counter() - predict_started_ts, units=len(frames))
            return results
        results = self._predict_detection_batch(frames)
        self._profile_add("predict", time.perf_counter() - predict_started_ts, units=len(frames))
        return results

    def _extract_person_boxes(self, result: Any) -> list[PersonDetection]:
        detections, _keep_indices, _raw_box_array = self._extract_person_box_arrays(result)
        return detections

    def _extract_person_segmentation_masks(
        self,
        result: Any,
        pre_extracted: tuple[list[PersonDetection], np.ndarray | None] | None = None,
    ) -> tuple[list[PersonDetection], np.ndarray | None]:
        if pre_extracted is None:
            detections, keep_indices, _raw_box_array = self._extract_person_box_arrays(result)
        else:
            detections, keep_indices = pre_extracted
        if not detections:
            return [], None

        raw_masks = getattr(result, "masks", None)
        if raw_masks is None:
            return detections, None

        try:
            mask_array = np.asarray(raw_masks.data)
            if mask_array.ndim != 3:
                return detections, None
            if keep_indices is None or keep_indices.size <= 0:
                return detections, None

            selected_indices = keep_indices[keep_indices < int(mask_array.shape[0])]
            if selected_indices.size == 0:
                return detections, None

            # keep_indices are sorted and unique. Matching the length and both
            # endpoints therefore proves this is the full identity selection,
            # without allocating an arange and comparing every index each frame.
            is_identity = (
                selected_indices.size == mask_array.shape[0]
                and selected_indices[0] == 0
                and selected_indices[-1] == mask_array.shape[0] - 1
            )
            selected_masks = mask_array if is_identity else mask_array[selected_indices]
            if selected_masks.ndim != 3:
                return detections, None
            return detections, np.ascontiguousarray(selected_masks)
        except Exception:  # noqa: BLE001
            return detections, None

    def _analyze_day_uniform_detections(
        self,
        source_name: str,
        frame: np.ndarray,
        result: Any,
        tracked_boxes: list[PersonDetection],
        pre_extracted: tuple[list[PersonDetection], np.ndarray | None] | None = None,
        history: UniformHistory | None = None,
        uniform_cfg: dict | None = None,
    ) -> list[PersonDetection]:
        uniform_started_ts = time.perf_counter()
        if not tracked_boxes:
            self._profile_add("uniform", time.perf_counter() - uniform_started_ts)
            return []

        # IoUTracker assigns IDs in detection order, preserving mask indices.
        cfg = self.uniform_cfg if uniform_cfg is None else uniform_cfg
        tolerance = _uniform_color_tolerance(
            cfg.get("color_tolerance", UNIFORM_COLOR_TOLERANCE_DEFAULT)
        )
        min_pixels = max(20, int(cfg.get("min_mask_pixels", UNIFORM_MIN_MASK_PIXELS_DEFAULT)))
        center_band_fraction = _clamp(float(cfg.get("center_band_fraction", 0.6)), 0.3, 1.0)
        target_upper_hex = _normalize_hex_color(
            cfg.get("top_color", UNIFORM_TOP_DEFAULT), UNIFORM_TOP_DEFAULT
        )
        target_lower_hex = _normalize_hex_color(
            cfg.get("bottom_color", UNIFORM_BOTTOM_DEFAULT), UNIFORM_BOTTOM_DEFAULT
        )
        target_upper_bgr = _hex_to_bgr(target_upper_hex)
        target_lower_bgr = _hex_to_bgr(target_lower_hex)
        fast = classify(
            frame, getattr(result, "masks", None),
            pre_extracted[1] if pre_extracted else None, tracked_boxes,
            target_upper_bgr, target_lower_bgr, tolerance, center_band_fraction, min_pixels,
        )
        if fast is not None:
            for detection, (valid, upper, lower) in zip(tracked_boxes, fast, strict=True):
                _apply_uniform_evidence(detection, valid, upper, lower, target_upper_bgr, target_lower_bgr)
                if history is not None:
                    history.observe(detection, upper, lower)
        else:
            _, selected_masks = self._extract_person_segmentation_masks(result, pre_extracted=pre_extracted)
            for index, detection in enumerate(tracked_boxes):
                mask = selected_masks[index] if selected_masks is not None and index < len(selected_masks) else None
                roi = _extract_mask_roi_for_detection(mask, detection, frame.shape)
                upper = lower = RegionEvidence()
                bounds = None
                if roi is not None:
                    working_mask, clipped_bbox = roi
                    detection.outline = silhouette(
                        working_mask, clipped_bbox, frame.shape, getattr(result.masks, "imgsz", 640)
                    )
                    bounds = _mask_row_percentile_bounds(working_mask, detection, clipped_bbox[1])
                    if bounds is not None:
                        x1, y1, x2, y2 = clipped_bbox
                        frame_roi = frame[y1:y2, x1:x2]
                        upper = region_evidence(
                            frame_roi, working_mask, *bounds[:2], target_upper_bgr, tolerance,
                            center_band_fraction=center_band_fraction, min_pixels=min_pixels,
                        )
                        lower = region_evidence(
                            frame_roi, working_mask, *bounds[2:], target_lower_bgr, tolerance,
                            center_band_fraction=center_band_fraction, min_pixels=min_pixels,
                        )
                _apply_uniform_evidence(
                    detection, bounds is not None, upper, lower, target_upper_bgr, target_lower_bgr
                )
                if history is not None:
                    history.observe(detection, upper, lower)

        self._profile_add("uniform", time.perf_counter() - uniform_started_ts)
        return tracked_boxes

    def _extract_tracked_person_boxes(
        self,
        source_name: str,
        runtime: SourceRuntime | None,
        result: Any,
        frame: np.ndarray,
        mode: str = "day",
        pre_extracted: tuple[list[PersonDetection], np.ndarray | None, np.ndarray | None] | None = None,
        timestamp: float | None = None,
    ) -> list[PersonDetection]:
        if not self.tracker_enabled:
            if pre_extracted is not None:
                return pre_extracted[0]
            return self._extract_person_boxes(result)

        if pre_extracted is None:
            raw_detections, _keep_indices, raw_box_array = self._extract_person_box_arrays(result)
        else:
            raw_detections, _keep_indices, raw_box_array = pre_extracted
        if raw_box_array is None:
            raw_box_array = np.empty((0, 6), dtype=np.float32)

        with self._infer_lock:
            tracker = self.trackers.get(source_name)
        if tracker is None:
            self._reset_tracker_for_source(source_name, runtime)
            with self._infer_lock:
                tracker = self.trackers.get(source_name)
            if tracker is None:
                return raw_detections

        try:
            tracker_started_ts = time.perf_counter()
            tracks = tracker.update(raw_box_array, timestamp=timestamp)
            self._profile_add("tracker", time.perf_counter() - tracker_started_ts)
        except Exception as exc:  # noqa: BLE001
            now_ts = time.perf_counter()
            last_warn_ts = float(self._tracker_warn_last_ts.get(source_name, 0.0))
            if (now_ts - last_warn_ts) >= 2.0:
                self._tracker_warn_last_ts[source_name] = now_ts
                self._queue_async_notice(
                    f"[warn] Tracker failed on '{source_name}', fallback to raw detections: {exc}"
                )
            self._reset_tracker_for_source(source_name, runtime)
            return raw_detections

        for detection, (_, track_id) in zip(raw_detections, tracks, strict=True):
            detection.track_id = track_id
            detection.track_reliable = track_id in tracker.reliable_ids
        return raw_detections

    def _bbox_iou(self, first: PersonDetection, second: PersonDetection) -> float:
        return self._bbox_iou_coords(
            first.x1, first.y1, first.x2, first.y2, second.x1, second.y1, second.x2, second.y2
        )

    @staticmethod
    def _bbox_iou_coords(
        ax1: int,
        ay1: int,
        ax2: int,
        ay2: int,
        bx1: int,
        by1: int,
        bx2: int,
        by2: int,
    ) -> float:
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
        first_area = float(max(1, ax2 - ax1) * max(1, ay2 - ay1))
        second_area = float(max(1, bx2 - bx1) * max(1, by2 - by1))
        union = first_area + second_area - inter_area
        if union <= 1e-6:
            return 0.0
        return inter_area / union

    def _extract_mode_detections(
        self,
        source_name: str,
        runtime: SourceRuntime | None,
        result: Any,
        frame: np.ndarray,
        mode: str,
        timestamp: float | None = None,
    ) -> tuple[list[PersonDetection], int, int]:
        postprocess_started_ts = time.perf_counter()
        if timestamp is None:
            timestamp = time.perf_counter()
        previous = runtime.uniform_history if runtime is not None else None
        if runtime is not None:
            runtime.uniform_history = None
        if mode == "day" and self._uniform_detection_enabled():
            pre_detections, pre_keep_indices, pre_raw_box_array = self._extract_person_box_arrays(result)
            tracked_boxes = self._extract_tracked_person_boxes(
                source_name,
                runtime,
                result,
                frame,
                mode,
                pre_extracted=(pre_detections, pre_keep_indices, pre_raw_box_array),
                timestamp=timestamp,
            )
            history = None
            cfg = self.uniform_cfg.copy()
            hold = _clamp(float(cfg.get("partial_hold_seconds", 1.5)), 0., 3.)
            if runtime is not None and tracked_boxes and self.tracker_enabled and hold > 0:
                key = (source_name, runtime.analysis_epoch, frame.shape, cfg)
                history = UniformHistory(timestamp, key, hold)
                history.prepare(previous, tracked_boxes)
            detections = self._analyze_day_uniform_detections(
                source_name,
                frame,
                result,
                tracked_boxes,
                pre_extracted=(pre_detections, pre_keep_indices),
                history=history, uniform_cfg=cfg,
            )
            if history is not None and history.confirmed and runtime.analysis_epoch is history.key[1]:
                runtime.uniform_history = history
            counts_started_ts = time.perf_counter()
            tracked_ids = {detection.track_id for detection in detections if detection.track_id is not None}
            person_count = len(tracked_ids) if tracked_ids else len(detections)
            intruder_count = sum(1 for detection in detections if detection.is_intruder)
            self._profile_add("counts_labels", time.perf_counter() - counts_started_ts)
            self._profile_add("postprocess", time.perf_counter() - postprocess_started_ts)
            return detections, person_count, intruder_count

        detections = self._extract_tracked_person_boxes(source_name, runtime, result, frame, mode, timestamp=timestamp)
        counts_started_ts = time.perf_counter()
        tracked_ids = {detection.track_id for detection in detections if detection.track_id is not None}
        person_count = len(tracked_ids) if tracked_ids else len(detections)
        intruder_count = person_count if mode == "night" or not self._uniform_detection_enabled() else 0
        for detection in detections:
            detection.is_intruder = mode == "night" or not self._uniform_detection_enabled()
            detection.uniform_match = None
            detection.label = "intruz" if detection.is_intruder else "pracownik"
        self._profile_add("counts_labels", time.perf_counter() - counts_started_ts)
        self._profile_add("postprocess", time.perf_counter() - postprocess_started_ts)
        return detections, person_count, intruder_count
