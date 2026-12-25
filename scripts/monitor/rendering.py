"""Draw overlays, compose preview tiles and refresh the focused camera."""

from __future__ import annotations
import time
import cv2
import numpy as np
from monitor.common import (
    PersonDetection,
    SourceRuntime,
    _scaled_annotation_style,
    _clamp,
    _ema,
    _quantize_fps,
)
from monitor.draw_cache import person_label, text_size as _cached_text_size


def _uniform_detail(person: PersonDetection) -> str:
    """Keep detector confidence separate from evidence for each garment."""
    if person.uniform_ambiguous:
        return "brak kontrastu"
    if not person.has_segmentation:
        return "brak maski" if person.label == "nieznany" else ""
    # Do not round a failed 67.9% up to the displayed 68% acceptance threshold.
    top = "-" if person.upper_support is None else f"{int(100 * person.upper_support)}%"
    bottom = "-" if person.lower_support is None else f"{int(100 * person.lower_support)}%"
    return f"G {top}  D {bottom}"


class RenderingMixin:
    @staticmethod
    def _detection_color(detection: PersonDetection) -> tuple[int, int, int]:
        """Use the same status color in full-size and grid previews."""
        if detection.held:
            return (160, 160, 160)
        if detection.uniform_inferred:
            # A remembered garment section is a partial confirmation. Keep it
            # visually distinct from both ordinary staff and intruder alerts.
            return (255, 0, 0)
        return (64, 70, 255) if detection.is_intruder else (114, 218, 58)

    @staticmethod
    def _detection_outline(detection: PersonDetection) -> tuple[np.ndarray, ...] | None:
        outline = getattr(detection, "outline", None)
        if not isinstance(outline, tuple) or not outline:
            return None
        if any(
            not isinstance(contour, np.ndarray)
            or contour.dtype != np.int32
            or contour.ndim != 3
            or contour.shape[1:] != (1, 2)
            or contour.shape[0] < 2
            for contour in outline
        ):
            return None
        return outline

    @classmethod
    def _draw_detection_shape(
        cls, image: np.ndarray, detection: PersonDetection, color: tuple[int, int, int],
        thickness: int, scale_x: float = 1.0, scale_y: float = 1.0, use_outline: bool = True,
    ) -> None:
        outline = cls._detection_outline(detection) if use_outline and not detection.held else None
        if outline is not None:
            cv2.polylines(image, outline, True, color, thickness, cv2.LINE_AA)
            return

        height, width = image.shape[:2]
        x1 = max(0, min(width - 1, int(round(detection.x1 * scale_x))))
        y1 = max(0, min(height - 1, int(round(detection.y1 * scale_y))))
        # A historical hint surrounds the previous ROI. Active detections
        # end on the last pixel inside the ROI.
        inset = 0 if detection.held else 1
        x2 = max(x1, min(width - 1, int(round((detection.x2 - inset) * scale_x))))
        y2 = max(y1, min(height - 1, int(round((detection.y2 - inset) * scale_y))))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness,
                      cv2.LINE_8 if detection.held else cv2.LINE_AA)

    def _draw_person_boxes(
        self,
        frame: np.ndarray,
        boxes: list[PersonDetection] | None,
        style: dict[str, float | int] | None = None,
        *, owned: bool = False, header: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        output = frame if owned else frame.copy()
        if not boxes:
            return output

        frame_h, frame_w = output.shape[:2]
        if style is None:
            style = _scaled_annotation_style(
                output,
                reference_height=self.annotation_reference_height,
                label_font_base=self.annotation_label_font_scale,
                status_font_base=self.annotation_status_font_scale,
                min_scale=self.annotation_min_resolution_scale,
                max_scale=self.annotation_max_resolution_scale,
            )
        label_font_scale = float(style["label_font_scale"])
        text_thickness = int(style["text_thickness"])
        box_thickness = int(style["box_thickness"])
        pad_x = int(style["pad_x"])
        pad_y = int(style["pad_y"])
        gap = int(style["gap"])

        # Reserve horizontal spans in short bands. Each label checks a fixed
        # number of nearby positions, even when a crowd fills the frame.
        labels = []
        occupied = {}
        band = max(4, int(12 * label_font_scale))
        for detection in boxes:
            x1, y1, y2 = detection.x1, detection.y1, detection.y2
            box_color = self._detection_color(detection)
            if detection.held:
                self._draw_detection_shape(output, detection, (160, 160, 160), 1, use_outline=False)
                continue
            self._draw_detection_shape(output, detection, box_color, box_thickness)
            if detection.track_id is None:
                base_label = detection.label or "osoba"
            else:
                base_label = f"{detection.label or 'osoba'} #{detection.track_id}"
            label = f"{base_label}  {detection.conf:.0%}"
            detail = _uniform_detail(detection)
            if detail:
                expanded = f"{label}  |  {detail}"
                (width, _), _ = _cached_text_size(
                    expanded, cv2.FONT_HERSHEY_SIMPLEX, label_font_scale, text_thickness
                )
                if width + 2 * pad_x <= frame_w:
                    label = expanded
            tile = person_label(label, label_font_scale, text_thickness, pad_x, pad_y, box_color)
            height, width = tile.shape[:2]
            text_x = max(0, min(int(x1), frame_w - width))
            minimum = header[1] if text_x < header[0] else 0
            maximum = max(0, frame_h - height)
            above, below = int(y1) - gap - height, int(y2) + gap
            inside = max(0, min(maximum, int(y2) - height - gap))
            top = min(maximum, max(minimum, inside))
            span = ((1 << width) - 1) << text_x
            step = height + band
            for candidate in (above, below, inside, above - step, below + step, inside - step, inside - 2*step):
                if not minimum <= candidate <= maximum:
                    continue
                first, last = candidate // band, (candidate + height - 1) // band
                if not any(occupied.get(i, 0) & span for i in range(first, last + 1)):
                    top = candidate
                    break
            for i in range(top // band, (top + height - 1) // band + 1):
                occupied[i] = occupied.get(i, 0) | span
            labels.append((top, text_x, tile))
        # Finish contours before text so later outlines never cross a label.
        for top, text_x, tile in labels:
            roi = output[top:top + tile.shape[0], text_x:text_x + tile.shape[1]]
            roi[:] = tile[:roi.shape[0], :roi.shape[1]]
        return output

    def _decorate_live_frame(
        self,
        frame: np.ndarray,
        *,
        source_name: str,
        mode: str,
        person_count: int,
        intruder_count: int,
        alert: bool,
        boxes: list[PersonDetection] | None = None,
        pending: str = "",
        owned: bool = False,
    ) -> np.ndarray:
        draw_started_ts = time.perf_counter()
        color = (118, 126, 255) if alert else (147, 226, 99)
        status = "ALARM" if alert else "OK"
        text = f"{source_name}  |  {status}  |  osoby {person_count}  |  intruzi {intruder_count}"

        if pending:
            color = (0, 180, 255)
            text = f"{source_name} | {mode} | {pending}"
        style = _scaled_annotation_style(
            frame,
            reference_height=self.annotation_reference_height,
            label_font_base=self.annotation_label_font_scale,
            status_font_base=self.annotation_status_font_scale,
            min_scale=self.annotation_min_resolution_scale,
            max_scale=self.annotation_max_resolution_scale,
        )
        (tw, th), baseline = _cached_text_size(
            text, cv2.FONT_HERSHEY_SIMPLEX, float(style["status_font_scale"]), int(style["text_thickness"])
        )
        x, y = int(style["status_x"]), int(style["status_y"])
        output = self._draw_person_boxes(
            frame, boxes, style, owned=owned, header=(x + tw + 6, y + baseline + 3 + int(style["gap"]))
        )
        cv2.rectangle(output, (x - 5, y - th - 4), (x + tw + 5, y + baseline + 2), (32, 23, 16), -1)
        cv2.putText(
            output,
            text,
            (int(style["status_x"]), int(style["status_y"])),
            cv2.FONT_HERSHEY_SIMPLEX,
            float(style["status_font_scale"]),
            color,
            int(style["text_thickness"]),
            cv2.LINE_AA,
        )
        self._profile_add("draw", time.perf_counter() - draw_started_ts)
        return output

    def _refresh_tile(self, source_name: str) -> None:
        runtime = self.runtimes.get(source_name)
        if runtime is None:
            return

        tile = self.tiles.get(source_name)
        fullscreen_active = self.focused_source == source_name and self._is_fullscreen_visible()
        if not fullscreen_active and (
            tile is None or (runtime.last_output is not None and not tile.isVisible())
        ):
            return

        now = time.perf_counter()
        if runtime.last_render_ts > 0:
            render_delta = max(1e-6, now - runtime.last_render_ts)
            runtime.ui_fps = 1.0 / render_delta
        runtime.last_render_ts = now

        zoom = self.zoom_levels.get(source_name, 1.0)
        pan_x, pan_y = self.pan_offsets.get(source_name, (0.0, 0.0))
        source_fps = runtime.source_fps if runtime.source_fps > 0.0 else runtime.fps
        view_fps = runtime.ui_fps if runtime.ui_fps > 0.0 else runtime.fps
        if source_fps > 0.0:
            view_fps = min(view_fps, source_fps)
        ai_fps = runtime.infer_fps

        smooth_alpha = float(_clamp(float(self.runtime_cfg.get("fps_runtime_smoothing", 0.35)), 0.0, 1.0))
        if source_fps > 0.0:
            runtime.smoothed_source_fps = _ema(runtime.smoothed_source_fps, source_fps, smooth_alpha)
        if view_fps > 0.0:
            runtime.smoothed_view_fps = _ema(runtime.smoothed_view_fps, view_fps, smooth_alpha)
        if ai_fps > 0.0:
            runtime.smoothed_infer_fps = _ema(runtime.smoothed_infer_fps, ai_fps, smooth_alpha)

        source_fps = runtime.smoothed_source_fps or source_fps
        view_fps = runtime.smoothed_view_fps or view_fps
        ai_fps = runtime.smoothed_infer_fps or ai_fps
        display_update_sec = max(0.05, float(self.runtime_cfg.get("fps_display_update_sec", 0.15)))
        display_alpha = float(_clamp(float(self.runtime_cfg.get("fps_display_smoothing", 0.35)), 0.01, 1.0))
        display_quant_step = max(0.1, float(self.runtime_cfg.get("fps_display_quant_step", 0.1)))
        if (
            runtime.last_meta_fps_update_ts <= 0.0
            or (now - runtime.last_meta_fps_update_ts) >= display_update_sec
        ):
            runtime.display_source_fps = _ema(runtime.display_source_fps, source_fps, display_alpha)
            runtime.display_view_fps = _ema(runtime.display_view_fps, view_fps, display_alpha)
            runtime.display_infer_fps = _ema(runtime.display_infer_fps, ai_fps, display_alpha)
            runtime.last_meta_fps_update_ts = now

        shown_source_fps = _quantize_fps(runtime.display_source_fps or source_fps, display_quant_step)
        shown_view_fps = _quantize_fps(runtime.display_view_fps or view_fps, display_quant_step)
        shown_ai_fps = _quantize_fps(runtime.display_infer_fps or ai_fps, display_quant_step)
        status = {
            "ok": "OK",
            "alert": "ALARM",
            "no-frame": "Brak obrazu",
            "eof": "Koniec",
            "stop": "Stop",
            "AI timeout": "Brak wyniku",
            "AI error": "Błąd AI",
        }.get(runtime.status, runtime.status)
        latency = (runtime.last_infer_ts - runtime.evidence_ts) * 1000 if runtime.evidence_ts else 0
        meta = (
            f"{status}  ·  {runtime.person_count} os.  ·  AI {shown_ai_fps:.0f} fps"
            if runtime.evidence_ts
            else status
        )
        if tile is not None and tile.width() < 300:
            meta = f"{status}  ·  {runtime.person_count}" if runtime.evidence_ts else status
        if tile is not None and (now - getattr(tile, "_details_ts", 0.0) > 0.5):
            tile._details_ts = now
            mode = "dzień" if runtime.mode == "day" else "noc"
            mask = (
                "tak"
                if any(runtime.source.get(k) for k in ("ignore_polys", "ignore_poly", "ignore_rect"))
                else "nie"
            )
            tile.meta_label.setToolTip(
                f"Tryb: {mode}   •   Maska: {mask}\nOsoby: {runtime.person_count}   •   Podejrzani: {runtime.intruder_count}\n"
                f"Źródło: {shown_source_fps:.1f} fps   •   Widok: {shown_view_fps:.1f} fps\n"
                f"AI: {shown_ai_fps:.1f} fps   •   Opóźnienie: {latency:.0f} ms"
            )

        if tile is not None and not fullscreen_active:
            tile_frame = runtime.last_output
            tile.set_alert_state(runtime.alert)
            tile.update_view(
                tile_frame,
                meta_text=meta,
                zoom=zoom,
                pan_x=pan_x,
                pan_y=pan_y,
            )

        if (
            self.focused_source == source_name
            and self.fullscreen_window is not None
            and self.fullscreen_window.isVisible()
        ):
            self.fullscreen_window.set_source_name(source_name)
            fullscreen_frame = self._build_fullscreen_display_frame(source_name, runtime.last_output)
            self.fullscreen_window.set_frame(fullscreen_frame, zoom=zoom, pan_x=pan_x, pan_y=pan_y)

    def _grid_preview(self, frame, canvas, runtime: SourceRuntime, name: str, decorated):
        h, w = frame.shape[:2]
        ratio = min(canvas.width() / w, canvas.height() / h, 1.0)
        if ratio > 0.75:
            if decorated is not None:
                return decorated
            return self._decorate_live_frame(
                frame,
                source_name=name,
                mode=runtime.mode,
                person_count=runtime.person_count,
                intruder_count=runtime.intruder_count,
                alert=runtime.alert,
                boxes=runtime.last_boxes,
                pending="" if runtime.last_infer_ts else runtime.status,
            )
        # Only the GUI thread draws and consumes this tile-sized buffer. Never
        # reuse last_output here: it can also be the full-size recording frame.
        preview = cv2.resize(
            frame, (max(1, round(w * ratio)), max(1, round(h * ratio))),
            dst=getattr(runtime, "grid_pixels", None), interpolation=cv2.INTER_LINEAR,
        )
        runtime.grid_pixels = preview
        # Inference publishes a new immutable snapshot on each update. Reuse
        # its geometry between updates and submit one draw per status colour.
        cached = getattr(runtime, "grid_paths", None)
        geometry = (w, h, preview.shape[1], preview.shape[0])
        if cached is None or cached[0] is not runtime.last_boxes or cached[1] != geometry:
            sx = (preview.shape[1] - 1) / max(1, w - 1)
            sy = (preview.shape[0] - 1) / max(1, h - 1)
            matrix = np.array([[sx, 0, 0], [0, sy, 0]], dtype=np.float64)
            paths = {}
            rectangles = []
            for box in runtime.last_boxes or ():
                color = self._detection_color(box)
                if box.held or not box.outline:
                    rectangles.append((box, color))
                else:
                    group = paths.setdefault(color, [])
                    for path in box.outline:
                        group.append(cv2.transform(path, matrix))
            cached = runtime.grid_paths = (runtime.last_boxes, geometry, paths, rectangles, sx, sy)
        _, _, paths, rectangles, sx, sy = cached
        for color, contours in paths.items():
            cv2.polylines(preview, contours, True, color, 2, cv2.LINE_AA)
        for box, color in rectangles:
            self._draw_detection_shape(preview, box, color, 1 if box.held else 2, sx, sy, False)
        if not self.live_tile_header_visible:
            text = f"{name}  |  {runtime.status.upper()}  |  {runtime.person_count}"
            cv2.putText(preview, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(
                preview, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA
            )
        return preview
