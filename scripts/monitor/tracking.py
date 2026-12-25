"""Camera-local motion tracks. Reliability is stricter than ID continuity."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(slots=True)
class _Track:
    x: float
    y: float
    w: float
    h: float
    last: float
    vx: float = 0.
    vy: float = 0.
    missed: int = 0


def _pairs(predictions, observations, threshold):
    """Sparse candidates ordered by prediction error, with IoU as a tie breaker."""
    pairs = []
    for i, (px, py, pw, ph, missed) in enumerate(predictions):
        for j, (x, y, w, h) in enumerate(observations):
            dy = abs(y - py)
            if dy >= ph and dy >= h:
                continue
            dx = abs(x - px)
            if dx > pw * 1.25 and dx > w * 1.25:
                continue
            sw = pw if pw > w else w
            sh = ph if ph > h else h
            # When a leg or the head disappears, measure vertical displacement
            # from the stationary edge instead of the center of the shortened box.
            err_y = min(dy, abs(dy - abs(h - ph) * .5))
            error = math.hypot(dx / sw, err_y / sh)
            iw = max(0., min(w, pw, (pw + w) * .5 - dx))
            ih = max(0., min(h, ph, (ph + h) * .5 - dy))
            intersection = iw * ih
            iou = intersection / (pw * ph + w * h - intersection)
            if error <= 1.25 - .45 * threshold or (iou > 0 and iou >= threshold):
                # Prefer a currently visible track over a stale prediction
                # of a neighbor that disappeared behind it.
                pairs.append((error + .06 * (1. - iou) + .025 * missed, i, j))
    pairs.sort()
    return pairs


def _assign(pairs, n_tracks, n_rows):
    """Favor the best predictions. Reassign only to rescue unmatched rows."""
    by_row = [[] for _ in range(n_rows)]
    track_to_row = [-1] * n_tracks
    row_to_track = [-1] * n_rows
    for _, i, j in pairs:
        by_row[j].append(i)
        if track_to_row[i] < 0 and row_to_track[j] < 0:
            track_to_row[i] = j
            row_to_track[j] = i

    def augment(j, seen):
        for i in by_row[j]:
            if track_to_row[i] < 0:
                track_to_row[i] = j
                row_to_track[j] = i
                return True
        for i in by_row[j]:
            if i in seen:
                continue
            seen.add(i)
            other = track_to_row[i]
            if augment(other, seen):
                track_to_row[i] = j
                row_to_track[j] = i
                return True
        return False

    if -1 in track_to_row and -1 in row_to_track:
        for j, i in enumerate(row_to_track):
            if i < 0:
                augment(j, set())
    return row_to_track


def _recover(assigned, ids, tracks, predictions, observations):
    """Reconnect unmatched boxes without displacing an existing association.

    After occlusion the person may have stopped. Compare the last position
    and the extrapolation, using a wider gate for fast sideways motion.
    """
    available = set(range(len(ids))).difference(assigned)
    if not available:
        return
    candidates = []
    for j, (x, y, w, h) in enumerate(observations):
        if assigned[j] >= 0:
            continue
        for i in available:
            t = tracks[ids[i]]
            px, py = predictions[i][:2]
            scale = math.sqrt(max(w * h, t.w * t.h))
            distance = min(math.hypot(x - px, y - py), math.hypot(x - t.x, y - t.y))
            if distance <= 1.25 * scale and abs(y - t.y) < max(h, t.h):
                candidates.append((distance / scale + .025 * t.missed, i, j))
    for _, i, j in sorted(candidates):
        if assigned[j] < 0 and i in available:
            assigned[j] = i
            available.remove(i)


class IoUTracker:
    """Track center velocity in capture seconds, or in frames without timestamps."""

    def __init__(self, iou_threshold: float = .3, max_age: int = 8):
        self.iou_threshold = min(1., max(0., float(iou_threshold)))
        self.max_age = max(1, int(max_age))
        self.reset()

    def reset(self):
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._clock = 0.
        self._last_timestamp = None
        self.reliable_ids: set[int] = set()

    def update(self, detections: np.ndarray, *, timestamp: float | None = None) -> list[tuple[np.ndarray, int]]:
        rows = np.asarray(detections, dtype=np.float32)
        if rows.size and (rows.ndim != 2 or rows.shape[1] < 6):
            raise ValueError("detections must be an Nx6+ xyxy/conf/class array")
        if timestamp is not None and (not math.isfinite(timestamp) or
                (self._last_timestamp is not None and timestamp <= self._last_timestamp)):
            raise ValueError("timestamp must be finite and increasing")
        self._clock += (timestamp - self._last_timestamp
                        if timestamp is not None and self._last_timestamp is not None else 1.)
        self._last_timestamp = timestamp
        now = self._clock
        self.reliable_ids.clear()
        tracks = self._tracks
        observations = []
        output_rows = []
        if rows.size:
            for j, row in enumerate(rows.tolist()):
                x1, y1, x2, y2, conf, cls = row[:6]
                if x2 > x1 and y2 > y1 and math.isfinite(x1 + y1 + x2 + y2 + conf + cls):
                    observations.append(((x1 + x2) * .5, (y1 + y2) * .5, x2 - x1, y2 - y1))
                    output_rows.append(j)
        if not observations:
            for tid, t in list(tracks.items()):
                t.missed += 1
                if t.missed >= self.max_age:
                    del tracks[tid]
            return []

        ids = list(tracks)
        predictions = [(t.x + t.vx * (now - t.last), t.y + t.vy * (now - t.last), t.w, t.h, t.missed)
                       for t in tracks.values()]
        pairs = _pairs(predictions, observations, self.iou_threshold)
        assigned = _assign(pairs, len(ids), len(observations))
        # A nearby alternative makes the assignment unsafe for transferring
        # clothing evidence, even when motion still favors the correct ID.
        contested_tracks, contested_rows = set(), set()
        if -1 in assigned and ids:
            contested_rows.update(j for j, i in enumerate(assigned) if i < 0)
            _recover(assigned, ids, tracks, predictions, observations)
        for cost, i, j in pairs:
            if cost < .95 and assigned[j] != i:
                contested_tracks.add(i)
                contested_rows.add(j)
        if len(observations) != len(set(observations)):
            # An exact overlap contains no information about row order. Use
            # the last spatial order for display and never transfer trust.
            groups = {}
            for j, box in enumerate(observations):
                groups.setdefault(box, []).append(j)
            for group in groups.values():
                if len(group) < 2:
                    continue
                contested_rows.update(group)
                known = [j for j in group if assigned[j] >= 0]
                order = sorted((assigned[j] for j in known),
                               key=lambda i: (tracks[ids[i]].x, tracks[ids[i]].y))
                for j, i in zip(known, order):
                    assigned[j] = i

        for t in tracks.values():
            t.missed += 1
        output = []
        for j, (x, y, w, h) in enumerate(observations):
            i = assigned[j]
            if i < 0:
                tid = self._next_id
                self._next_id += 1
                tracks[tid] = _Track(x, y, w, h, now)
            else:
                tid = ids[i]
                t = tracks[tid]
                dt = max(1e-5, now - t.last)
                dx, dy = x - t.x, y - t.y
                sw, sh = max(w, t.w), max(h, t.h)
                if (t.missed == 1 and i not in contested_tracks and j not in contested_rows
                        and abs(dx) <= .45 * sw and abs(dy) <= .36 * sh
                        and abs(x - predictions[i][0]) <= .42 * sw
                        and min(w, t.w) >= .35 * sw and min(h, t.h) >= .35 * sh):
                    self.reliable_ids.add(tid)
                # Changes of box height from occlusion are not vertical motion.
                t.vx = .4 * t.vx + .6 * dx / dt
                if abs(t.h - h) <= .10 * sh:
                    t.vy = .4 * t.vy + .6 * dy / dt
                t.x, t.y, t.w, t.h, t.last, t.missed = x, y, w, h, now, 0
            output.append((rows[output_rows[j]].copy(), tid))
        for tid in ids:
            if tracks[tid].missed >= self.max_age:
                del tracks[tid]
        return output
