"""Short-lived, camera-local clothing evidence. Never store frames or masks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from monitor.common import PersonDetection
    from monitor.uniform_color import RegionEvidence


@dataclass(frozen=True, slots=True)
class _Confirmation:
    span: tuple[int, int]
    width: int
    upper: tuple[float, float, float]
    lower: tuple[float, float, float]
    upper_support: float
    lower_support: float
    confirmed_at: float
    hits: int


def _consistent(current, previous) -> bool:
    """Allow a change of exposure, but reject a change of fabric color."""
    if current is None:
        return False
    gain = max(.65, min(1.45, sum(current) / max(1., sum(previous))))
    limit = 7 + .09 * max(previous)
    return max(abs(a - gain * b) for a, b in zip(current, previous)) <= limit


class UniformHistory:
    """A snapshot covers exactly one analyzed frame in one tracking session."""

    def __init__(self, timestamp: float, key: tuple, hold: float):
        self.timestamp = timestamp
        self.key = key
        self.hold = hold
        self.confirmed: dict[int, _Confirmation] = {}

    def prepare(self, previous: UniformHistory | None, people: list[PersonDetection]) -> None:
        if (previous is None or previous.key != self.key
                or not 0 < self.timestamp - previous.timestamp <= .6):
            return
        for person in people:
            if not person.track_reliable:
                continue
            prior = previous.confirmed.get(person.track_id)
            if prior is None or self.timestamp - prior.confirmed_at > self.hold:
                continue
            self.confirmed[person.track_id] = prior
            if prior.hits >= 3:
                person.uniform_reference = prior.span

    def observe(self, person: PersonDetection, upper: RegionEvidence, lower: RegionEvidence) -> None:
        tid = person.track_id
        prior = self.confirmed.pop(tid, None)
        if (tid is None or person.conf < .5 or person.uniform_span is None
                or person.uniform_ambiguous or person.uniform_match is False):
            return
        width = person.x2 - person.x1
        if person.uniform_match is True:
            hits = 1
            if (prior is not None and _consistent(upper.mean_bgr, prior.upper)
                    and _consistent(lower.mean_bgr, prior.lower)):
                # Do not let a gradually disappearing leg move the waist a
                # little on every frame. Preserve the last full-height anchor
                # while just one end is retreating and the width is stable.
                start, end = person.uniform_span
                old_start, old_end = prior.span
                height = old_end - old_start
                shrinking = (end - start < height * .97 and width >= .9 * prior.width
                             and min(abs(start - old_start), abs(end - old_end)) < .05 * height)
                if prior.hits >= 3 and (person.uniform_partial or shrinking):
                    self.confirmed[tid] = prior
                    return
                hits = min(3, prior.hits + 1)
            if person.uniform_partial:
                return
            self.confirmed[tid] = _Confirmation(
                person.uniform_span, width, upper.mean_bgr, lower.mean_bgr,
                upper.support, lower.support, self.timestamp, hits
            )
            return
        if (prior is None or prior.hits < 3 or person.visible_section_count != 1
                or not .5 * prior.width <= width <= 1.5 * prior.width):
            return
        start, end = person.uniform_span
        old_start, old_end = prior.span
        height = old_end - old_start
        # A floating fragment near the waist is not enough to decide which
        # garment it belongs to. At least one end must still be anchored.
        if min(abs(start - old_start), abs(end - old_end)) > .16 * height:
            return
        if person.upper_match is True:
            visible, reference = upper, prior.upper
            previous_support = prior.upper_support
            enough = end - start >= .40 * height and abs(start - old_start) <= .16 * height
        else:
            visible, reference = lower, prior.lower
            previous_support = prior.lower_support
            enough = end - start >= .38 * height and abs(end - old_end) <= .16 * height
        # A shirt with a persistent logo need not become more uniform when
        # the trousers disappear. Still require the normal 68% and spread.
        required = min(.78, max(.68, previous_support - .04))
        if (not enough or visible.match is not True or visible.support < required
                or not _consistent(visible.mean_bgr, reference)):
            return
        self.confirmed[tid] = prior
        person.uniform_inferred = True
        person.is_intruder = False
        person.label = "pracownik*"
