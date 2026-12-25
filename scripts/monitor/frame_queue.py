"""One replaceable image per camera, with a separate priority heap per model."""
from __future__ import annotations

from heapq import heapify, heappop, heappush
from itertools import count


class PendingFrames:
    """All access is serialized by the inference lock. Heaps hold no pixels."""

    def __init__(self):
        self._serial = count()
        self._frames = {}
        self._heaps = {}
        self._highest = {}

    def __contains__(self, name):
        return name in self._frames

    def __len__(self):
        return len(self._frames)

    def clear(self):
        self._frames.clear()
        self._heaps.clear()
        self._highest.clear()

    def discard(self, name):
        # Edits and disconnects are rare. Remove the entry immediately so a
        # reconnect with the same name can never inherit a stale priority.
        old = self._frames.pop(name, None)
        if old is not None:
            mode = old.mode
            heap = self._heaps[mode]
            heap[:] = [row for row in heap if row[2] != name]
            if heap:
                heapify(heap)
                self._highest[mode] = max(row[0] for row in heap)
            else:
                del self._heaps[mode], self._highest[mode]

    def offer(self, name, item, runtime):
        old = self._frames.get(name)
        if old is not None:
            if old.mode == item.mode and old.epoch is item.epoch:
                self._frames[name] = item
                runtime.replaced_frames += 1
                return
            self.discard(name)
        self._frames[name] = item
        turn = runtime.inference_turn
        mode = item.mode
        heappush(self._heaps.setdefault(mode, []), (turn, next(self._serial), name))
        self._highest[mode] = max(turn, self._highest.get(mode, 0))

    def next_mode(self):
        return min(self._heaps, key=lambda mode: self._heaps[mode][0])

    def ready_count(self, mode):
        return len(self._heaps[mode])

    def take(self, mode, limit, runtimes):
        heap = self._heaps[mode]
        # A returning camera gets one prompt turn, even if it is the only
        # pending source in its mode. Do not let it starve the other model.
        floor = max(self._highest.values()) - 1
        batch = []
        while heap and len(batch) < limit:
            _, _, name = heappop(heap)
            item = self._frames.pop(name)
            runtime = runtimes.get(name)
            if runtime is None or runtime.analysis_epoch is not item.epoch:
                continue
            runtime.inference_turn = max(floor, runtime.inference_turn) + 1
            batch.append((name, item, runtime))
        if not heap:
            del self._heaps[mode], self._highest[mode]
        return batch
