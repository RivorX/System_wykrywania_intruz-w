"""Isolate H.264 and overlay work from Qt. Each pipe owns one reusable pixel buffer."""
from __future__ import annotations

import mmap
import multiprocessing as mp
import queue
import threading
import uuid

import cv2
import numpy as np

from monitor.common import PendingAnnotation
from monitor.rendering import RenderingMixin
from monitor.video_writer import EventWriter, count_encoder


class _Renderer(RenderingMixin):
    def _profile_add(self, *args):
        pass


def _serve_lane(conn, writers, renderer):
    # The parent permits exactly one request per clip at a time, including
    # release. Different cameras can run on any available lane.
    mapping = name = None
    try:
        while True:
            request = conn.recv()
            if request is None:
                return
            try:
                path, *payload = request
                if payload:
                    fps, size, key, shape, options, repeats = payload
                    if key != name:
                        mapping = mmap.mmap(-1, int(np.prod(shape)), tagname=key)
                        name = key
                    image = np.ndarray(shape, np.uint8, mapping)
                    if options:
                        renderer._decorate_live_frame(image, owned=True, **dict(options))
                    writer = writers.get(path)
                    if writer is None:
                        writers[path] = writer = EventWriter(path, fps, size)
                    writer.write(image, repeats)
                    conn.send((writer.backend, None))
                else:
                    writer = writers.pop(path, None)
                    if writer is not None:
                        writer.release()
                    conn.send((None, None))
            except Exception as exc:
                conn.send((None, str(exc)))
    except (OSError, EOFError):
        return
    finally:
        conn.close()


def _serve(connections, style):
    from monitor.capture_service import NORMAL, set_priority
    set_priority(NORMAL)
    cv2.setNumThreads(1)
    renderer = _Renderer()
    vars(renderer).update(style)
    writers = {}
    threads = [threading.Thread(target=_serve_lane, args=(c, writers, renderer)) for c in connections]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for writer in writers.values():
        writer.release()


class _Lane:
    def __init__(self, conn):
        self.conn = conn
        self.pixels = None

    def request(self, path, frame=None, fps=None, size=None, repeats=None):
        if frame is None:
            self.conn.send((path,))
        else:
            lazy = isinstance(frame, PendingAnnotation)
            image = frame.frame if lazy else frame
            if self.pixels is None or self.pixels.shape != image.shape:
                self.name = "monitor-clip-" + uuid.uuid4().hex
                self.mapping = mmap.mmap(-1, image.nbytes, tagname=self.name)
                self.pixels = np.ndarray(image.shape, np.uint8, self.mapping)
            np.copyto(self.pixels, image)
            self.conn.send((path, fps, size, self.name, image.shape, frame.options if lazy else None, repeats))
        if not self.conn.poll(20):
            # Never reuse this mapping while an unresponsive codec could
            # still be reading it. The service will fall back for new clips.
            raise TimeoutError("Proces nagrywania nie odpowiada")
        backend, error = self.conn.recv()
        if error is not None:
            raise RuntimeError(error)
        return backend


class RecordingService:
    def __init__(self, owner, workers):
        ctx = mp.get_context("spawn")
        style = {"annotation_" + name: getattr(owner, "annotation_" + name) for name in (
            "reference_height", "label_font_scale", "status_font_scale",
            "min_resolution_scale", "max_resolution_scale")}
        pipes = [ctx.Pipe() for _ in range(workers)]
        self.available = queue.SimpleQueue()
        self.lanes = [_Lane(parent) for parent, _ in pipes]
        self.process = ctx.Process(target=_serve, args=([c for _, c in pipes], style), daemon=True)
        self.process.start()
        for lane, (_, child) in zip(self.lanes, pipes):
            child.close()
            self.available.put(lane)

    def request(self, *args):
        lane = self.available.get()
        try:
            return lane.request(*args)
        except TimeoutError:
            if self.process.is_alive():
                self.process.terminate()
            raise
        finally:
            self.available.put(lane)

    def cpu_seconds(self):
        from monitor.capture_service import process_cpu_seconds
        return process_cpu_seconds(self.process)

    def stop(self):
        for lane in self.lanes:
            try:
                lane.conn.send(None)
            except OSError:
                pass
            lane.conn.close()
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()


class RemoteWriter:
    def __init__(self, service, path, fps, size):
        self.service, self.path, self.fps, self.size = service, path, fps, size
        self.backend = None

    def write(self, frame, repeats):
        backend = self.service.request(self.path, frame, self.fps, self.size, repeats)
        if self.backend is None:
            self.backend = backend
            count_encoder(backend)

    def release(self):
        self.service.request(self.path)
