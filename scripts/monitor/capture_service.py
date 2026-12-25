"""Windows camera process. Only frame descriptors cross the pipe, never pixel data."""

from __future__ import annotations

import ctypes
import mmap
import multiprocessing as mp
import operator
import os
import queue
import threading
import time
import uuid
import weakref
from concurrent.futures import Future

import cv2
import numpy as np

from utils.inference_utils import open_capture
from monitor.decoder_balance import try_software_decoder

_SLOTS = 7
_HEADER = 64
NORMAL = 0x20
ABOVE_NORMAL = 0x8000
HIGH = 0x80


def process_cpu_seconds(process):
    times = [ctypes.c_ulonglong() for _ in range(4)]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    if not kernel.GetProcessTimes(
        ctypes.c_void_p(process.sentinel), *(ctypes.byref(t) for t in times)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return (times[2].value + times[3].value) / 1e7

def priority_class(handle=None):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    return kernel.GetPriorityClass(ctypes.c_void_p(handle or kernel.GetCurrentProcess()))


def set_priority(priority):
    """Return previous process class so monitoring can restore it on stop."""
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.GetCurrentProcess())
    previous = priority_class()
    if not previous or not kernel.SetPriorityClass(handle, priority):
        raise ctypes.WinError(ctypes.get_last_error())
    return previous


def _mapping(name, size):
    return mmap.mmap(-1, _HEADER + _SLOTS * size, tagname=name)


class _Ring:
    """Single producer. A slot stays leased until the final NumPy consumer releases it."""

    def __init__(self):
        self.mapping = None
        self.frames = []
        self.name = None

    def available(self):
        if not self.frames:
            return 0
        return next((i for i in range(_SLOTS) if not self.mapping[i]), None)

    def decode(self, cap, slot):
        dst = self.frames[slot] if self.frames else None
        ok, image = cap.read(dst) if dst is not None else cap.read()
        if not ok or image is None or not image.size:
            return False
        if dst is None or image.shape != dst.shape:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError("Expected 8-bit BGR")
            self.name = "Local\\Intrusion-" + uuid.uuid4().hex
            self.mapping = _mapping(self.name, image.nbytes)
            self.frames = [
                np.ndarray(image.shape, np.uint8, self.mapping, _HEADER + i * image.nbytes)
                for i in range(_SLOTS)
            ]
            dst = self.frames[slot]
        if image is not dst:
            np.copyto(dst, image)
        self.mapping[slot] = 1
        return True


def _read_source(source, cfg, stop, send, cpu_request):
    cap = open_capture(source)
    try:
        if not cap.isOpened():
            return
        kind = source["type"]
        props = [("capture_buffer_size", cv2.CAP_PROP_BUFFERSIZE)]
        if kind == "camera" and not cfg["rejected"]:
            props.extend(
                [
                    ("camera_width", cv2.CAP_PROP_FRAME_WIDTH),
                    ("camera_height", cv2.CAP_PROP_FRAME_HEIGHT),
                    ("camera_fps", cv2.CAP_PROP_FPS),
                ]
            )
        for key, prop in props:
            if cfg.get(key, 0) > 0:
                try:
                    cap.set(prop, cfg[key])
                except cv2.error:
                    pass
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0.001 < fps < 1000:
            fps = max(1, cfg["video_fps_fallback"] if kind == "video" else cfg["camera_fps"])
        send("open", fps, int(cap.get(cv2.CAP_PROP_HW_ACCELERATION)))
        ring = _Ring()
        due = time.perf_counter()
        interval = 1 / max(1, fps)
        rewound = False
        while not stop.is_set():
            if cpu_request.is_set():
                cpu_request.clear()
                replacement = try_software_decoder(source, cap)
                if replacement is not None:
                    old, cap = cap, replacement
                    old.release()
                    send("decoder", 0)
            if kind == "video":
                delay = due - time.perf_counter()
                if delay > 0 and stop.wait(delay):
                    break
            slot = ring.available()
            if slot is None:
                # Preserve file playback when consumers temporarily hold every
                # slot. Live sources should discard stale frames instead of
                # accumulating a backlog.
                if kind == "video":
                    if stop.wait(0.005):
                        break
                    continue
                if cap.grab():
                    continue
                break
            if kind == "video":
                # Waiting on a lease does not consume a playback deadline.
                due = max(due + interval, time.perf_counter())
            if not ring.decode(cap, slot):
                if kind == "video" and cfg["loop"] and not rewound and cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    rewound = True
                    continue
                break
            rewound = False
            send("frame", ring.name, slot, ring.frames[slot].shape, time.perf_counter())
        # Keep the mapping alive for the receiver even for single-frame clips.
        if ring.mapping is not None and not ring.mapping[_SLOTS]:
            deadline = time.monotonic() + 0.5
            while not ring.mapping[_SLOTS] and time.monotonic() < deadline and not stop.wait(0.005):
                pass
    finally:
        cap.release()


def _serve(conn):
    cv2.setNumThreads(1)
    # Keep frame delivery ahead of background encoders but below the UI.
    set_priority(ABOVE_NORMAL)
    lock = threading.Lock()
    readers = {}

    def run(token, source, cfg, stop, cpu_request):
        def send(*message):
            with lock:
                conn.send((token, *message))

        error = None
        try:
            _read_source(source, cfg, stop, send, cpu_request)
        except Exception as exc:
            error = type(exc).__name__  # Backend messages can contain RTSP credentials.
        finally:
            readers.pop(token, None)
            try:
                send("end", error)
            except (OSError, EOFError):
                pass

    try:
        while True:
            command = conn.recv()
            if command is None:
                break
            token, *args = command
            if args == ["cpu"]:
                entry = readers.get(token)
                if entry:
                    entry[2].set()
            elif args:
                stop = threading.Event()
                cpu_request = threading.Event()
                thread = threading.Thread(target=run, args=(token, *args, stop, cpu_request), daemon=True)
                readers[token] = stop, thread, cpu_request
                thread.start()
            elif token in readers:
                entry = readers.get(token)
                if entry:
                    entry[0].set()
    except (OSError, EOFError):
        pass
    finally:
        active = list(readers.values())
        for stop, _, _ in active:
            stop.set()
        deadline = time.monotonic() + 0.8
        for _, thread, _ in active:
            thread.join(max(0, deadline - time.monotonic()))
        conn.close()


class RemoteCapture:
    def __init__(self, service, token):
        self.service, self.token = service, token
        self.future = Future()
        self.latest = None
        self.ended = False
        self.sequence = 0
        self.name = self.mapping = None
        self.fps = self.acceleration = 0
        self.cpu_requested = False

    def request_cpu(self):
        if not self.ended and not self.cpu_requested:
            self.cpu_requested = True
            self.service.commands.put((self.token, "cpu"))

    def isOpened(self):
        return not self.ended or self.latest is not None

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_HW_ACCELERATION:
            return self.acceleration
        return 0

    def release(self):
        if self.service.handles.pop(self.token, None) is not None:
            self.service.commands.put((self.token,))
        self.latest = self.mapping = None
        self.ended = True

    def publish(self, name, slot, shape, timestamp):
        size = shape[0] * shape[1] * 3
        if name != self.name:
            # mmap(tagname=...) would silently create a blank frame if the
            # producer exited before we could attach to its final mapping.
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenFileMappingW.restype = ctypes.c_void_p
            ref = kernel.OpenFileMappingW(4, False, name)
            if not ref:
                return
            try:
                self.mapping = _mapping(name, size)
            finally:
                kernel.CloseHandle(ctypes.c_void_p(ref))
            self.name = name
            self.mapping[_SLOTS] = 1
        frame = np.ndarray(shape, np.uint8, self.mapping, _HEADER + size * slot)
        frame.setflags(write=False)
        weakref.finalize(frame, operator.setitem, self.mapping, slot, 0)
        self.sequence += 1
        self.latest = self.sequence, timestamp, frame

    def finish(self, error):
        self.ended = True
        if not self.future.done() and self.future.set_running_or_notify_cancel():
            self.future.set_exception(RuntimeError(error or "Brak połączenia"))


class CaptureService:
    def __init__(self):
        if os.name != "nt":
            raise OSError("Named mappings require Windows")
        context = mp.get_context("spawn")
        self.conn, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child,), daemon=True)
        self.process.start()
        child.close()
        self.pid = self.process.pid
        self.commands = queue.SimpleQueue()
        self.handles = {}
        self.closed = False
        self.counter = 0
        self.receiver = threading.Thread(target=self._receive, daemon=True)
        self.sender = threading.Thread(target=self._send, daemon=True)
        self.receiver.start()
        self.sender.start()

    def cpu_seconds(self):
        return process_cpu_seconds(self.process)

    def open(self, source, cfg, loop, rejected):
        self.counter += 1
        handle = RemoteCapture(self, self.counter)
        self.handles[handle.token] = handle
        options = {
            k: float(cfg.get(k, v))
            for k, v in (
                ("camera_width", 0),
                ("camera_height", 0),
                ("camera_fps", 30),
                ("video_fps_fallback", 25),
                ("capture_buffer_size", 1),
            )
        }
        options.update(loop=loop, rejected=rejected)
        if self.closed:
            self.handles.pop(handle.token, None)
            handle.finish("Proces kamer zakończył pracę")
        else:
            self.commands.put((handle.token, source, options))
        return handle.future

    def _send(self):
        try:
            while True:
                command = self.commands.get()
                self.conn.send(command)
                if command is None:
                    return
        except (OSError, EOFError):
            return

    def _receive(self):
        try:
            while True:
                token, kind, *args = self.conn.recv()
                handle = self.handles.get(token)
                if handle is None:
                    continue
                if kind == "open":
                    handle.fps, handle.acceleration = args
                    if handle.future.set_running_or_notify_cancel():
                        handle.future.set_result(handle)
                    else:
                        handle.release()
                elif kind == "frame":
                    handle.publish(*args)
                elif kind == "decoder":
                    handle.acceleration = args[0]
                else:
                    self.handles.pop(token, None)
                    handle.finish(*args)
        except (EOFError, OSError):
            pass
        finally:
            self.closed = True
            for handle in list(self.handles.values()):
                handle.finish("Proces kamer zakończył pracę")
            self.handles.clear()

    def stop(self):
        self.commands.put(None)
        self.process.join(1.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
        self.conn.close()
        self.receiver.join(0.5)
        self.sender.join(0.5)
