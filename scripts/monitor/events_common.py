from __future__ import annotations
import os

_EVENT_PREBUFFER_MAX_BYTES = 64 * 1024 * 1024
_EVENT_PREBUFFER_RAM_FRACTION = 1 / 32
_EVENT_PREBUFFER_MIN_TOTAL_BYTES = 8 * 1024 * 1024
_EVENT_PREBUFFER_MAX_TOTAL_BYTES = 512 * 1024 * 1024


def _available_physical_memory_bytes() -> int:
    """Return available physical RAM without adding a runtime dependency."""
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except (AttributeError, OSError, TypeError, ValueError):
            pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        # Conservative fallback when the platform exposes no RAM query.
        return _EVENT_PREBUFFER_MAX_BYTES


def _event_prebuffer_budget(source_count: int, available_ram: int) -> int:
    """Share at most 1/32 of free RAM across live sources, capped at 64 MiB each."""
    count = max(1, int(source_count))
    per_source_total = _EVENT_PREBUFFER_MAX_BYTES * count
    ram_total = max(
        _EVENT_PREBUFFER_MIN_TOTAL_BYTES,
        int(int(available_ram) * _EVENT_PREBUFFER_RAM_FRACTION),
    )
    return min(per_source_total, ram_total, _EVENT_PREBUFFER_MAX_TOTAL_BYTES)


def _sample_cursor(previous: float, now: float, interval: float) -> float:
    # Preserve the fractional part of a period when camera and codec rates differ.
    return previous + interval if previous > 0 and now - previous < 2 * interval else now
