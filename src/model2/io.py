"""Tiện ích dùng chung của pipeline V2: fingerprint SHA-256, ghi JSON nguyên tử, đo bộ nhớ.

Các hàm được chuyển NGUYÊN VĂN (không sửa logic) từ các module của hướng khảo sát,
nay đã xóa khỏi nhánh v2-only (bản đầy đủ ở tag archive/full-models):
  * fingerprint()     từ src/model2/train/checkpoint.py
  * publish()         từ scripts/run_ito_residual.py
  * working_set_mib() từ src/model2/train/monitoring.py
"""

import ctypes
import hashlib
import json
import sys


def fingerprint(value):
    """SHA-256 của JSON đã sắp xếp khóa: cùng nội dung luôn cho cùng mã, đổi một giá trị là mã đổi."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def publish(path, value):
    """Ghi JSON nguyên tử: ghi file tạm rồi đổi tên, tránh file hỏng khi bị ngắt giữa chừng."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def working_set_mib(*, peak=False):
    """Bộ nhớ RAM tiến trình đang dùng (hoặc đỉnh) tính bằng MiB."""
    if sys.platform == "win32":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "working", "peak_paged",
                "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
            ]

        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if get_memory(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
            return (counters.peak if peak else counters.working) / 2**20
    return None
