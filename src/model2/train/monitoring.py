"""Chẩn đoán trong khi huấn luyện (bộ nhớ, jitter Cholesky, ổn định loss) mà không thêm đường gradient.

Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

import ctypes
import math
import sys
from collections import deque

import torch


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


class RidgeMonitor:
    """Đếm số lần phải thêm jitter khi phân rã Cholesky và mức bão hòa của operator cá nhân."""
    def __init__(self, sample_condition):
        self.sample_condition = sample_condition
        self.total = self.jitter = 0
        self.condition = None
        self.saturated = self.residuals = 0

    def factor(self, factor, failures, kind):
        self.total += failures.numel()
        self.jitter += int(failures.sum())
        if self.sample_condition and kind == "operator" and failures.numel():
            rows = factor.reshape(-1, 8, 8)[:16]
            maximum = float(torch.linalg.cond(rows).square().max())
            self.condition = maximum if self.condition is None else max(self.condition, maximum)

    @torch.no_grad()
    def residual(self, operator, population, gamma, mask):
        active = mask & (gamma[:, None] > 0)
        norm = (operator - population).norm(dim=(-2, -1))
        self.residuals += int(active.sum())
        self.saturated += int((active & (norm >= 0.95 * gamma[:, None])).sum())

    def report(self):
        jitter = self.jitter / max(1, self.total)
        saturation = self.saturated / max(1, self.residuals) if self.residuals else None
        condition = self.condition if self.condition is None or math.isfinite(self.condition) else None
        return dict(jitter_fraction=jitter, condition_sample_max=condition,
                    residual_saturation=saturation, jitter_warning=jitter > .001,
                    condition_warning=self.condition is not None and self.condition > 1e4,
                    saturation_warning=saturation is not None and saturation > .5)


class Stability:
    """Theo dõi lỗi số học và đột biến loss để quyết định rollback."""
    def __init__(self, *, window=1000, loss_streak=20):
        self.window, self.loss_streak = window, loss_streak
        self.errors = deque(maxlen=window)
        self.loss_ema = None
        self.streak = 0

    def observe(self, finite, loss):
        self.errors.append(not finite)
        if loss is not None:
            spike = self.loss_ema is not None and loss > 5 * self.loss_ema
            self.streak = self.streak + 1 if spike else 0
            if self.loss_ema is None:
                self.loss_ema = loss
            elif not spike:
                self.loss_ema = .99 * self.loss_ema + .01 * loss
        else:
            self.streak = 0
        return ((len(self.errors) == self.window and sum(self.errors) / self.window > .005)
                or self.streak >= self.loss_streak)

    def state_dict(self):
        return dict(errors=list(self.errors), loss_ema=self.loss_ema, streak=self.streak)

    def load_state_dict(self, state):
        self.errors = deque(state["errors"], maxlen=self.window)
        self.loss_ema, self.streak = state["loss_ema"], state["streak"]
