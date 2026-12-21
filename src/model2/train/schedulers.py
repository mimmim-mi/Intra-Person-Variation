"""Lịch learning rate: warmup tuyến tính rồi cosine, kèm hệ số giảm khi rollback.

Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

import math


class WarmupCosine:
    """Warmup tuyến tính tới peak, sau đó giảm theo cosine về minimum; nhân thêm multiplier khi rollback."""
    def __init__(self, optimizer, *, peak, minimum, warmup, total):
        if not 0 <= warmup < total or not 0 < minimum <= peak:
            raise ValueError("Invalid warmup, schedule length or learning rates")
        self.optimizer = optimizer
        self.peak, self.minimum, self.warmup, self.total = peak, minimum, warmup, total
        self.iteration, self.multiplier = 0, 1.

    def apply(self, iteration):
        self.iteration = iteration
        if self.warmup and iteration <= self.warmup:
            rate = self.peak * iteration / self.warmup
        else:
            start = max(1, self.warmup)
            progress = min(1., (iteration - start) / max(1, self.total - start))
            rate = self.minimum + (self.peak - self.minimum) * (1 + math.cos(math.pi * progress)) / 2
        for group in self.optimizer.param_groups:
            group["lr"] = rate * self.multiplier
        return rate * self.multiplier

    def state_dict(self):
        return dict(iteration=self.iteration, multiplier=self.multiplier)

    def load_state_dict(self, state):
        self.iteration, self.multiplier = state["iteration"], state["multiplier"]
