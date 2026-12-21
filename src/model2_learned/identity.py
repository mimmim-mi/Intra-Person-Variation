"""Bộ mã hóa danh tính MLP 512 -> 256 -> 128.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
from torch import nn


class IdentityEncoder(nn.Sequential):
    """MLP hai lớp ánh xạ embedding sang không gian danh tính 128 chiều."""
    def __init__(self):
        super().__init__(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128))
