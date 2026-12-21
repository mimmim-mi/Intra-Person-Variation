"""Bộ đệm có giới hạn cho trạng thái State Adapter khi nhánh population đã đóng băng.

Thuộc hướng KHẢO SÁT ITO-Net (báo cáo mục 3.4.1), không thuộc Model 2 cuối cùng (V2).
"""

import hashlib
from collections import OrderedDict

import torch

from .checkpoint import fingerprint


class AdapterCache:
    """Lưu trạng thái adapter theo chỉ số ảnh; bị xóa khi tham số population hoặc dữ liệu thay đổi."""
    def __init__(self, max_rows):
        self.max_rows = max_rows
        self.rows = OrderedDict()
        self.key = None

    def invalidate(self):
        self.rows.clear()
        self.key = None

    def bind(self, population, dataset, config):
        digest = hashlib.sha256()
        for name, value in population.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().contiguous().numpy().tobytes())
        key = fingerprint([digest.hexdigest(), dataset, config])
        if self.key != key:
            self.rows.clear()
            self.key = key

    @torch.no_grad()
    def gather(self, adapter, embeddings, indices):
        if self.key is None or any(p.requires_grad for p in adapter.parameters()):
            raise ValueError("Adapter cache requires a bound, frozen population")
        miss = [i for i, key in enumerate(indices) if int(key) not in self.rows]
        if miss:
            inputs = embeddings[miss]
            states = adapter(inputs / inputs.norm(dim=-1, keepdim=True))
            for i, state in zip(miss, states):
                self.rows[int(indices[i])] = state.clone()
        result = []
        for key in map(int, indices):
            self.rows.move_to_end(key)
            result.append(self.rows[key])
        while len(self.rows) > self.max_rows:
            self.rows.popitem(last=False)
        return torch.stack(result)
