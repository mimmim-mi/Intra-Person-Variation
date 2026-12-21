"""Hàm phụ trợ: cố định seed và ghi JSON."""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_all(seed):
    """Cố định seed cho random, NumPy và PyTorch để kết quả tái lập."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def write_json(path, value):
    """Ghi JSON (tạo thư mục cha nếu cần)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
