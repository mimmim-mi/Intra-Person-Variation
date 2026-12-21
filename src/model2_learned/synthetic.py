"""Dữ liệu tổng hợp chỉ để kiểm thử phần mềm, không phải bằng chứng khoa học.

Thuộc pipeline M2-Learned CŨ (trước ITO-Net), chỉ chạy trên dữ liệu tổng hợp; không thuộc Model 2 cuối cùng (V2) và không có trong báo cáo.
"""
import argparse
from pathlib import Path

import numpy as np


def generate(path, seed=123, identities=12, samples=12):
    """Sinh embedding giả: tâm ngẫu nhiên cho mỗi danh tính + nhiễu Gaussian, ghi ra NPZ."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(identities, 512))
    x = np.repeat(centers, samples, axis=0) + rng.normal(size=(identities * samples, 512)) * 0.8
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeddings=x, identity_ids=np.repeat(np.arange(identities), samples),
             sample_ids=np.array([f'synthetic-{i}' for i in range(len(x))]), synthetic=np.array(True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='data/synthetic/embeddings.npz')
    args = parser.parse_args()
    generate(args.output)
