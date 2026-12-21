"""Khoảng tin cậy bằng paired bootstrap, lấy mẫu lại theo DANH TÍNH PROBE (báo cáo mục 4.6).

Vì sao theo danh tính: nhiều trial dùng chung một danh tính probe nên không độc
lập. Nếu lấy mẫu lại từng trial, khoảng tin cậy sẽ hẹp giả tạo. Ở đây mỗi lần
lặp chọn lại (có hoàn lại) các danh tính probe; mọi trial của danh tính được
chọn k lần nhận trọng số k.

Vì sao "paired": hai hệ được so sánh trên cùng trial và cùng trọng số trong mỗi
lần lặp, nên khoảng tin cậy là của HIỆU giữa hai hệ.
"""

import numpy as np


def auc_stat(labels, scores):
    """Tạo hàm tính ROC-AUC có trọng số (dùng trong bootstrap).

    Sắp hạng điểm một lần; mỗi lần gọi statistic(weights) tính AUC theo công thức
    Mann-Whitney có trọng số (trường hợp điểm bằng nhau tính 0,5). Kết quả trùng
    roc_auc_score khi mọi trọng số bằng 1.
    """
    _, rank = np.unique(scores, return_inverse=True)
    pos = np.asarray(labels) == 1
    size = int(rank.max()) + 1

    def statistic(weights):
        p = np.bincount(rank[pos], weights=weights[pos], minlength=size)
        n = np.bincount(rank[~pos], weights=weights[~pos], minlength=size)
        mass = p.sum() * n.sum()
        return float(p @ (np.cumsum(n) - .5 * n) / mass) if mass else np.nan

    return statistic


def paired_interval(clusters, statistic, *, replicates=2000, seed=42):
    """Khoảng tin cậy 95% theo phân vị cho một thống kê, bootstrap theo cụm.

    clusters  : [T] mã cụm của từng trial (danh tính probe).
    statistic : hàm nhận trọng số [T] và trả về một số (ví dụ hiệu TAR hoặc hiệu AUC).
    replicates, seed : số lần lặp và hạt giống. Mặc định 2.000, nhưng pipeline cuối
                       gọi với 1.000 (T12, T13) và 500 (T10).
    Trả về dict(estimate, ci95=[2,5%; 97,5%], clusters, valid_replicates).
    """
    _, groups = np.unique(clusters, return_inverse=True)
    count = int(groups.max()) + 1 if len(groups) else 0
    estimate = statistic(np.ones(len(groups))) if count else np.nan
    estimates = []
    if count >= 2:
        rng = np.random.default_rng(seed)
        for _ in range(replicates):
            # Rút ngẫu nhiên count danh tính có hoàn lại; trọng số trial = số lần danh tính của nó được rút.
            weights = np.bincount(rng.integers(count, size=count), minlength=count)[groups]
            value = statistic(weights)
            if np.isfinite(value):
                estimates.append(value)
    bounds = np.quantile(estimates, [.025, .975]).tolist() if estimates else [None, None]
    return dict(estimate=float(estimate) if np.isfinite(estimate) else None,
                ci95=bounds, clusters=count, valid_replicates=len(estimates))


def auc_difference(labels, first, second):
    """Hàm thống kê: AUC(hệ thứ nhất) - AUC(hệ thứ hai) với cùng trọng số."""
    a, b = auc_stat(labels, first), auc_stat(labels, second)
    return lambda weights: a(weights) - b(weights)


def gain_gap(labels, values):
    """Hàm thống kê: trung bình có trọng số của values trên genuine trừ trên impostor."""
    positive = np.asarray(labels) == 1
    values = np.asarray(values)

    def statistic(weights):
        p, n = weights[positive], weights[~positive]
        if not p.sum() or not n.sum():
            return np.nan
        return np.average(values[positive], weights=p) - np.average(values[~positive], weights=n)

    return statistic
