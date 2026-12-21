"""Chia dữ liệu theo DANH TÍNH (identity-disjoint) - báo cáo mục 4.2.

Danh sách danh tính sạch (795), development (243), test (552) và bị loại (126)
được kế thừa từ Model 1. Tập test giữ nguyên như Model 1; chỉ development được
chia tiếp thành train (194) và validation (49). Vì chia theo danh tính, không
người nào có ảnh ở hai tập, nên kết quả test đo khả năng tổng quát hóa sang
người chưa từng thấy.
"""

from collections import defaultdict

import numpy as np


def rows_by_identity(cache):
    """Gom chỉ số ảnh theo danh tính: {danh tính: [chỉ số ảnh]}."""
    rows = defaultdict(list)
    for index, identity in enumerate(cache.identity_ids):
        rows[str(identity)].append(index)
    return rows


def validate_split(cache, split):
    """Kiểm tra bốn tập không giao nhau, không lặp danh tính và phủ đúng toàn bộ danh tính trong cache."""
    seen = set()
    for name in ("train", "validation", "test", "excluded"):
        ids = set(split[name])
        if seen & ids or len(ids) != len(split[name]):
            raise ValueError("Split membership overlaps or contains repeated IDs")
        seen.update(ids)
    if seen != set(cache.identity_ids):
        raise ValueError("Split membership must match the cache")


STRATIFIED_RULE = "distinct_count_rank_quintiles_v1"


def split_membership(counts, *, cleaned, development, test, excluded, seed=42, rule="legacy"):
    """Tạo split train / validation / test / excluded từ danh sách đã xác minh.

    counts: {danh tính: số ảnh không trùng lặp}. Kiểm tra cứng các con số
    795 / 243 / 552 / 126 và quan hệ: cleaned = development hợp test, development
    và test rời nhau, cleaned và excluded rời nhau.

    Quy tắc "distinct_count_rank_quintiles_v1" (quy tắc thực tế được dùng):
    sắp 243 danh tính development theo số ảnh, chia thành 5 nhóm (quintile), rồi
    rút validation theo tỷ lệ 49/243 từ mỗi nhóm (seed 42). Nhờ vậy validation có
    phân bố số ảnh giống train (phân tầng). Phần còn lại là train.
    Mọi danh tính train phải có ít nhất 8 ảnh khác nhau.
    """
    lists = [tuple(group) for group in (cleaned, development, test, excluded)]
    clean, dev, test, excluded = map(set, lists)
    if tuple(map(len, lists)) != (795, 243, 552, 126) or tuple(map(len, (clean, dev, test, excluded))) != (795, 243, 552, 126):
        raise ValueError("Incomplete Model 1 membership")
    if clean != dev | test or dev & test or clean & excluded:
        raise ValueError("Inconsistent Model 1 membership")
    if set(counts) != clean | excluded:
        raise ValueError("Embedding counts must cover the original membership")
    rng = np.random.default_rng(seed)
    if rule == STRATIFIED_RULE:
        ordered = sorted(dev, key=lambda identity: (counts[identity], identity))
        strata = np.array_split(ordered, 5)
        # Hạn ngạch validation mỗi tầng tỷ lệ với kích thước tầng; phần dư chia cho tầng có phần lẻ lớn nhất.
        quotas = [len(group) * 49 // 243 for group in strata]
        remainder = sorted(range(5), key=lambda i: (-(len(strata[i]) * 49 % 243), i))
        for index in remainder[:49 - sum(quotas)]:
            quotas[index] += 1
        validation = {str(identity) for group, quota in zip(strata, quotas)
                      for identity in rng.permutation(group)[:quota]}
        train, val = sorted(dev - validation), sorted(validation)
    elif rule == "legacy":
        order = rng.permutation(sorted(dev)).tolist()
        train, val = order[:194], order[194:]
    else:
        raise ValueError(f"Unknown split rule: {rule}")
    if any(counts[identity] < 8 for identity in train):
        raise ValueError("Training identities require eight distinct embeddings")
    return dict(train=train, validation=val, test=sorted(test), excluded=sorted(excluded))


def model1_split(cache, **settings):
    """Tính lại split từ cache (đếm ảnh theo nhóm vector trùng) và kiểm tra hợp lệ."""
    rows = rows_by_identity(cache)
    counts = {identity: len(set(cache.duplicate_groups[indices])) for identity, indices in rows.items()}
    split = split_membership(counts, **settings)
    validate_split(cache, split)
    return split
