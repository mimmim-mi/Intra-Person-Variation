"""Dựng, niêm phong và kiểm tra manifest trial; chọn ngưỡng theo FAR (báo cáo mục 4.3 - 4.5).

Giao thức:
  * "model1" (3+1): 3 ảnh enrollment, 1 ảnh probe (mục 4.3.1).
  * "ito": 12 ô (n_A, n_B) với n_A thuộc {1, 2, 3, 5}, n_B thuộc {1, 2, 3} (mục 4.3.2).
Mỗi genuine trial kèm impostor_per_genuine impostor: nửa đầu là hard (lấy từ 5
danh tính có centroid gần probe nhất), nửa sau là random (mục 4.3.3).

Manifest được "niêm phong" bằng SHA-256 của toàn bộ nội dung; mọi chỉnh sửa
sau đó đều làm fingerprint không khớp và validate_protocol() sẽ báo lỗi.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from model2.data.splits import rows_by_identity

# Hai hằng số và hai hàm dưới đây được chuyển NGUYÊN VĂN từ src/model2/data/sampler.py
# (bản đầy đủ ở tag archive/full-models). A_SIZES / B_SIZES: các kích thước n_A, n_B
# của giao thức ITO (mục 4.3.2).
A_SIZES = (1, 2, 3, 5)
B_SIZES = (1, 2, 3)


def distinct_rows(cache):
    """Giữ ảnh đầu tiên của mỗi nhóm vector trùng hệt trong từng danh tính.

    Trả về {danh tính: [chỉ số ảnh đại diện]}. Mọi giao thức và fit_transforms
    dùng hàm này, nên ảnh trùng không bao giờ được đếm hai lần.
    """
    by_id = rows_by_identity(cache)
    for identity, rows in by_id.items():
        representatives = {}
        for row in rows:
            representatives.setdefault(int(cache.duplicate_groups[row]), row)
        by_id[identity] = list(representatives.values())
    return by_id


def unit_centroids(cache, rows):
    """Centroid (trung bình) của mỗi nhóm chỉ số ảnh, chuẩn hóa L2. Trả về [số nhóm, 512]."""
    centers = np.stack([cache.embeddings[indices].mean(axis=0) for indices in rows])
    return centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)


# Các ô (n_A, n_B) của từng giao thức: ITO có 4 x 3 = 12 ô, 3+1 có 1 ô.
CELLS = {"ito": tuple((a, b) for a in A_SIZES for b in B_SIZES), "model1": ((3, 1),)}


def _digest(value):
    """SHA-256 của JSON đã sắp xếp khóa - dùng làm fingerprint của manifest."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_protocol(cache, identities, *, split, protocol="ito", genuine_per_cell=2000,
                   impostors_per_genuine=10, seed=42):
    """Dựng danh sách trial có nhãn cho một tập danh tính (train, validation hoặc test).

    Đầu vào:
      cache            : EmbeddingCache.
      identities       : danh tính của ĐÚNG MỘT tập (ví dụ data.split["test"]). Mọi ảnh
                         enrollment và probe đều lấy từ các danh tính này, nên không
                         có ảnh nào của tập khác lọt vào (chống rò rỉ train - test).
      split            : nhãn "validation" hoặc "test" (trial train cũng dùng nhãn
                         "validation" vì hàm chỉ chấp nhận hai giá trị này).
      protocol         : "ito" hoặc "model1".
      genuine_per_cell : số genuine trial mỗi ô (n_A, n_B).
      impostors_per_genuine : số impostor mỗi genuine (chẵn; nửa hard, nửa random).
      seed             : hạt giống ngẫu nhiên (42) để tái lập chính xác.

    Quy trình mỗi genuine trial:
      1. Chọn danh tính probe theo vòng hoán vị (mỗi danh tính được dùng đều nhau).
      2. Lấy n_A + n_B ảnh KHÁC NHAU của danh tính đó: n_A ảnh đầu là enrollment,
         n_B ảnh sau là probe.
      3. Impostor dùng CHUNG ảnh probe, chỉ thay enrollment bằng n_A ảnh của
         danh tính khác. Ảnh có vector trùng hệt ảnh probe bị loại.
      4. Hard impostor: chọn từ 5 danh tính có centroid gần centroid probe nhất
         (cosine). Random impostor: chọn từ mọi danh tính còn lại đủ ảnh.
    Đầu ra: manifest dict(cache, split, protocol, identities, trials, fingerprint).
    """
    if protocol not in CELLS or split not in ("validation", "test"):
        raise ValueError("Expected an evaluation protocol and split")
    if genuine_per_cell < 1 or impostors_per_genuine < 2 or impostors_per_genuine % 2:
        raise ValueError("Need genuine trials and an even positive number of impostors per genuine")
    identities = sorted(map(str, identities))
    # Chỉ dùng một ảnh đại diện cho mỗi nhóm vector trùng hệt nhau trong cùng danh tính.
    pools = distinct_rows(cache)
    if len(set(identities)) != len(identities) or len(identities) < 2 or not set(identities) <= pools.keys():
        raise ValueError("Invalid evaluation identities")
    pools = {identity: np.asarray(pools[identity]) for identity in identities}
    # Centroid của mỗi danh tính trong tập, dùng để xếp hạng độ gần khi chọn hard impostor.
    centers = unit_centroids(cache, pools.values())
    similarities = centers @ centers.T
    # Với mỗi danh tính: danh sách danh tính khác sắp theo cosine centroid giảm dần (gần nhất trước).
    rankings = {identity: [identities[j] for j in np.argsort(-similarities[i], kind="stable") if j != i]
                for i, identity in enumerate(identities)}
    rng = np.random.default_rng(seed)
    trials = []
    for na, nb in CELLS[protocol]:
        eligible = [identity for identity in identities if len(pools[identity]) >= na + nb]
        if not eligible:
            raise ValueError(f"No genuine identities eligible for {(na, nb)}")
        probe_cycle = []
        for _ in range(genuine_per_cell):
            if not probe_cycle:
                probe_cycle = rng.permutation(eligible).tolist()
            probe = probe_cycle.pop()
            # n_A + n_B ảnh không lặp: enrollment và probe của genuine trial không bao giờ dùng chung ảnh.
            chosen = rng.choice(pools[probe], na + nb, replace=False)
            b = chosen[na:].tolist()
            trials.append(dict(a=chosen[:na].tolist(), b=b, label=1, kind="genuine"))
            # Nhóm vector của ảnh probe - impostor không được dùng ảnh có vector trùng với probe.
            blocked = cache.duplicate_groups[b]
            # Cache representatives are unique per ID. Only filter cross-ID duplicates.
            candidates = {}
            def available(identity):
                """Ảnh của một danh tính khác sau khi loại các ảnh có vector trùng với ảnh probe (có bộ nhớ đệm)."""
                if identity not in candidates:
                    rows = pools[identity]
                    candidates[identity] = rows[~np.isin(cache.duplicate_groups[rows], blocked)]
                return candidates[identity]
            ranked = [identity for identity in rankings[probe] if len(pools[identity]) >= na]
            hard = []
            for identity in ranked:
                if len(available(identity)) >= na:
                    hard.append(identity)
                    # Hard pool = 5 danh tính gần nhất (siêu tham số cố định).
                    if len(hard) == 5:
                        break
            if not hard:
                raise ValueError("No negative gallery with independent evidence")
            for i in range(impostors_per_genuine):
                # Nửa đầu impostor là hard, nửa sau là random (với 10 impostor: 5 hard + 5 random).
                kind = "hard" if i < impostors_per_genuine // 2 else "random"
                choices = hard if kind == "hard" else ranked
                for index in rng.permutation(len(choices)):
                    rows = available(choices[index])
                    if len(rows) >= na:
                        a = rng.choice(rows, na, replace=False).tolist()
                        trials.append(dict(a=a, b=b, label=0, kind=kind))
                        break
    return seal_protocol(cache, trials, identities, split=split, protocol=protocol)


def seal_protocol(cache, trials, identities, *, split, protocol):
    """Đóng gói danh sách trial thành manifest, gắn fingerprint và kiểm tra ngay."""
    manifest = dict(cache=cache.fingerprint(), split=split, protocol=protocol,
                    identities=sorted(identities), trials=trials)
    manifest["fingerprint"] = _digest(manifest)
    validate_protocol(cache, manifest, identities, split=split)
    return manifest


def validate_protocol(cache, manifest, identities, *, split):
    """Kiểm tra manifest so với danh sách danh tính được cung cấp độc lập.

    Báo lỗi nếu: fingerprint không khớp nội dung; manifest thuộc split khác; có
    danh tính ngoài tập cho phép (rò rỉ danh tính); kích thước trial không thuộc
    giao thức; một trial dùng hai ảnh trùng vector; enrollment hoặc probe trộn
    nhiều danh tính; nhãn không khớp (label phải bằng 1 đúng khi hai bên cùng danh tính).
    """
    payload = {key: value for key, value in manifest.items() if key != "fingerprint"}
    if manifest.get("fingerprint") != _digest(payload) or manifest["cache"] != cache.fingerprint():
        raise ValueError("Protocol fingerprint mismatch")
    allowed = set(identities)
    if (split not in ("validation", "test") or manifest["split"] != split
            or manifest["identities"] != sorted(allowed)):
        raise ValueError("Manifest split membership mismatch")
    cells = CELLS.get(manifest["protocol"], ())
    if not cells or not manifest["trials"] or not allowed <= set(cache.identity_ids):
        raise ValueError("Invalid protocol")
    for trial in manifest["trials"]:
        a, b, label, kind = (trial[key] for key in ("a", "b", "label", "kind"))
        rows = a + b
        if ((len(a), len(b)) not in cells or any(type(i) is not int or not 0 <= i < len(cache.embeddings) for i in rows)
                or len(set(cache.duplicate_groups[rows])) != len(rows)):
            raise ValueError("Invalid trial shape, duplicate evidence or row index")
        ida, idb = set(cache.identity_ids[a]), set(cache.identity_ids[b])
        if (len(ida) != 1 or len(idb) != 1 or not (ida | idb) <= allowed
                or type(label) is not int or label != int(ida == idb)
                or kind not in (("genuine",) if label else ("hard", "random", "impostor"))):
            raise ValueError("Invalid trial label, kind or identity leakage")


def read_protocol(path, cache, identities, *, split):
    """Đọc manifest từ file JSON và kiểm tra ngay."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_protocol(cache, manifest, identities, split=split)
    return manifest


def write_protocol(path, manifest):
    """Ghi manifest ra file mới (chế độ "x": không ghi đè file cũ)."""
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, separators=(",", ":"))


def b0_centroid_cosine(enrollment, probe):
    """Điểm baseline B0 / Model 1: cosine giữa centroid enrollment và centroid probe.

    enrollment [..., n_A, 512], probe [..., n_B, 512] -> điểm [...]. Báo cáo mục 3.3.
    """
    a, b = enrollment.mean(axis=-2), probe.mean(axis=-2)
    norms = np.maximum(np.linalg.norm(a, axis=-1), 1e-8) * np.maximum(np.linalg.norm(b, axis=-1), 1e-8)
    return (a * b).sum(axis=-1) / norms


def validation_far_threshold(scores, labels, *, split, target_far=0.001):
    """Chọn ngưỡng thấp nhất sao cho FAR không vượt target_far, với quy tắc score >= ngưỡng.

    Cách làm: sắp xếp điểm impostor giảm dần, lấy điểm ở vị trí floor(target_far * N)
    rồi nâng lên một bước số thực nhỏ nhất (nextafter). Khi đó đúng floor(target_far * N)
    impostor có điểm >= ngưỡng, tức FAR <= target_far.

    Lưu ý tên hàm: tham số split phải là "validation" (một cờ an toàn để hàm không bị
    gọi trên test). Trong pipeline cuối cùng, hàm được gọi trên điểm TRAIN để tạo
    ngưỡng khóa (báo cáo mục 4.5.1) và trên từng nhóm trial để tính "matched FAR".
    """
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if (split != "validation" or not 0 <= target_far < 1 or scores.ndim != 1
            or scores.shape != labels.shape or not np.isfinite(scores).all()
            or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Threshold requires valid validation scores and labels")
    negatives = np.sort(scores[labels == 0])[::-1]
    if not len(negatives):
        raise ValueError("Threshold requires validation impostors")
    return float(np.nextafter(negatives[int(np.floor(target_far * len(negatives)))], np.inf))


def apply_threshold(scores, threshold):
    """Quyết định chấp nhận: True khi score >= threshold (báo cáo: decision rule s >= tau)."""
    return np.asarray(scores, dtype=np.float64) >= threshold
