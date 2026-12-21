"""Đọc file embedding gốc của Model 1 như DỮ LIỆU THUẦN, không thực thi pickle.

File PKL được duyệt bằng pickletools (chỉ đọc mã lệnh), lấy ra tên danh tính,
tên ảnh và buffer float32. Kiểm tra SHA-256, đúng 921 danh tính và 180.600 ảnh.
"""

import hashlib
import pickletools
import re
from pathlib import Path

import numpy as np

from .cache import EmbeddingCache, PKL_SHA256, _duplicate_groups


def load_audited_export(path):
    """Read only the known little-endian C-order FP32 export, verified on one handle."""
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != PKL_SHA256:
            raise ValueError("Audited export SHA-256 mismatch")
        stream.seek(0)
        identities, image_names, vectors = _read_buffers(stream)
    return EmbeddingCache(vectors, np.asarray(identities), np.asarray(image_names),
                          np.arange(len(vectors)), _duplicate_groups(vectors), digest)


def _read_buffers(stream, *, expected_identities=921, expected_images=180600):
    """Duyệt mã lệnh pickle, ghép (danh tính, tên ảnh, ma trận [n, 512]) và kiểm tra số lượng."""
    identities, images, arrays = [], [], []
    identity, names, buffer = None, [], None
    integers = []
    seen = set()
    stopped = False
    for opcode, value, _ in pickletools.genops(stream):
        name = opcode.name
        if name == "SHORT_BINUNICODE":
            if re.fullmatch(r"id_\d+", value):
                if identity is not None or value in seen:
                    raise ValueError("Incomplete or duplicate identity in export")
                identity = value
            elif value.lower().endswith(".jpg"):
                names.append(value)
        elif name == "BYTEARRAY8":
            if identity is None or buffer is not None:
                raise ValueError("Unexpected embedding buffer")
            buffer = value
            integers.clear()
        elif name in ("BININT", "BININT1", "BININT2") and buffer is not None:
            integers.append(value)
        elif name == "TUPLE2":
            if (buffer is None or len(integers) < 2 or integers[-2:] != [len(names), 512]
                    or not names or len(buffer) != 2048 * len(names)):
                raise ValueError("Embedding shape does not match audited export")
            arrays.append(np.frombuffer(buffer, dtype="<f4").reshape(-1, 512))
            identities.extend([identity] * len(names))
            images.extend(names)
            seen.add(identity)
            identity, names, buffer = None, [], None
        elif name == "STOP":
            stopped = True
    if (not stopped or stream.read(1) or identity is not None or names or buffer is not None
            or len(seen) != expected_identities or len(images) != expected_images):
        raise ValueError("Incomplete audited export")
    return identities, images, np.concatenate(arrays)
