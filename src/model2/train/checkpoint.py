"""CPU checkpoint envelope with integrity checks and atomic publication."""

import hashlib
import io
import json
import os
import random
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

MAGIC = b"ITO-V23-1\n"


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def rng_state():
    kind, values, position, has_gaussian, gaussian = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, values.tolist(), position, has_gaussian, gaussian),
                torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    kind, values, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((kind, np.asarray(values, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])


def read_checkpoint(path):
    with Path(path).open("rb") as stream:
        if stream.readline() != MAGIC:
            raise ValueError("Unsupported ITO checkpoint format")
        digest = stream.read(64)
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest().encode() != digest:
        raise ValueError("Checkpoint SHA-256 mismatch")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


class CheckpointStore:
    def __init__(self, directory, *, run_id=None, retain=3):
        self.directory = Path(directory)
        marker = self.directory / "run-id"
        self.retain = retain
        if run_id is None:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.run_id = uuid.uuid4().hex
            marker.write_text(self.run_id, encoding="ascii")
        else:
            if not marker.is_file() or marker.read_text(encoding="ascii") != run_id:
                raise ValueError("Checkpoint belongs to a different run directory")
            self.run_id = run_id

    def save(self, name, state):
        if Path(name).name != name:
            raise ValueError("Checkpoint name must be a filename")
        target = self.directory / f"{name}.pt"
        buffer = io.BytesIO()
        torch.save(dict(state, run_id=self.run_id), buffer)
        payload = buffer.getbuffer()
        digest = hashlib.sha256(payload).hexdigest().encode()
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(MAGIC)
                stream.write(digest)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                with temp.open("rb") as checked:
                    checked.seek(len(MAGIC) + 64)
                    if hashlib.file_digest(checked, "sha256").hexdigest().encode() != digest:
                        raise OSError("Checkpoint verification failed before rename")
                os.replace(temp, target)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)
        if name.startswith("step-"):
            old = sorted(self.directory.glob("step-*.pt"))[:-self.retain]
            for path in old:
                path.unlink()
        return target
