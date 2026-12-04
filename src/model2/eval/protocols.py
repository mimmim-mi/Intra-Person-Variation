"""Fixed ITO and Model 1-shaped evaluation manifests and validation thresholds."""

import hashlib
import json
from pathlib import Path

import numpy as np

from model2.data.sampler import A_SIZES, B_SIZES, distinct_rows, unit_centroids

CELLS = {"ito": tuple((a, b) for a in A_SIZES for b in B_SIZES), "model1": ((3, 1),)}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def build_protocol(cache, identities, *, split, protocol="ito", genuine_per_cell=2000,
                   impostors_per_genuine=10, seed=42):
    if protocol not in CELLS or split not in ("validation", "test"):
        raise ValueError("Expected an evaluation protocol and split")
    if genuine_per_cell < 1 or impostors_per_genuine < 2 or impostors_per_genuine % 2:
        raise ValueError("Need genuine trials and an even positive number of impostors per genuine")
    identities = sorted(map(str, identities))
    pools = distinct_rows(cache)
    if len(set(identities)) != len(identities) or len(identities) < 2 or not set(identities) <= pools.keys():
        raise ValueError("Invalid evaluation identities")
    pools = {identity: np.asarray(pools[identity]) for identity in identities}
    centers = unit_centroids(cache, pools.values())
    similarities = centers @ centers.T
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
            chosen = rng.choice(pools[probe], na + nb, replace=False)
            b = chosen[na:].tolist()
            trials.append(dict(a=chosen[:na].tolist(), b=b, label=1, kind="genuine"))
            blocked = cache.duplicate_groups[b]
            # Cache representatives are unique per ID. Only filter cross-ID duplicates.
            candidates = {}
            def available(identity):
                if identity not in candidates:
                    rows = pools[identity]
                    candidates[identity] = rows[~np.isin(cache.duplicate_groups[rows], blocked)]
                return candidates[identity]
            ranked = [identity for identity in rankings[probe] if len(pools[identity]) >= na]
            hard = []
            for identity in ranked:
                if len(available(identity)) >= na:
                    hard.append(identity)
                    if len(hard) == 5:
                        break
            if not hard:
                raise ValueError("No negative gallery with independent evidence")
            for i in range(impostors_per_genuine):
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
    """Seal supplied trials (including imported Model 1-shaped trial rows)."""
    manifest = dict(cache=cache.fingerprint(), split=split, protocol=protocol,
                    identities=sorted(identities), trials=trials)
    manifest["fingerprint"] = _digest(manifest)
    validate_protocol(cache, manifest, identities, split=split)
    return manifest


def validate_protocol(cache, manifest, identities, *, split):
    """Validate against independently supplied membership for the named split."""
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
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_protocol(cache, manifest, identities, split=split)
    return manifest


def write_protocol(path, manifest):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, separators=(",", ":"))


def b0_centroid_cosine(enrollment, probe):
    a, b = enrollment.mean(axis=-2), probe.mean(axis=-2)
    norms = np.maximum(np.linalg.norm(a, axis=-1), 1e-8) * np.maximum(np.linalg.norm(b, axis=-1), 1e-8)
    return (a * b).sum(axis=-1) / norms


def validation_far_threshold(scores, labels, *, split, target_far=0.001):
    """Choose the lowest threshold respecting FAR under the >= decision rule."""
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
    return np.asarray(scores, dtype=np.float64) >= threshold
