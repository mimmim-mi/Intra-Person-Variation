"""Kiểm thử chia danh tính, lấy mẫu trial cân bằng, chặn rò rỉ danh tính và round-trip NPZ (pipeline M2-Learned cũ)."""
import numpy as np
import pytest

from common.dataset import Embeddings, EpisodeDataset, make_trials, split_identities, validate_split


def test_identity_disjoint_split(data, split):
    assert split_identities(data, 42) == split
    assert not set(split['train']) & set(split['validation'])
    assert not set(split['train']) & set(split['test'])
    assert not set(split['validation']) & set(split['test'])
    bad = {k: list(v) for k, v in split.items()}
    bad['test'].append(split['train'][0])
    with pytest.raises(ValueError):
        validate_split(data, bad)


@pytest.mark.parametrize('semi_hard', [False, True])
def test_sampling_positive_exclusion_and_balance(data, split, semi_hard):
    trials = make_trials(data, split['train'], [1, 2, 3, 5, 10], 8, semi_hard=semi_hard)
    assert trials == make_trials(data, split['train'], [1, 2, 3, 5, 10], 8, semi_hard=semi_hard)
    dataset = EpisodeDataset(data, trials, split['train'])
    assert len(dataset) == 40
    for t in trials:
        assert t['probe'] not in t['enrollment']
    for n in [1, 2, 3, 5, 10]:
        assert sum(t['label'] for t in trials if t['n'] == n) == 4


def test_reject_invalid_embeddings(data):
    with pytest.raises(ValueError):
        Embeddings(data.x * 2, data.identities, data.samples)


def test_trial_leakage_rejected(data, split):
    trials = make_trials(data, split['train'], [2], 8)
    with pytest.raises(ValueError):
        EpisodeDataset(data, trials, split['test'])


def test_npz_roundtrip(data, tmp_path):
    path = tmp_path / 'data.npz'
    np.savez(path, embeddings=data.x, identity_ids=data.identities, sample_ids=data.samples, synthetic=True)
    loaded = Embeddings.load(path)
    assert loaded.fingerprint() == data.fingerprint() and loaded.synthetic
