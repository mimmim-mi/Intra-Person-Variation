"""Fixture pytest dùng chung cho các test M2-Learned: dữ liệu tổng hợp, split và bộ tiền xử lý."""
import numpy as np
import pytest
import torch

from common.dataset import Embeddings, split_identities
from common.utils import seed_all
from model2_learned.projection import Preprocessor


@pytest.fixture
def data():
    seed_all(13)
    torch.set_num_threads(1)
    rng = np.random.default_rng(13)
    centers = rng.normal(size=(12, 512))
    x = np.repeat(centers, 12, axis=0) + rng.normal(size=(144, 512)) * .8
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return Embeddings(x, np.repeat(np.arange(12), 12), np.arange(144), True)


@pytest.fixture
def split(data):
    return split_identities(data, 42)


@pytest.fixture
def pre(data, split):
    return Preprocessor().fit(data, split)
