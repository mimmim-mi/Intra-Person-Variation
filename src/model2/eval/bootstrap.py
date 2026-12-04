"""Paired percentile intervals with whole probe identities as the resampling unit."""

import numpy as np


def auc_stat(labels, scores):
    """Precompute tie groups for bootstrap-weighted ROC-AUC."""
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
    """Use shared trial weights for all terms inside the supplied statistic."""
    _, groups = np.unique(clusters, return_inverse=True)
    count = int(groups.max()) + 1 if len(groups) else 0
    estimate = statistic(np.ones(len(groups))) if count else np.nan
    estimates = []
    if count >= 2:
        rng = np.random.default_rng(seed)
        for _ in range(replicates):
            weights = np.bincount(rng.integers(count, size=count), minlength=count)[groups]
            value = statistic(weights)
            if np.isfinite(value):
                estimates.append(value)
    bounds = np.quantile(estimates, [.025, .975]).tolist() if estimates else [None, None]
    return dict(estimate=float(estimate) if np.isfinite(estimate) else None,
                ci95=bounds, clusters=count, valid_replicates=len(estimates))


def auc_difference(labels, first, second):
    a, b = auc_stat(labels, first), auc_stat(labels, second)
    return lambda weights: a(weights) - b(weights)


def gain_gap(labels, values):
    positive = np.asarray(labels) == 1
    values = np.asarray(values)

    def statistic(weights):
        p, n = weights[positive], weights[~positive]
        if not p.sum() or not n.sum():
            return np.nan
        return np.average(values[positive], weights=p) - np.average(values[~positive], weights=n)

    return statistic
