"""CV / SS / DD split protocol.

- CV: random stratified split within a dataset (inflated baseline).
- SS: device-disjoint split within a dataset (leave-devices-out).
- DD: cross-dataset (train on source, test on target) — handled by the
  runner by passing two datasets; no split needed here.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold


def cv_splits(y, n_splits=5, seed=0):
    """Return list of (train_idx, test_idx) stratified by category."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]


def device_splits(devices, n_splits=5, seed=0):
    """Leave-devices-out: split the SET of devices into n folds."""
    rng = np.random.RandomState(seed)
    uniq = sorted(set(devices))
    rng.shuffle(uniq)
    splits = []
    for fold in np.array_split(uniq, n_splits):
        te = np.isin(devices, fold)
        splits.append((~te, te))
    return splits
