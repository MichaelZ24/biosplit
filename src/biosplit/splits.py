"""Split strategies. Every function returns a :class:`Split` of record indices."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

PARTS = ("train", "val", "test")


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    name: str = ""
    seed: int | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for part in PARTS:
            idx = np.sort(np.asarray(getattr(self, part), dtype=np.int64))
            object.__setattr__(self, part, idx)

    def sizes(self) -> dict[str, int]:
        return {part: len(getattr(self, part)) for part in PARTS}

    def fingerprint(self) -> str:
        """Short hash of the exact partition, for logging and caching."""
        h = hashlib.sha256()
        for part in PARTS:
            h.update(part.encode())
            h.update(getattr(self, part).tobytes())
        return h.hexdigest()[:16]


def _check_fractions(fractions) -> np.ndarray:
    f = np.asarray(fractions, dtype=float)
    if f.shape != (3,) or (f <= 0).any() or not np.isclose(f.sum(), 1.0):
        raise ValueError("fractions must be three positive numbers summing to 1")
    return f


def record_split(n_records: int, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> Split:
    """Random split over records, ignoring who they came from."""
    f = _check_fractions(fractions)
    order = np.random.default_rng(seed).permutation(n_records)
    a, b = np.round(np.cumsum(f)[:2] * n_records).astype(int)
    return Split(order[:a], order[a:b], order[b:], name="record", seed=seed)


def group_split(groups, fractions=(0.8, 0.1, 0.1), seed: int = 0) -> Split:
    """Random split that keeps each group (e.g. patient) in exactly one partition.

    Fractions are met in records, not groups, up to the size of one group.
    """
    f = _check_fractions(fractions)
    groups = np.asarray(groups)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(counts))
    # A group goes to the partition that contains the midpoint of its records.
    midpoint = np.cumsum(counts[order]) - counts[order] / 2
    bounds = np.cumsum(f)[:2] * len(groups)
    part_of_group = np.empty(len(counts), dtype=int)
    part_of_group[order] = np.searchsorted(bounds, midpoint)
    part = part_of_group[inverse.ravel()]
    idx = [np.flatnonzero(part == k) for k in range(3)]
    return Split(*idx, name="group", seed=seed)


def fold_split(folds, test_fold, val_fold, train_folds=None) -> Split:
    """Split from precomputed fold labels (e.g. PTB-XL ``strat_fold``)."""
    folds = np.asarray(folds)
    if test_fold == val_fold:
        raise ValueError("test_fold and val_fold must differ")
    if train_folds is None:
        train_folds = [k for k in np.unique(folds) if k not in (test_fold, val_fold)]
    if test_fold in train_folds or val_fold in train_folds:
        raise ValueError("train_folds must not contain the val or test fold")
    return Split(
        np.flatnonzero(np.isin(folds, train_folds)),
        np.flatnonzero(folds == val_fold),
        np.flatnonzero(folds == test_fold),
        name="fold",
        meta={"test_fold": int(test_fold), "val_fold": int(val_fold)},
    )


def matched_purge(split: Split, groups, seed: int = 0) -> tuple[Split, Split]:
    """Two versions of ``split`` that isolate the effect of group leakage into test.

    Returns ``(control, purged)``. Both keep the same test set. ``purged`` drops
    every train and val record whose group appears in test. ``control`` drops the
    same *number* of records at random from the non-leaking ones, so both have
    equal train and val sizes and ``control`` keeps all of the leakage.
    """
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    test_groups = np.unique(groups[split.test])
    control, purged, removed = {}, {}, {}
    for part in ("train", "val"):
        idx = getattr(split, part)
        leaking = np.isin(groups[idx], test_groups)
        n_leak = int(leaking.sum())
        clean = idx[~leaking]
        if n_leak > len(clean):
            raise ValueError(f"too much leakage in {part} to build a size-matched control")
        dropped = rng.choice(clean, size=n_leak, replace=False)
        control[part] = np.setdiff1d(idx, dropped)
        purged[part] = clean
        removed[part] = n_leak
    meta = {**split.meta, "n_removed": removed}
    return (
        Split(control["train"], control["val"], split.test, f"{split.name}_control", split.seed, meta),
        Split(purged["train"], purged["val"], split.test, f"{split.name}_purged", split.seed, meta),
    )


def matched_leak(groups, fractions=(0.7, 0.1, 0.2), seed: int = 0) -> tuple[Split, Split]:
    """Two splits that isolate group leakage when groups have many records each.

    For data such as beats or sleep epochs, where a record-level split puts every
    test group in train, :func:`matched_purge` cannot build a control. Here groups
    are first split as in :func:`group_split`; half of each test group's records
    become the test set and the other half a "pool". Returns ``(control, purged)``
    with the same test and val sets and equal train sizes: ``purged`` trains on
    train-group records only, ``control`` swaps a random subset of them for the pool.
    """
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    base = group_split(groups, fractions, seed)
    test, pool = [], []
    for group in np.unique(groups[base.test]):
        members = rng.permutation(base.test[groups[base.test] == group])
        half = (len(members) + 1) // 2
        test.append(members[:half])
        pool.append(members[half:])
    test, pool = np.concatenate(test), np.concatenate(pool)
    if len(pool) > len(base.train):
        raise ValueError("test groups are too large to build a size-matched control")
    kept = np.setdiff1d(base.train, rng.choice(base.train, size=len(pool), replace=False))
    meta = {"n_leaked": len(pool)}
    return (
        Split(np.concatenate([kept, pool]), base.val, test, "matched_control", seed, meta),
        Split(base.train, base.val, test, "matched_purged", seed, meta),
    )
