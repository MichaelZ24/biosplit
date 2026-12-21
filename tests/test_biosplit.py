import numpy as np
import pytest

import biosplit as bs

GROUPS = np.random.default_rng(0).integers(0, 600, size=1000)


def covers_all(split, n):
    return np.array_equal(np.sort(np.concatenate([split.train, split.val, split.test])), np.arange(n))


def test_record_split_partitions_and_leaks_groups():
    s = bs.record_split(1000, seed=1)
    assert covers_all(s, 1000)
    assert s.sizes() == {"train": 800, "val": 100, "test": 100}
    assert not bs.check_split(s, groups=GROUPS).ok
    assert bs.check_split(s).ok  # no index overlap


def test_group_split_keeps_groups_apart():
    s = bs.group_split(GROUPS, seed=1)
    assert covers_all(s, 1000)
    bs.check_split(s, groups=GROUPS).raise_if_leaky()
    assert abs(len(s.train) - 800) <= 10 and abs(len(s.test) - 100) <= 10
    assert not bs.contaminated_mask(s, GROUPS).any()


def test_seeds_are_reproducible_and_distinct():
    assert bs.group_split(GROUPS, seed=3).fingerprint() == bs.group_split(GROUPS, seed=3).fingerprint()
    assert bs.group_split(GROUPS, seed=3).fingerprint() != bs.group_split(GROUPS, seed=4).fingerprint()


def test_fold_split():
    folds = np.repeat(np.arange(1, 11), 10)
    s = bs.fold_split(folds, test_fold=10, val_fold=9)
    assert s.sizes() == {"train": 80, "val": 10, "test": 10}
    assert set(folds[s.test]) == {10}
    with pytest.raises(ValueError):
        bs.fold_split(folds, 10, 10)


def test_matched_purge():
    base = bs.record_split(1000, seed=2)
    control, purged = bs.matched_purge(base, GROUPS, seed=2)
    assert np.array_equal(control.test, purged.test) and np.array_equal(control.test, base.test)
    assert control.sizes() == purged.sizes()
    assert bs.contaminated_mask(control, GROUPS).sum() >= bs.contaminated_mask(base, GROUPS).sum()
    assert not bs.contaminated_mask(purged, GROUPS).any()
    assert bs.check_split(purged, groups=GROUPS).group_overlap["train/test"]["records"] == 0


def test_duplicates_and_fit_audit():
    X = np.arange(40).reshape(20, 2)
    X[19] = X[0]
    s = bs.Split(np.arange(16), np.arange(16, 18), np.arange(18, 20))
    report = bs.check_split(s, content=bs.content_hashes(X))
    assert report.content_overlap["train/test"]["records"] == 1
    assert bs.check_fit(s.train, s) == {"val": 0, "test": 0}
    assert bs.check_fit(np.arange(20), s) == {"val": 2, "test": 2}


def test_matched_leak():
    GROUPS = np.repeat(np.arange(20), 50)  # many records per group, as with beats or epochs
    control, purged = bs.matched_leak(GROUPS, seed=0)
    assert np.array_equal(control.test, purged.test) and np.array_equal(control.val, purged.val)
    assert len(control.train) == len(purged.train)
    assert not bs.contaminated_mask(purged, GROUPS).any()
    assert bs.contaminated_mask(control, GROUPS).all()
    bs.check_split(purged, groups=GROUPS).raise_if_leaky()
    assert bs.check_split(control).ok  # still no shared records


def test_audit_flags_each_shortcut():
    s = bs.record_split(1000, seed=0)
    everything = np.arange(1000)
    bad = bs.audit(s, groups=GROUPS, fits={"scaler": everything}, selection=s.test, thresholds=s.test)
    assert bad.flagged == [
        "group split across partitions",
        "scaler fit on held-out data",
        "model selection on test",
        "thresholds tuned on test",
    ]
    with pytest.raises(bs.LeakageError):
        bad.raise_if_flagged()

    g = bs.group_split(GROUPS, seed=0)
    good = bs.audit(g, groups=GROUPS, fits={"scaler": g.train}, selection=g.val, thresholds=g.val)
    assert not good.flagged
    assert good.not_checked == ["duplicate content across partitions"]
    assert "fits given" in bs.audit(g).summary()
