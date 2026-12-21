"""Leakage checks on a :class:`~biosplit.splits.Split`."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

from .splits import PARTS, Split


class LeakageError(AssertionError):
    pass


@dataclass
class LeakageReport:
    """Counts of what each pair of partitions shares, keyed like ``"train/test"``.

    For group and content overlap, ``records`` counts records of the *second*
    partition in the pair that also have a counterpart in the first.
    """

    index_overlap: dict[str, int]
    group_overlap: dict[str, dict] | None = None
    content_overlap: dict[str, dict] | None = None

    @property
    def ok(self) -> bool:
        if any(self.index_overlap.values()):
            return False
        for table in (self.group_overlap, self.content_overlap):
            if table and any(v["records"] for v in table.values()):
                return False
        return True

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok}

    def summary(self) -> str:
        lines = [f"leakage check: {'OK' if self.ok else 'LEAKAGE FOUND'}"]
        for pair, n in self.index_overlap.items():
            lines.append(f"  {pair}: {n} shared records")
            for label, table in (("group", self.group_overlap), ("content", self.content_overlap)):
                if table:
                    v = table[pair]
                    lines.append(
                        f"    {label}: {v['keys']} shared, {v['records']} records affected "
                        f"({v['fraction']:.1%})"
                    )
        return "\n".join(lines)

    def raise_if_leaky(self) -> None:
        if not self.ok:
            raise LeakageError(self.summary())


def _overlap(keys: np.ndarray, first: np.ndarray, second: np.ndarray) -> dict:
    hit = np.isin(keys[second], keys[first])
    return {
        "keys": len(np.unique(keys[second][hit])),
        "records": int(hit.sum()),
        "fraction": float(hit.mean()) if len(hit) else 0.0,
    }


def content_hashes(X) -> np.ndarray:
    """One hash per row of ``X``, to find byte-identical records."""
    X = np.asarray(X)
    return np.array([hashlib.sha1(np.ascontiguousarray(row).tobytes()).hexdigest() for row in X])


def check_split(split: Split, groups=None, content=None) -> LeakageReport:
    """Check for shared records, shared groups and duplicated content.

    ``groups`` and ``content`` (see :func:`content_hashes`) have one entry per
    record in the full dataset.
    """
    pairs = list(combinations(PARTS, 2))
    index = {f"{a}/{b}": len(np.intersect1d(getattr(split, a), getattr(split, b))) for a, b in pairs}
    tables = []
    for keys in (groups, content):
        if keys is None:
            tables.append(None)
            continue
        keys = np.asarray(keys)
        tables.append({f"{a}/{b}": _overlap(keys, getattr(split, a), getattr(split, b)) for a, b in pairs})
    return LeakageReport(index, *tables)


def check_fit(fit_indices, split: Split) -> dict[str, int]:
    """How many val and test records a preprocessing or model ``fit`` saw."""
    fit_indices = np.asarray(fit_indices)
    return {part: int(np.isin(getattr(split, part), fit_indices).sum()) for part in ("val", "test")}


def contaminated_mask(split: Split, groups, part: str = "test") -> np.ndarray:
    """Boolean mask over ``split.<part>``: is that record's group also in train?"""
    groups = np.asarray(groups)
    return np.isin(groups[getattr(split, part)], groups[split.train])
