"""Check a whole pipeline for evaluation shortcuts.

Describe what the pipeline did, as record indices, and get one finding per
shortcut. Anything not described is reported as not checked, never as passing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .leakage import LeakageError, check_split
from .splits import Split

FLAGGED, PASSED, NOT_CHECKED = "FLAGGED", "passed", "not checked"


@dataclass(frozen=True)
class Finding:
    check: str
    status: str
    detail: str


class Audit(list):
    """A list of :class:`Finding`."""

    @property
    def flagged(self) -> list[str]:
        return [f.check for f in self if f.status == FLAGGED]

    @property
    def not_checked(self) -> list[str]:
        return [f.check for f in self if f.status == NOT_CHECKED]

    def summary(self) -> str:
        return "\n".join(f"{f.status:<11} {f.check}: {f.detail}" for f in self)

    def raise_if_flagged(self) -> None:
        if self.flagged:
            raise LeakageError(self.summary())


def _used_held_out(name: str, indices, split: Split, parts: tuple[str, ...]) -> Finding:
    if indices is None:
        return Finding(name, NOT_CHECKED, "indices not given")
    counts = {p: int(np.isin(getattr(split, p), indices).sum()) for p in parts}
    seen = ", ".join(f"{n} {p} records" for p, n in counts.items() if n)
    if seen:
        return Finding(name, FLAGGED, f"used {seen}")
    return Finding(name, PASSED, f"no {' or '.join(parts)} records used")


def audit(
    split: Split,
    *,
    groups=None,
    content=None,
    fits: dict | None = None,
    selection=None,
    thresholds=None,
) -> Audit:
    """Flag each shortcut in a pipeline.

    Parameters
    ----------
    split
        The train/val/test split that was used.
    groups, content
        Per-record subject ids and content hashes, over the full dataset.
    fits
        ``{step name: indices it was fitted on}``, for every preprocessing step
        (scaler, feature selection, resampling, ...). These must be train only.
    selection
        Indices used to choose the model, hyperparameters or stopping epoch.
    thresholds
        Indices used to tune decision thresholds.
    """
    report = check_split(split, groups=groups, content=content)
    out = Audit()

    shared = {k: n for k, n in report.index_overlap.items() if n}
    out.append(
        Finding("record in two partitions", FLAGGED, str(shared))
        if shared
        else Finding("record in two partitions", PASSED, "partitions are disjoint")
    )
    for name, table in (
        ("group split across partitions", report.group_overlap),
        ("duplicate content across partitions", report.content_overlap),
    ):
        if table is None:
            out.append(Finding(name, NOT_CHECKED, "not given"))
            continue
        bad = [
            f"{pair}: {v['records']} records ({v['fraction']:.1%})"
            for pair, v in table.items()
            if v["records"]
        ]
        out.append(Finding(name, FLAGGED, "; ".join(bad)) if bad else Finding(name, PASSED, "none shared"))

    if not fits:
        out.append(Finding("preprocessing fit on held-out data", NOT_CHECKED, "no fits given"))
    for step, indices in (fits or {}).items():
        out.append(_used_held_out(f"{step} fit on held-out data", indices, split, ("val", "test")))
    out.append(_used_held_out("model selection on test", selection, split, ("test",)))
    out.append(_used_held_out("thresholds tuned on test", thresholds, split, ("test",)))
    return out
