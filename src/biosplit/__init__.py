"""Data splits and leakage checks for biosignal machine-learning evaluation."""

from .audit import Audit, Finding, audit
from .leakage import (
    LeakageError,
    LeakageReport,
    check_fit,
    check_split,
    contaminated_mask,
    content_hashes,
)
from .splits import Split, fold_split, group_split, matched_leak, matched_purge, record_split

__version__ = "0.2.0"

__all__ = [
    "Audit",
    "Finding",
    "LeakageError",
    "LeakageReport",
    "Split",
    "audit",
    "check_fit",
    "check_split",
    "contaminated_mask",
    "content_hashes",
    "fold_split",
    "group_split",
    "matched_leak",
    "matched_purge",
    "record_split",
]
