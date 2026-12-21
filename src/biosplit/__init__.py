"""Data splits and leakage checks for biosignal machine-learning evaluation."""

from .leakage import (
    LeakageError,
    LeakageReport,
    check_fit,
    check_split,
    contaminated_mask,
    content_hashes,
)
from .splits import Split, fold_split, group_split, matched_purge, record_split

__version__ = "0.1.0"

__all__ = [
    "LeakageError",
    "LeakageReport",
    "Split",
    "check_fit",
    "check_split",
    "contaminated_mask",
    "content_hashes",
    "fold_split",
    "group_split",
    "matched_purge",
    "record_split",
]
