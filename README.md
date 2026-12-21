# biosplit

Data splits and leakage checks for biosignal machine-learning evaluation.
Depends only on NumPy. "biosplit" is a working name.

```bash
pip install "biosplit @ git+https://github.com/MichaelZ24/biosplit.git@v0.2.0"
```

```python
import biosplit as bs

split = bs.group_split(patient_ids, fractions=(0.8, 0.1, 0.1), seed=0)
bs.check_split(split, groups=patient_ids).raise_if_leaky()
```

| Function | What it does |
| --- | --- |
| `record_split` | random split over records, ignoring patients |
| `group_split` | random split keeping each patient in one partition |
| `fold_split` | split from predefined folds |
| `matched_purge` | same test set and train size, with and without group leakage |
| `matched_leak` | the same, for data with many records per patient (beats, epochs) |
| `audit` | checks a whole pipeline and flags each shortcut |
| `check_split` | shared records, groups and byte-identical content |
| `check_fit` | val/test records seen by a preprocessing or model fit |
| `contaminated_mask` | which eval records have their patient in train |

## Auditing a pipeline

```python
result = bs.audit(
    split,
    groups=patient_ids,
    fits={"scaler": scaler_indices, "feature selection": selection_indices},
    selection=val_indices,  # what chose the model
    thresholds=val_indices,  # what tuned the thresholds
)
print(result.summary())
result.raise_if_flagged()
```

`audit` works from the indices you report; it does not inspect your code.
Anything you leave out is listed as "not checked".

MIT license (placeholder until a final choice is made).
