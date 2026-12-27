"""ID-safe loading and reproducible splits shared by all four learners."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from . import LABELS

TRAIN = "4910797b-ee55-40a7-8668-10efd5c1b960.csv"
LABEL_FILE = "0bf8bc6e-30d0-4c50-956a-603fc693d966.csv"
TEST = "702ddfc5-68cd-4d1d-a0de-f5f566f76d91.csv"
TEMPLATE = "SubmissionFormat.csv"
WARD = ["region", "lga", "ward"]


def read(path: Path):
    frame = pd.read_csv(path, index_col="id", keep_default_na=False, na_values=[""])
    if frame.empty or frame.index.hasnans or not frame.index.is_unique:
        raise ValueError(f"{path}: empty data, missing or duplicate IDs")
    return frame


def training_data(root):
    x, labels = read(root / TRAIN).sort_index(), read(root / LABEL_FILE)
    if list(labels.columns) != ["status_group"] or not x.index.equals(labels.index.sort_values()):
        raise ValueError("Training IDs or label schema do not match")
    if len(x.columns) != 39 or "status_group" in x or set(labels.status_group) != set(LABELS):
        raise ValueError("Unexpected predictor columns or status labels")
    y = pd.Series(pd.Categorical(labels.loc[x.index, "status_group"], categories=LABELS).codes,
                  index=x.index, name="target").astype(int)
    return x, y


def test_data(root, train):
    test, template = read(root / TEST), read(root / TEMPLATE)
    if (not test.columns.equals(train.columns) or len(test.index.intersection(train.index))
            or list(template.columns) != ["status_group"]
            or not template.index.sort_values().equals(test.index.sort_values())):
        raise ValueError("Invalid test IDs, feature schema or submission template")
    return test.loc[template.index]


def duplicate_groups(x):
    return x.groupby(list(x.columns), dropna=False, sort=False).ngroup()


def stratified_parts(x, y, seed, test_size):
    # Split representatives, then expand back to all IDs (including conflicting labels).
    groups = duplicate_groups(x)
    reps = groups.index[~groups.duplicated()]
    _, held = train_test_split(reps, stratify=y.loc[reps], random_state=seed, test_size=test_size)
    mask = groups.isin(groups.loc[held])
    return x.index[~mask], x.index[mask]


def folds(x, y, seed, n_splits, strategy):
    """Yield training IDs and validation IDs. Never use row offsets as IDs."""
    if strategy == "ward":
        areas = x.groupby(WARD, dropna=False).ngroup()
        for a, b in GroupKFold(n_splits).split(x, groups=areas):
            yield x.index[a], x.index[b]
    else:
        groups = duplicate_groups(x)
        reps = groups.index[~groups.duplicated()]
        splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        for _, b in splitter.split(reps, y.loc[reps]):
            held = groups.isin(groups.loc[reps[b]])
            yield x.index[~held], x.index[held]


def development(x, y, seed, smoke):
    dev, holdout = stratified_parts(x, y, seed, 0.20)
    if smoke and len(dev) > 2000:
        _, dev = stratified_parts(x.loc[dev], y.loc[dev], seed + 1, 2000)
    return dev, holdout


def submission(index, probabilities):
    result = pd.DataFrame({"status_group": np.asarray(LABELS)[probabilities.argmax(1)]}, index=index)
    if len(result) != 14850 or not result.index.is_unique or result.index.name != "id":
        raise ValueError("Invalid submission length or IDs")
    return result
