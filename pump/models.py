"""CPU configurations and a serializable end-to-end predictor."""

import numpy as np

from . import LABELS
from .features import Features


def estimator(name, seed, threads, smoke, categorical):
    # Fixed budgets keep the evaluation fold completely out of model selection.
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=8 if smoke else 1100, learning_rate=0.055, depth=8,
            loss_function="MultiClass", l2_leaf_reg=4, random_seed=seed,
            thread_count=threads, cat_features=categorical, allow_writing_files=False,
            task_type="CPU", verbose=False,
        )
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=12 if smoke else 650, max_features="sqrt",
            min_samples_leaf=1, n_jobs=threads, random_state=seed,
        )
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=8 if smoke else 550, max_depth=7, learning_rate=0.05,
            min_child_weight=4, subsample=0.85, colsample_bytree=0.8, reg_lambda=3.0,
            objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
            device="cpu", n_jobs=threads, random_state=seed,
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=8 if smoke else 600, num_leaves=48, learning_rate=0.045,
            objective="multiclass", min_child_samples=20, colsample_bytree=0.8,
            subsample=0.85, subsample_freq=1, reg_lambda=2.0, deterministic=True,
            force_col_wise=True, n_jobs=threads, random_state=seed, verbosity=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def check_probabilities(p, n):
    if (p.shape != (n, len(LABELS)) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1)
            or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Invalid class probabilities")


class Predictor:
    classes = LABELS

    def __init__(self, name, seed, threads, smoke, neighbors, strategy):
        self.name = name
        self.seed = seed
        self.threads = threads
        self.smoke = smoke
        self.features = Features(name == "catboost", neighbors, strategy, seed)

    def fit(self, x, y):
        if not x.index.equals(y.index) or set(y) != set(range(len(LABELS))):
            raise ValueError("Misaligned IDs or missing training class")
        matrix = self.features.fit_transform(x, y)
        cat = matrix.select_dtypes(include="object").columns.tolist()
        self.model = estimator(self.name, self.seed, self.threads, self.smoke, cat)
        self.model.fit(matrix, y.to_numpy())
        if not np.array_equal(self.model.classes_, np.arange(len(LABELS))):
            raise ValueError("Unexpected class order")
        return self

    def predict_proba(self, x):
        matrix = self.features.transform(x)
        options = {"thread_count": self.threads} if self.name == "catboost" else {}
        p = np.asarray(self.model.predict_proba(matrix, **options), dtype=np.float64)
        check_probabilities(p, len(x))
        # Some libraries return float32. Remove only rounding drift before CSV/log loss.
        return p / p.sum(axis=1, keepdims=True)
