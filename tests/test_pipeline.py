"""Run with python -m unittest discover -s tests -v (no cluster required)."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd

from pump import LABELS, MODELS
from pump.data import (TRAIN, TEMPLATE, development, duplicate_groups, folds, read,
                       submission, test_data, training_data)
from pump.experiment import P_COLS, compare, dump, scores
from pump.features import Features
from pump.models import Predictor, check_probabilities


class ValidationTests(unittest.TestCase):
    def test_duplicates_and_areas_never_cross_folds(self):
        y = pd.Series(np.arange(120) % 3, index=np.arange(200, 320))
        x = pd.DataFrame({"region": "R", "lga": "L", "ward": y.index // 10,
                          "name": y.index // 2, "missing": np.nan}, index=y.index)
        groups = duplicate_groups(x)
        dev, held = development(x, y, 42, False)
        self.assertFalse(set(groups.loc[dev]) & set(groups.loc[held]))
        for strategy in ("stratified", "ward"):
            seen = []
            for fit, valid in folds(x, y, 42, 5, strategy):
                self.assertFalse(set(groups.loc[fit]) & set(groups.loc[valid]))
                if strategy == "ward":
                    self.assertFalse(set(x.ward.loc[fit]) & set(x.ward.loc[valid]))
                seen.extend(valid)
            self.assertEqual(sorted(seen), list(x.index))

    def test_probabilities_and_repair_label(self):
        for bad in ([0.1, 0.3, 0.7], [np.nan, 0, 0], [1.1, -0.1, 0], [1, 0]):
            with self.assertRaises(ValueError):
                check_probabilities(np.array([bad]), 1)
        m = scores([0, 1, 1, 2], np.eye(3)[[0, 0, 1, 2]])
        self.assertEqual(m["repair_recall"], 0.5)
        self.assertEqual(m["accuracy"], 0.75)

    def test_comparison_rejects_mixed_splits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, name in enumerate(MODELS):
                out = root / name
                out.mkdir()
                p = pd.DataFrame(np.eye(3), columns=P_COLS)
                p["target"] = [0, 1, 2]
                p["fold"] = [0, 1, int(i == 3)]
                p.to_csv(out / "oof.csv", index_label="id")
                dump(out / "metrics.json", dict(model=name, seconds=1,
                     config=dict(classes=list(LABELS), folds=2, smoke=True),
                     folds=[dict(accuracy=1)] * 2))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                compare(root)
            self.assertFalse((root / "comparison.csv").exists())


ROOT = Path(os.environ.get("PUMP_DATA", "."))


@unittest.skipUnless((ROOT / TRAIN).is_file(), "Local DrivenData CSVs required")
class LocalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = training_data(ROOT)
        cls.dev, cls.held = development(cls.x, cls.y, 42, True)

    def test_unseen_values_missing_coordinates_and_cross_fitting(self):
        x = self.x.loc[self.dev[:300]].copy()
        x["wpt_name"] = x.index.astype(str)
        x["longitude"] = 0.0
        features = Features(True, True, "stratified", 42)
        matrix = features.fit_transform(x, self.y.loc[x.index])
        self.assertTrue(matrix.wpt_name_count.eq(0).all())
        self.assertTrue(matrix.distance_1.eq(-1).all())
        changed = x.iloc[:5].copy()
        changed["ward"] = "previously unseen"
        result = features.transform(changed)
        self.assertTrue(result.ward_count.eq(0).all())
        self.assertTrue(np.allclose(result.ward_p1, (self.y.loc[x.index] == 1).mean()))

    def test_serialization_and_official_submission(self):
        test = test_data(ROOT, self.x)
        self.assertEqual(len(test), 14850)
        model = Predictor("random_forest", 42, 1, True, True, "stratified")
        model.fit(self.x.loc[self.dev], self.y.loc[self.dev])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            p = restored.predict_proba(test)
            np.testing.assert_allclose(p[:8], model.predict_proba(test.iloc[:8]))
            result = submission(test.index, p)
            self.assertTrue(result.index.equals(read(ROOT / TEMPLATE).index))
            self.assertTrue(set(result.status_group) <= set(LABELS))


if __name__ == "__main__":
    unittest.main()
