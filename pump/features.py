"""Feature engineering. Each reference set is built strictly inside a training fold."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import OneHotEncoder

from . import LABELS
from .data import folds

HIGH = ["funder", "installer", "wpt_name", "scheme_name", "subvillage", "ward", "lga",
        "local_ward", "local_village", "local_scheme"]
NUMERIC = ["amount_tsh", "gps_height", "longitude", "latitude", "population", "num_private",
           "construction_year"]
MISSING = "__missing__"


def prepare(x):
    """Only deterministic, single-row operations are allowed here."""
    raw = x.drop(columns=["recorded_by", "quantity_group", "payment_type"])
    date = pd.to_datetime(raw.date_recorded, format="%Y-%m-%d")
    num = raw[NUMERIC].astype(float).copy()
    year = num.construction_year
    valid = year.gt(0) & year.le(date.dt.year)
    num["age"] = (date.dt.year - year).where(valid, -1)
    num["year_unknown"] = ~valid
    num["survey_year"] = date.dt.year
    num["survey_month"] = date.dt.month
    num["survey_day"] = (date - pd.Timestamp("2000-01-01")).dt.days
    for name in ["amount_tsh", "population", "gps_height"]:
        num[name + "_zero"] = num[name].eq(0)
    gps = num.longitude.between(29, 41) & num.latitude.between(-12, -0.5)
    num["no_gps"] = ~gps
    num.loc[~gps, ["latitude", "longitude"]] = 0

    cat = raw.drop(columns=NUMERIC + ["date_recorded"]).copy()
    for c in cat:
        cat[c] = (cat[c].astype("string").fillna(MISSING).str.strip()
                  .str.lower().str.replace(r"\s+", " ", regex=True).astype(object))
    local = cat.region + "|" + cat.lga
    cat["local_ward"] = local + "|" + cat.ward
    cat["local_village"] = cat.local_ward + "|" + cat.subvillage
    cat["local_scheme"] = (local + "|" + cat.scheme_name).where(cat.scheme_name != MISSING, MISSING)
    num["name_length"] = cat.wpt_name.str.len()
    return num.fillna(-1).astype("float32"), cat


def sphere(frame):
    lat, lon = np.deg2rad(frame[["latitude", "longitude"]].to_numpy(dtype=float).T)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


class Reference:
    """Smoothed class rates and optional spatial context for *other* rows."""

    def __init__(self, num, cat, y, neighbors):
        self.prior = np.bincount(y, minlength=len(LABELS)) / len(y)
        self.tables = {}
        for c in HIGH:
            counts = pd.crosstab(cat[c], y).reindex(columns=range(len(LABELS)), fill_value=0)
            size = counts.sum(axis=1)
            rates = (counts + 10 * self.prior).div(size + 10, axis=0)
            self.tables[c] = size, rates

        self.tree = None
        if neighbors:
            valid = num.no_gps.eq(0)
            self.tree = cKDTree(sphere(num.loc[valid]))
            self.labels = np.eye(len(LABELS))[y.loc[valid].to_numpy()]

    def transform(self, num, cat):
        values = {}
        for c, (size, rates) in self.tables.items():
            values[c + "_count"] = np.log1p(cat[c].map(size).fillna(0))
            for j, prior in enumerate(self.prior):
                values[f"{c}_p{j}"] = cat[c].map(rates[j]).fillna(prior)

        if self.tree is not None:
            valid = num.no_gps.eq(0).to_numpy()
            k = min(50, self.tree.n)
            if k:
                chord, ids = self.tree.query(sphere(num.loc[valid]), k=list(range(1, k + 1)))
                distances = 2 * 6371008.8 * np.arcsin(np.clip(chord / 2, 0, 1))
            for limit in (5, 15, 50):
                n = min(k, limit)
                probs = np.tile(self.prior, (len(num), 1))
                distance = np.full(len(num), -1.0)
                if n:
                    probs[valid] = self.labels[ids[:, :n]].mean(axis=1)
                    distance[valid] = np.log1p(distances[:, n - 1])
                values[f"distance_{limit}"] = distance
                for j in range(len(LABELS)):
                    values[f"near_{limit}_p{j}"] = probs[:, j]
            nearest = np.full(len(num), -1.0)
            if k:
                nearest[valid] = np.log1p(distances[:, 0])
            values["distance_1"] = nearest
        return pd.DataFrame(values, index=num.index, dtype="float32")


class Features:
    def __init__(self, native, neighbors, strategy, seed):
        self.native = native
        self.neighbors = neighbors
        self.strategy = strategy
        self.seed = seed

    def fit_transform(self, x, y):
        num, cat = prepare(x)
        if not self.native:
            self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
            self.encoder.fit(cat.drop(columns=HIGH))

        # Inner cross-fitting: neither a row nor its duplicate supplies its own target.
        parts = []
        for fit, out in folds(x, y, self.seed, 4, self.strategy):
            ref = Reference(num.loc[fit], cat.loc[fit], y.loc[fit], self.neighbors)
            parts.append(ref.transform(num.loc[out], cat.loc[out]))
        context = pd.concat(parts, verify_integrity=True).loc[x.index]
        self.reference = Reference(num, cat, y, self.neighbors)
        return self.combine(num, cat, context)

    def combine(self, num, cat, context):
        if self.native:
            return pd.concat([num, context, cat], axis=1)
        encoded = self.encoder.transform(cat.drop(columns=HIGH))
        # Fixed, numeric column names also avoid illegal LightGBM feature names.
        return pd.DataFrame(np.column_stack([num, context, encoded]), index=num.index)

    def transform(self, x):
        num, cat = prepare(x)
        return self.combine(num, cat, self.reference.transform(num, cat))
