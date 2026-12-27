"""Reproduziert die Datenübersicht und vergleicht Aufteilungen ohne Modelltraining."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold, StratifiedKFold


ROOT = Path(__file__).resolve().parent
WARD = ["region", "lga", "ward"]
RADIUS_M = 6_371_008.8


def read(name):
    frame = pd.read_csv(ROOT / name, index_col="id", keep_default_na=False, na_values=[""])
    if not frame.index.is_unique or frame.index.hasnans:
        raise ValueError(f"{name} enthält doppelte oder fehlende IDs")
    return frame


def unit_vectors(frame):
    # Die Sehnenlänge auf der Einheitskugel liefert den Großkreisabstand.
    lat, lon = np.deg2rad(frame[["latitude", "longitude"]].to_numpy().T)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def coverage(reference, queries):
    known = pd.MultiIndex.from_frame(queries[WARD]).isin(pd.MultiIndex.from_frame(reference[WARD]))
    tree = cKDTree(unit_vectors(reference.loc[reference.longitude.ne(0)]))
    valid = queries.loc[queries.longitude.ne(0)]
    chord = tree.query(unit_vectors(valid))[0]
    return known, 2 * RADIUS_M * np.arcsin(chord / 2)


def report_coverage(name, parts):
    matches, distances = zip(*(coverage(a, b) for a, b in parts))
    known, meters = np.concatenate(matches), np.concatenate(distances)
    close = meters <= 1_000
    print(f"{name}: bekannte Wards {known.sum()}/{known.size} ({known.mean():.2%}), "
          f"Abstand Median {np.median(meters):.0f} m, "
          f"bis 1 km {close.sum()}/{close.size} ({close.mean():.2%})")


def compare_splits(train, target, test):
    report_coverage("Offizieller Test", [(train, test)])
    # Identische Merkmalszeilen verbleiben zusammen. Nur für die Schichtung
    # vertritt jeweils das erste Label die Gruppe, alle Zeilen bleiben enthalten.
    groups = train.groupby(list(train.columns), sort=False, dropna=False).ngroup()
    representatives = target.loc[~groups.duplicated()]
    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for _, indices in random_cv.split(representatives, representatives):
        held_out = groups.isin(groups.loc[representatives.index[indices]])
        folds.append((train.loc[~held_out], train.loc[held_out]))
    report_coverage("Geschichtet (5 Folds)", folds)
    for key in [WARD, ["region", "lga"]]:
        areas = train.groupby(key).ngroup()
        split = GroupKFold(n_splits=5).split(train, groups=areas)
        report_coverage(f"Gruppiert nach {key[-1]} (5 Folds)",
                        ((train.iloc[i], train.iloc[j]) for i, j in split))


def pair_statistics(train, target):
    valid = train.loc[train.longitude.ne(0)]
    vectors = unit_vectors(valid)
    tree = cKDTree(vectors)
    max_m = 1000
    chord = 2 * np.sin(max_m / (2 * RADIUS_M))
    left, right = tree.query_pairs(chord, output_type="ndarray").T
    distance = 2 * RADIUS_M * np.arcsin(np.linalg.norm(vectors[left] - vectors[right], axis=1) / 2)
    labels = target.loc[valid.index].to_numpy()
    same = labels[left] == labels[right]
    for low, high in [(0, 250), (250, 500), (500, 1000)]:
        chosen = same[(distance > low) & (distance <= high)]
        print(f"Gleicher Status bei ({low}, {high}] m: {chosen.sum()}/{chosen.size} ({chosen.mean():.2%})")
    sizes = pd.Series(labels).value_counts()
    total = len(valid)
    print(f"Gleicher Status über alle Paare mit GPS: {(sizes * (sizes - 1)).sum() / (total * (total - 1)):.2%}")

    # Vergleich mit zufällig vertauschten Labels innerhalb derselben Gruppe.
    # Exakter Erwartungswert ohne Zurücklegen, mit denselben Paargewichten.
    strata = valid.groupby(WARD + ["quantity", "waterpoint_type"]).ngroup().to_numpy()
    counts = pd.crosstab(strata, labels)
    n = counts.sum(axis=1)
    expected = (counts * (counts - 1)).sum(axis=1) / (n * (n - 1))
    near = (distance > 0) & (distance <= 250)
    matched = near & (strata[left] == strata[right]) & (valid.quantity.to_numpy()[left] != "dry")
    print(f"Gleicher Ward, gleiche Menge (ohne dry) und gleicher Typ bis 250 m: "
          f"{same[matched].sum()}/{matched.sum()} ({same[matched].mean():.2%}), "
          f"erwartet bei gruppeninterner Vertauschung {expected.loc[strata[left[matched]]].mean():.2%}")


def main():
    train = read("4910797b-ee55-40a7-8668-10efd5c1b960.csv")
    labels = read("0bf8bc6e-30d0-4c50-956a-603fc693d966.csv")
    test = read("702ddfc5-68cd-4d1d-a0de-f5f566f76d91.csv")
    template = read("SubmissionFormat.csv")
    if not train.columns.equals(test.columns) or len(train.index.intersection(test.index)):
        raise ValueError("Merkmalsschema oder Trennung von Training und Test fehlerhaft")
    if not train.index.sort_values().equals(labels.index.sort_values()):
        raise ValueError("Trainings- und Label-IDs stimmen nicht überein")
    if not test.index.equals(template.index) or list(template.columns) != ["status_group"]:
        raise ValueError("Test und Abgabevorlage passen nicht zusammen")
    target = labels.loc[train.index, "status_group"]
    if target.isna().any() or set(target) != {"functional", "functional needs repair", "non functional"}:
        raise ValueError("Fehlende oder unerwartete Labels")
    print(f"Training {train.shape}, Test {test.shape}. ID- und Schemaprüfungen bestanden.")
    print(pd.concat([target.value_counts(), target.value_counts(normalize=True)], axis=1))
    print(pd.crosstab(train.quantity, target, margins=True))
    print(pd.DataFrame({
        "Werte": train.nunique(), "Leer": train.isna().sum(),
        "Leer_Test": test.isna().sum(),
        "Test_unbekannt": {c: (~test[c].isin(train[c])).sum() for c in train},
    }).to_string())
    combined = pd.concat([train, test])
    print("Konstant:", combined.columns[combined.nunique(dropna=False).eq(1)].tolist())
    print("quantity = quantity_group:", combined.quantity.equals(combined.quantity_group))
    payment = combined[["payment", "payment_type"]].drop_duplicates()
    print("Eindeutige Zuordnung payment <-> payment_type:", payment.nunique().eq(len(payment)).all())
    for name, frame in [("Training", train), ("Test", test)]:
        print(name, "Numerische Nullen:", frame.select_dtypes("number").eq(0).sum().to_dict())
        print("Breitengrade bei Länge 0:", frame.loc[frame.longitude.eq(0), "latitude"].unique())
        years = pd.to_datetime(frame.date_recorded).dt.year
        print("Erfassungsjahre:", years.value_counts().sort_index().to_dict())
        print("Baujahr nach Erfassung:", frame.construction_year.gt(years).sum())
    print("Mehrfach vorkommende Trainingszeilen ohne ID:", train.duplicated(keep=False).sum())
    print("Testzeilen mit identischen Merkmalen im Training:", len(test.merge(train.drop_duplicates())))
    print("Ward-Namen in mehreren LGAs:", train.groupby("ward").lga.nunique().gt(1).sum())
    compare_splits(train, target, test)
    pair_statistics(train, target)


if __name__ == "__main__":
    main()
