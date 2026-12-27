"""Cross-validation, comparable metrics and a separate, explicit final fit."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support

from . import LABELS, MODELS
from .data import LABEL_FILE, TRAIN, development, folds, submission, test_data, training_data
from .models import Predictor, check_probabilities

P_COLS = ["p_functional", "p_repair", "p_non_functional"]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def config(root, seed, strategy, neighbors, smoke):
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "lightgbm", "xgboost-cpu")
    return {
        "seed": seed, "strategy": strategy, "neighbors": neighbors, "smoke": smoke,
        "folds": 2 if smoke else 5, "classes": list(LABELS),
        "data": fingerprint([root / TRAIN, root / LABEL_FILE]),
        "source": fingerprint(sorted(Path(__file__).parent.glob("*.py"))),
        "versions": {p: version(p) for p in packages},
    }


def scores(y, probabilities):
    check_probabilities(probabilities, len(y))
    pred = probabilities.argmax(axis=1)
    ids = np.arange(len(LABELS))
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=ids, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=ids, average="macro", zero_division=0)),
        "repair_recall": float(recall[1]), "repair_precision": float(precision[1]),
        "log_loss": float(log_loss(y, probabilities, labels=ids)),
        "confusion_true_by_predicted": confusion_matrix(y, pred, labels=ids).tolist(),
        "per_class": {
            name: dict(precision=float(precision[i]), recall=float(recall[i]),
                       f1=float(f1[i]), support=int(support[i]))
            for i, name in enumerate(LABELS)
        },
    }


def predictor(name, cfg, threads):
    return Predictor(name, cfg["seed"], threads, cfg["smoke"], cfg["neighbors"], cfg["strategy"])


def train(name, args):
    started = perf_counter()
    cfg = config(args.data, args.seed, args.split, args.neighbors, args.smoke)
    x, y = training_data(args.data)
    dev, _ = development(x, y, args.seed, args.smoke)
    out = args.run / name
    out.mkdir(parents=True, exist_ok=False)
    results, parts = [], []
    splits = folds(x.loc[dev], y.loc[dev], args.seed, cfg["folds"], args.split)
    for i, (fit, valid) in enumerate(splits):
        print(f"{name} fold {i+1}/{cfg['folds']}: train={len(fit)}, valid={len(valid)}", flush=True)
        model = predictor(name, cfg, args.threads).fit(x.loc[fit], y.loc[fit])
        p = model.predict_proba(x.loc[valid])
        del model
        report = scores(y.loc[valid], p)
        print(f"{name} fold {i+1}: accuracy={report['accuracy']:.5f}", flush=True)
        results.append(report)
        part = pd.DataFrame(p, columns=P_COLS, index=valid)
        part["target"] = y.loc[valid]
        part["fold"] = i
        parts.append(part)
    oof = pd.concat(parts, verify_integrity=True).sort_index()
    if not oof.index.equals(dev.sort_values()):
        raise RuntimeError("Incomplete OOF predictions")
    overall = scores(oof.target, oof[P_COLS].to_numpy())
    oof.to_csv(out / "oof.csv")
    dump(out / "metrics.json", dict(model=name, config=cfg, threads=args.threads, overall=overall,
                                    folds=results, seconds=perf_counter() - started))
    print(f"{name} completed: {overall['accuracy']:.5f}", flush=True)


def compare(run):
    rows = []
    baseline = None
    for name in MODELS:
        folder = run / name
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        cfg = report["config"]
        oof = pd.read_csv(folder / "oof.csv", index_col="id", float_precision="round_trip").sort_index()
        ids = oof[["target", "fold"]]
        if (report["model"] != name or not ids.index.is_unique or ids.index.hasnans
                or set(ids.fold) != set(range(cfg["folds"])) or cfg["classes"] != list(LABELS)):
            raise ValueError(f"{name}: inconsistent run or IDs")
        if baseline is None:
            baseline, settings = ids, cfg
        elif settings != cfg or not baseline.equals(ids):
            raise ValueError(f"{name}: incompatible data, configuration, labels or folds")
        m = scores(oof.target, oof[P_COLS].to_numpy())
        row = {k: m[k] for k in ("accuracy", "macro_f1", "repair_recall", "repair_precision", "log_loss")}
        spread = np.std([f["accuracy"] for f in report["folds"]], ddof=1)
        rows.append(dict(model=name, **row, accuracy_sd=spread, seconds=report["seconds"]))
    table = pd.DataFrame(rows).sort_values(["accuracy", "log_loss"], ascending=[False, True])
    table.to_csv(run / "comparison.csv", index=False)
    if settings["smoke"]:
        print("SMOKE TEST ONLY - do not use for model selection")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    return table


def finalize(args):
    # The holdout is only scored here, never from the training array.
    report = json.loads((args.run / args.model / "metrics.json").read_text(encoding="utf-8"))
    cfg = report["config"]
    if cfg["smoke"] or cfg["strategy"] != "stratified" or report["model"] != args.model:
        raise ValueError("Finalization requires a full stratified run")
    if cfg != config(args.data, cfg["seed"], cfg["strategy"], cfg["neighbors"], False):
        raise ValueError("Source, package versions or data changed since evaluation")
    x, y = training_data(args.data)
    test = test_data(args.data, x)
    dev, held = development(x, y, cfg["seed"], False)
    out = args.run / "final"
    out.mkdir(exist_ok=False)
    model = predictor(args.model, cfg, args.threads).fit(x.loc[dev], y.loc[dev])
    holdout = scores(y.loc[held], model.predict_proba(x.loc[held]))
    dump(out / "holdout.json", dict(model=args.model, config=cfg, metrics=holdout))
    del model
    print(f"Holdout accuracy: {holdout['accuracy']:.5f}", flush=True)

    model = predictor(args.model, cfg, args.threads).fit(x, y)
    p = model.predict_proba(test)
    result = submission(test.index, p)
    joblib.dump(model, out / "predictor.joblib", compress=3)
    pd.DataFrame(p, index=test.index, columns=P_COLS).to_csv(out / "test_probabilities.csv")
    path = out / "submission.csv"
    result.to_csv(path)
    pd.testing.assert_frame_equal(pd.read_csv(path, index_col="id"), result)
    print(f"Verified {len(result)} predictions in {path}")
