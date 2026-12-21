"""Train once, then evaluate the same classifier on two disjoint samples."""
import json
import os
import re
from io import StringIO
from pathlib import Path

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("EVIDENTLY_DO_NOT_TRACK", "1")

import pandas as pd
from catboost import CatBoostClassifier
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports"
SEED = 42


def load_data():
    raw = (ROOT / "data/credit-g.arff").read_text(encoding="utf-8")
    header, rows = raw.split("@data\n", 1)
    columns = re.findall(r"^@attribute '([^']+)'", header, re.MULTILINE)
    data = pd.read_csv(StringIO(rows), names=columns, quotechar="'")
    data["sex"] = data.pop("personal_status").str.split().str[0]
    data.rename(columns={"class": "risk"}, inplace=True)
    if (data.shape != (1000, 21) or data.isna().any().any()
            or set(data.sex) != {"male", "female"}
            or data.risk.value_counts().to_dict() != {"good": 700, "bad": 300}):
        raise ValueError("Unexpected credit-g data or schema")
    return data


def split_data(data):
    train, holdout = train_test_split(data, train_size=600, stratify=data.risk, random_state=SEED)
    reference, pool = train_test_split(holdout, train_size=160, stratify=holdout.risk, random_state=SEED)
    # Change prevalence by selecting real observations without relabelling them.
    current = pd.concat([
        pool[pool.risk == "bad"].sample(n=16, random_state=SEED),
        pool[pool.risk == "good"].sample(n=144, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)
    current["age"] += 5
    return train, reference, current


def score(frame):
    truth = frame.risk == "bad"
    prediction = frame.prediction == "bad"
    tn, fp, fn, tp = confusion_matrix(truth, prediction, labels=[False, True]).ravel().tolist()
    return {
        "n": len(frame), "bad": tp + fn, "mean_age": float(frame.age.mean()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision_score(truth, prediction, zero_division=0)),
        "recall": float(recall_score(truth, prediction, zero_division=0)),
        "f1": float(f1_score(truth, prediction, zero_division=0)),
        "fpr": fp / (fp + tn), "selection_rate": (tp + fp) / len(frame),
    }


def evaluate(frame):
    groups = {name: score(group) for name, group in frame.groupby("sex")}
    gaps = {metric: abs(groups["female"][metric] - groups["male"][metric])
            for metric in ("selection_rate", "recall", "fpr")}
    gaps["equalized_odds"] = max(gaps["recall"], gaps["fpr"])
    return {**score(frame), "groups": groups, "gaps": gaps}


def drift_report(reference, current):
    # Two pre-specified hypotheses: age (numeric) and observed risk (binary).
    columns = ["age", "risk"]
    report = Report(metrics=[DataDriftPreset(
        columns=columns, num_stattest="ks", cat_stattest="z", stattest_threshold=0.05
    )])
    mapping = ColumnMapping(target=None, prediction=None, numerical_features=["age"],
                            categorical_features=["risk"])
    report.run(reference_data=reference[columns], current_data=current[columns], column_mapping=mapping)
    report.save_html(str(RESULTS / "evidently.html"))
    table = next(metric["result"]["drift_by_columns"] for metric in report.as_dict()["metrics"]
                 if metric["metric"] == "DataDriftTable")
    return {column: {"test": entry["stattest_name"], "p_value": float(entry["drift_score"]),
                     "detected": bool(entry["drift_detected"])} for column, entry in table.items()}


def main():
    RESULTS.mkdir(exist_ok=True)
    train, reference, current = split_data(load_data())
    features = train.drop(columns=["risk", "sex"])
    model = CatBoostClassifier(iterations=200, depth=5, learning_rate=0.05, random_seed=SEED,
                               auto_class_weights="Balanced", thread_count=1,
                               verbose=False, allow_writing_files=False)
    model.fit(features, train.risk, cat_features=features.select_dtypes("object").columns.tolist())
    model.save_model(str(RESULTS / "model.cbm"))
    results = {"train": len(train), "features": len(features.columns)}
    print(f"CatBoost  |  train = {len(train)}  |  features = {len(features.columns)}")
    for name, frame in [("reference", reference), ("current", current)]:
        frame["prediction"] = model.predict(frame[features.columns])
        frame.to_csv(RESULTS / f"{name}.csv", index_label="source_index")
        metrics = evaluate(frame)
        results[name] = metrics
        print(f"{name:10}  n = {len(frame)}  bad = {metrics['bad']}  F1 = {metrics['f1']:.4f}")
        print("  Fairness gaps:", {k: round(v, 4) for k, v in metrics["gaps"].items()})
    results["drift"] = drift_report(reference, current)
    print("Evidently:", results["drift"])
    (RESULTS / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
