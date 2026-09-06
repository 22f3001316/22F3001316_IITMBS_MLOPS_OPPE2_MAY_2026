import json
import os
import joblib
import pandas as pd

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
    demographic_parity_difference,
    equalized_odds_difference,
)
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/data.csv"
MODEL_PATH = "artifacts/model.pkl"

os.makedirs("artifacts", exist_ok=True)

df = pd.read_csv(DATA_PATH)

df["gender"] = pd.factorize(df["gender"])[0]
df["target"] = pd.factorize(df["target"])[0]

df = df.dropna().copy()

X = df.drop(["target", "sno"], axis=1)
y = df["target"]

# Same held-out test split used by training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = joblib.load(MODEL_PATH)
estimator = model.best_estimator_

y_pred = estimator.predict(X_test)

# Sensitive attribute from the held-out test set
age_groups = pd.cut(
    X_test["age"],
    bins=[0, 39, 59, 120],
    labels=["<40", "40-59", "60+"],
    include_lowest=True
)

metrics = {
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "true_positive_rate": true_positive_rate,
    "false_positive_rate": false_positive_rate,
}

metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups,
)

dp_difference = demographic_parity_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups,
)

eo_difference = equalized_odds_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=age_groups,
)

print("\n========== FAIRNESS BY AGE GROUP ==========")
print(metric_frame.by_group)

print("\n========== OVERALL TEST METRICS ==========")
print(metric_frame.overall)

print("\n========== FAIRNESS DIFFERENCES ==========")
print("Demographic parity difference:", round(dp_difference, 4))
print("Equalized odds difference:", round(eo_difference, 4))

report = {
    "sensitive_attribute": "age",
    "evaluation_split": "held-out test set",
    "age_groups": ["<40", "40-59", "60+"],
    "metrics_by_group": {
        str(group): {
            metric: float(value)
            for metric, value in row.items()
        }
        for group, row in metric_frame.by_group.iterrows()
    },
    "overall_metrics": {
        metric: float(value)
        for metric, value in metric_frame.overall.items()
    },
    "demographic_parity_difference": float(dp_difference),
    "equalized_odds_difference": float(eo_difference),
}

with open("artifacts/fairness_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nFairness report saved: artifacts/fairness_report.json")
