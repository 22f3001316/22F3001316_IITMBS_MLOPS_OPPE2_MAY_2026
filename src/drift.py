import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency

TRAIN = "data/data.csv"
PRED = "artifacts/random_100.csv"

FEATURES = [
    "age", "gender", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

CATEGORICAL = {
    "gender", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"
}

train = pd.read_csv(TRAIN)
pred = pd.read_csv(PRED)

# Match the preprocessing used for model training.
train["gender"] = pd.factorize(train["gender"])[0]

train = train[FEATURES].dropna()
pred = pred[FEATURES].dropna()

results = []

for feature in FEATURES:
    a = train[feature]
    b = pred[feature]

    if feature in CATEGORICAL:
        categories = sorted(set(a.unique()) | set(b.unique()))

        train_counts = a.value_counts().reindex(categories, fill_value=0)
        pred_counts = b.value_counts().reindex(categories, fill_value=0)

        # Compare distributions using total variation distance.
        train_dist = train_counts / train_counts.sum()
        pred_dist = pred_counts / pred_counts.sum()
        tv_distance = 0.5 * np.abs(train_dist - pred_dist).sum()

        drift = tv_distance > 0.20

        results.append({
            "feature": feature,
            "test": "distribution_difference",
            "statistic": float(tv_distance),
            "p_value": None,
            "drift_detected": bool(drift),
        })

    else:
        stat, p_value = ks_2samp(a, b)
        drift = p_value < 0.05

        results.append({
            "feature": feature,
            "test": "KS_test",
            "statistic": float(stat),
            "p_value": float(p_value),
            "drift_detected": bool(drift),
        })

summary = {
    "training_rows": len(train),
    "prediction_rows": len(pred),
    "features_checked": len(FEATURES),
    "drift_threshold": {
        "KS_numeric_p_value": 0.05,
        "categorical_TV_distance": 0.20,
    },
    "drifted_features": [
        r["feature"] for r in results if r["drift_detected"]
    ],
    "num_drifted_features": sum(r["drift_detected"] for r in results),
    "results": results,
}

with open("artifacts/drift_report.json", "w") as f:
    json.dump(summary, f, indent=2)

report = []
report.append("# Input Drift Report\n")
report.append("## Dataset comparison\n")
report.append(f"- Training rows: **{len(train)}**")
report.append(f"- Generated prediction rows: **{len(pred)}**")
report.append(f"- Features checked: **{len(FEATURES)}**")
report.append("")
report.append("## Detection thresholds\n")
report.append("- Numeric features: KS test, drift when p-value < 0.05")
report.append("- Categorical/integer features: total variation distance, drift when > 0.20")
report.append("")
report.append("## Results\n")
report.append("")
report.append("| Feature | Test | Statistic | p-value | Drift |")
report.append("|---|---|---:|---:|---|")

for r in results:
    p = "-" if r["p_value"] is None else f"{r['p_value']:.4f}"
    report.append(
        f"| {r['feature']} | {r['test']} | "
        f"{r['statistic']:.4f} | {p} | "
        f"{'YES' if r['drift_detected'] else 'NO'} |"
    )

report.append("")
report.append("## Summary\n")
report.append(
    f"**{summary['num_drifted_features']} of {len(FEATURES)} features "
    f"were flagged for input drift.**"
)

if summary["num_drifted_features"] == 0:
    report.append(
        "The generated prediction inputs are statistically consistent "
        "with the training-data distributions under the selected thresholds."
    )
else:
    report.append(
        "The flagged features should be investigated before treating the "
        "prediction workload as representative of production traffic."
    )

with open("artifacts/drift_report.md", "w") as f:
    f.write("\n".join(report))

print("Drift analysis completed.")
print(f"Training rows: {len(train)}")
print(f"Prediction rows: {len(pred)}")
print(f"Features checked: {len(FEATURES)}")
print(f"Drifted features: {summary['drifted_features']}")
print("Saved: artifacts/drift_report.json")
print("Saved: artifacts/drift_report.md")
