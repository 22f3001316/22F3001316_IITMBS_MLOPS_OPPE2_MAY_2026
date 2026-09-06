import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

DATA_PATH = "data/data.csv"
MODEL_PATH = "artifacts/model.pkl"
OUTPUT_DIR = "artifacts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

# Same encoding used during training
df["gender"] = pd.factorize(df["gender"])[0]
df["target"] = pd.factorize(df["target"])[0]

df = df.dropna().copy()

X = df.drop(["target", "sno"], axis=1)

# Load trained model
model = joblib.load(MODEL_PATH)

# RandomizedSearchCV -> best estimator
estimator = model.best_estimator_

# SHAP LinearExplainer for Logistic Regression
explainer = shap.LinearExplainer(estimator, X)

shap_values = explainer(X)

# Mean absolute SHAP importance
importance = np.abs(shap_values.values).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": X.columns,
    "mean_abs_shap": importance
}).sort_values("mean_abs_shap", ascending=False)

importance_df.to_csv(
    f"{OUTPUT_DIR}/shap_feature_importance.csv",
    index=False
)

print("\n========== SHAP FEATURE IMPORTANCE ==========")
print(importance_df.to_string(index=False))

print("\n========== LEAST IMPACTFUL FACTORS ==========")
least = importance_df.tail(5).sort_values("mean_abs_shap")

for _, row in least.iterrows():
    print(
        f"{row['feature']}: mean absolute SHAP = "
        f"{row['mean_abs_shap']:.6f}"
    )

# SHAP summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X,
    show=False
)
plt.tight_layout()
plt.savefig(
    f"{OUTPUT_DIR}/shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP plot saved: artifacts/shap_summary.png")
print("SHAP table saved: artifacts/shap_feature_importance.csv")
