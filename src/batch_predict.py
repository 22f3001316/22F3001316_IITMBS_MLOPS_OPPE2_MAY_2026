import time
import requests
import pandas as pd

API_URL = "http://34.47.175.35/predict"
INPUT_PATH = "artifacts/random_100.csv"
OUTPUT_PATH = "artifacts/predictions.csv"

df = pd.read_csv(INPUT_PATH)

feature_columns = [
    "age",
    "gender",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

results = []

for _, row in df.iterrows():
    payload = {
        feature: row[feature].item() if hasattr(row[feature], "item") else row[feature]
        for feature in feature_columns
    }

    response = requests.post(API_URL, json=payload, timeout=30)
    response.raise_for_status()

    prediction = response.json()

    results.append({
        "sample_id": int(row["sample_id"]),
        **payload,
        "prediction": prediction["prediction"],
        "probability": prediction["probability"],
    })

    print(
        f"sample_id={int(row['sample_id'])} "
        f"prediction={prediction['prediction']} "
        f"probability={prediction['probability']:.4f}"
    )

    time.sleep(0.05)

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_PATH, index=False)

print("\n========================================")
print(f"Completed predictions: {len(results_df)}")
print(f"Saved: {OUTPUT_PATH}")
print("========================================")
