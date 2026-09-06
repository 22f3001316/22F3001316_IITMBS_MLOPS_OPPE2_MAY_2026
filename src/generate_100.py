import numpy as np
import pandas as pd

np.random.seed(42)

df = pd.read_csv("data/data.csv")
df = df.dropna().copy()

# Match the encoding used during training.
df["gender"] = pd.factorize(df["gender"])[0]

features = [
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

random_df = pd.DataFrame({
    feature: np.random.choice(df[feature].values, size=100, replace=True)
    for feature in features
})

random_df.insert(0, "sample_id", range(1, 101))

random_df.to_csv("artifacts/random_100.csv", index=False)

print("Generated:", len(random_df), "rows")
print("Saved: artifacts/random_100.csv")
print("\nFirst 5 rows:")
print(random_df.head())
print("\nData types:")
print(random_df.dtypes)
