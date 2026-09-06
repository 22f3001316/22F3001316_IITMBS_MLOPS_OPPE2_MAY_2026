import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("data/data.csv")

print("Original shape:", df.shape)

df["gender"] = pd.factorize(df["gender"])[0]
df["target"] = pd.factorize(df["target"])[0]

df = df.dropna().copy()

print("Cleaned shape:", df.shape)

X = df.drop(["target", "sno"], axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

params = {
    "C": np.logspace(-4, 4, 20),
    "solver": ["liblinear"]
}

model = RandomizedSearchCV(
    LogisticRegression(max_iter=1000),
    param_distributions=params,
    cv=5,
    n_iter=20,
    random_state=42,
    verbose=1
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

print("\n========== RESULTS ==========")
print("Best parameters:", model.best_params_)
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("\nClassification report:")
print(classification_report(y_test, pred))
print("Confusion matrix:")
print(confusion_matrix(y_test, pred))

os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.pkl")

print("\nModel saved: artifacts/model.pkl")
print("Features:", list(X.columns))
