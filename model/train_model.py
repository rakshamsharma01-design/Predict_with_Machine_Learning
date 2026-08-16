"""
train_model.py

Retrains the Random Forest churn model from the gold dataset and saves:
  - churn_model.pkl        (trained model)
  - feature_columns.json   (exact column order the model expects at inference time)

Run this whenever the model needs retraining (see docs/MAINTENANCE_PLAN.md).
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(THIS_DIR, "..", "data", "customer_churn_gold.csv")
MODEL_PATH = os.path.join(THIS_DIR, "churn_model.pkl")
FEATURES_PATH = os.path.join(THIS_DIR, "feature_columns.json")

RAW_FEATURES = [
    "SeniorCitizen",
    "tenure_robust",
    "MonthlyCharges_robust",
    "TotalCharges_robust",
    "InternetService_ordinal",
    "avg_monthly_spend",
    "contract_length_months",
    "num_addon_services",
    "Contract",
    "PaymentMethod",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the gold dataset into the exact feature matrix the model expects."""
    X = df[RAW_FEATURES].copy()
    X = pd.get_dummies(X, columns=["Contract", "PaymentMethod"], drop_first=True)
    return X


def main():
    df = pd.read_csv(DATA_PATH)

    X = build_features(df)
    y = (df["Churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Train accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")

    # Save model
    joblib.dump(model, MODEL_PATH)

    # Save exact column order — the API must build inference rows in this order
    with open(FEATURES_PATH, "w") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved feature columns to {FEATURES_PATH}")


if __name__ == "__main__":
    main()
