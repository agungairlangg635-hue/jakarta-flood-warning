import os
import json
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/flood_ml_dataset.csv")

df["tanggal"] = pd.to_datetime(df["tanggal"])
df["pintu_air_code"] = df["nama_pintu_air"].astype("category").cat.codes

features = [
    "lag1",
    "lag2",
    "lag3",
    "mean_3",
    "day",
    "month",
    "dayofweek",
    "pintu_air_code"
]

df = df.sort_values("tanggal")

split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

X_train = train_df[features]
y_train = train_df["banjir_hplus1"]

X_test = test_df[features]
y_test = test_df["banjir_hplus1"]

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    max_depth=12
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)
matrix = confusion_matrix(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nConfusion Matrix:")
print(matrix)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, "models/flood_model.pkl")

metrics = {
    "accuracy": accuracy,
    "classification_report": report,
    "confusion_matrix": matrix.tolist(),
    "features": features
}

with open("reports/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

feature_importance.to_csv("reports/feature_importance.csv", index=False)

print("\nModel saved to models/flood_model.pkl")
print("Metrics saved to reports/model_metrics.json")
print("Feature importance saved to reports/feature_importance.csv")