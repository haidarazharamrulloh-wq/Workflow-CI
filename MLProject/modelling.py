# 1. Import library
import argparse
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 2. Argumen CLI (agar bisa menerima parameter dari MLproject)
parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=200)
parser.add_argument("--max_depth", type=int, default=20)
parser.add_argument("--min_samples_split", type=int, default=5)
args = parser.parse_args()

# 3. Muat dan pisah data
df = pd.read_csv("data_clean.csv")

train_df = df[df["split"] == "train"]
test_df = df[df["split"] == "test"]

drop_cols = ["Status", "split", "Interest_rate_spread", "Upfront_charges", "rate_of_interest"]
X_train = train_df.drop(columns=drop_cols)
y_train = train_df["Status"]
X_test = test_df.drop(columns=drop_cols)
y_test = test_df["Status"]

# 4. Training dan logging dalam run MLflow
with mlflow.start_run():
    mlflow.log_param("n_estimators", args.n_estimators)
    mlflow.log_param("max_depth", args.max_depth)
    mlflow.log_param("min_samples_split", args.min_samples_split)
    mlflow.log_param("class_weight", "balanced")

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # 5. Hitung & log metrik manual, log model, lalu print
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("precision", prec)
    mlflow.log_metric("recall", rec)
    mlflow.log_metric("f1_score", f1)

    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        input_example=X_test.head(),
    )

    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")