"""Train the churn model, track every candidate in MLflow and save the best one."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = BASE_DIR / "best_pipeline.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"
TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
EXPERIMENT = "customer-churn"

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=2000),
        {"model__C": [0.1, 1.0, 10.0]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=42),
        {
            "model__n_estimators": [200],
            "model__max_depth": [10, 20],
            "model__min_samples_split": [2, 5],
        },
    ),
}


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    # New customers have a blank TotalCharges; it becomes NaN and is imputed later.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = df["Churn"].map({"Yes": 1, "No": 0})
    return df.drop(columns=["customerID", "Churn"]), y


def build_pipeline(model, features: pd.DataFrame) -> Pipeline:
    categorical = [c for c in features.columns if c not in NUMERIC]
    numeric_steps = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_steps, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    best = None
    for name, (model, grid) in CANDIDATES.items():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(
                build_pipeline(model, X), grid, scoring="roc_auc", cv=5, n_jobs=-1
            )
            search.fit(X_train, y_train)
            proba = search.predict_proba(X_test)[:, 1]
            pred = search.predict(X_test)
            metrics = {
                "cv_roc_auc": float(search.best_score_),
                "test_roc_auc": float(roc_auc_score(y_test, proba)),
                "test_accuracy": float(accuracy_score(y_test, pred)),
                "test_f1_churn": float(f1_score(y_test, pred)),
            }
            params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
            mlflow.log_params({"model_type": name, **params})
            mlflow.log_metrics(metrics)
            mlflow.log_text(classification_report(y_test, pred), "classification_report.txt")
            print(f"{name}: {metrics}")

            # The winner is chosen on cross-validation, so the test set stays unseen.
            if best is None or metrics["cv_roc_auc"] > best["metrics"]["cv_roc_auc"]:
                best = {
                    "name": name,
                    "params": params,
                    "metrics": metrics,
                    "model": search.best_estimator_,
                    "run_id": mlflow.active_run().info.run_id,
                }

    joblib.dump(best["model"], MODEL_PATH)
    summary = {"model": best["name"], "params": best["params"], **best["metrics"]}
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("selected", "true")
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")

    print(f"Saved {best['name']} to {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
