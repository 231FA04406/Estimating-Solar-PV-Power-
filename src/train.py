"""Train, compare, tune, register and locked-test the solar power model."""
from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.features import FeatureEngineer, RAW_FEATURES

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"

def load_split(version, part):
    return pd.read_csv(SPLITS / f"{version}_{part}.csv")

def build_pipeline(model, feature_set):
    # The deterministic feature transform is applied before fitted preprocessing.
    return Pipeline([
        ("features", FeatureEngineer(feature_set=feature_set)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

def metrics(y, pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("Solar-PV-Power-Prediction")

    train = pd.concat([load_split(v, "train") for v in ("v1", "v2")], ignore_index=True)
    val = pd.concat([load_split(v, "validation") for v in ("v1", "v2")], ignore_index=True)
    X_train, y_train = train[RAW_FEATURES], train["solar_output_kw"]
    X_val, y_val = val[RAW_FEATURES], val["solar_output_kw"]

    candidates = []
    # Compare alternative feature combinations and distinct algorithms.
    configs = [
        ("Ridge-basic", "basic", Ridge(alpha=1.0)),
        ("Ridge-extended", "extended", Ridge(alpha=1.0)),
        ("RandomForest", "extended", RandomForestRegressor(
            n_estimators=250, min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
        ("HistGradientBoosting", "extended", HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.06, max_leaf_nodes=15, random_state=42
        )),
    ]

    for name, feature_set, estimator in configs:
        with mlflow.start_run(run_name=name) as run:
            pipe = build_pipeline(estimator, feature_set)
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_val)
            score = metrics(y_val, pred)
            mlflow.log_param("data_versions", "V1+V2")
            mlflow.log_param("feature_set", feature_set)
            mlflow.log_param("algorithm", name)
            if hasattr(estimator, "get_params"):
                mlflow.log_params({f"model_{k}": v for k, v in estimator.get_params().items()
                                   if isinstance(v, (str, int, float, bool))})
            mlflow.log_metrics({f"validation_{k}": v for k, v in score.items()})
            candidates.append((score["rmse"], name, feature_set, pipe, run.info.run_id, score))

    # Tune Random Forest on validation RMSE; locked test is not touched for selection.
    best_rf = None
    for params in ParameterGrid({
        "n_estimators": [200, 350],
        "max_depth": [None, 12],
        "min_samples_leaf": [1, 2],
    }):
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1, **params)
        pipe = build_pipeline(estimator, "extended")
        pipe.fit(X_train, y_train)
        score = metrics(y_val, pipe.predict(X_val))
        with mlflow.start_run(run_name="RandomForest-tuning") as run:
            mlflow.log_params({"feature_set": "extended", **params})
            mlflow.log_metrics({f"validation_{k}": v for k, v in score.items()})
            mlflow.set_tag("data_versions", "V1+V2")
            candidates.append((score["rmse"], "RandomForest-tuned", "extended",
                               pipe, run.info.run_id, score))

    candidates.sort(key=lambda item: item[0])
    _, best_name, best_features, best_pipe, best_run_id, best_val = candidates[0]

    # Freeze the selected pipeline trained on train+validation, still without test data.
    train_val = pd.concat([train, val], ignore_index=True)
    final_pipe = build_pipeline(
        best_pipe.named_steps["model"], best_features
    )
    final_pipe.fit(train_val[RAW_FEATURES], train_val["solar_output_kw"])
    joblib.dump(final_pipe, MODEL_DIR / "final_pipeline.joblib")

    # Register the exact frozen model in MLflow.
    with mlflow.start_run(run_name="final-registered-model") as run:
        mlflow.log_param("selected_algorithm", best_name)
        mlflow.log_param("selected_feature_set", best_features)
        mlflow.log_param("selection_metric", "pooled validation RMSE")
        mlflow.log_metric("best_validation_rmse", best_val["rmse"])
        sample = X_train.head(5)
        signature = infer_signature(sample, final_pipe.predict(sample))
        mlflow.sklearn.log_model(
            final_pipe, artifact_path="model",
            registered_model_name="SolarPVPower",
            signature=signature,
            input_example=sample,
        )
        final_run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient()
    versions = client.search_model_versions("name='SolarPVPower'")
    version = max(int(v.version) for v in versions)
    (MODEL_DIR / "registry_version.txt").write_text(str(version))

    # Locked test evaluation happens only after model selection and freezing.
    rows = []
    baseline = build_pipeline(Ridge(alpha=1.0), "extended")
    baseline.fit(train_val[RAW_FEATURES], train_val["solar_output_kw"])
    for version_name in ("v1", "v2"):
        test = load_split(version_name, "test")
        for label, model in [("Selected", final_pipe), ("Ridge baseline", baseline)]:
            score = metrics(test["solar_output_kw"], model.predict(test[RAW_FEATURES]))
            rows.append({"dataset": version_name.upper(), "model": label, **score})
    pooled = pd.concat([load_split(v, "test") for v in ("v1", "v2")], ignore_index=True)
    for label, model in [("Selected", final_pipe), ("Ridge baseline", baseline)]:
        score = metrics(pooled["solar_output_kw"], model.predict(pooled[RAW_FEATURES]))
        rows.append({"dataset": "POOLED", "model": label, **score})

    results = pd.DataFrame(rows)
    results.to_csv(REPORT_DIR / "locked_test_metrics.csv", index=False)
    comparison = pd.DataFrame([
        {"model": item[1], "feature_set": item[2], **item[5]}
        for item in candidates
    ]).sort_values("rmse")
    comparison.to_csv(REPORT_DIR / "validation_comparison.csv", index=False)
    summary = {
        "selected_model": best_name,
        "feature_set": best_features,
        "validation_metrics": best_val,
        "mlflow_registered_name": "SolarPVPower",
        "mlflow_registered_version": version,
        "mlflow_final_run_id": final_run_id,
    }
    (REPORT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print("Selected:", best_name, best_features)
    print("\nLocked test results:\n", results.to_string(index=False))
    print("\nMLflow registry: SolarPVPower version", version)

if __name__ == "__main__":
    main()
