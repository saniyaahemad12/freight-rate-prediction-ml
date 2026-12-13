
import os
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUTPUT_DIR = os.path.join(ROOT, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "month",
    "day_of_week",
    "day_of_month",
]

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "posted_rate"


def load_data():
    train = pd.read_csv(os.path.join(DATA_DIR, "train_test.csv"))
    validation = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
    december = pd.read_csv(os.path.join(DATA_DIR, "december_chart_inputs.csv"))

    return train, validation, december


def prepare_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day

    return df[FEATURES]


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def build_pipeline(model):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])


def fit_model(pipeline, X, y, log_target=False):
    if log_target:
        if (y < 0).any():
            raise ValueError("Log transformation requires non-negative target values.")
        pipeline.fit(X, np.log1p(y))
    else:
        pipeline.fit(X, y)

    return pipeline


def predict_rates(pipeline, X, log_target=False):
    predictions = pipeline.predict(X)

    if log_target:
        predictions = np.expm1(predictions)

    return np.maximum(predictions, 0.01)


def evaluate_model(name, model, X_train, y_train, X_valid, y_valid,
                   log_target=False):

    pipeline = build_pipeline(model)

    fit_model(pipeline, X_train, y_train, log_target)

    predictions = predict_rates(pipeline, X_valid, log_target)

    mae = mean_absolute_error(y_valid, predictions)
    rmse = np.sqrt(mean_squared_error(y_valid, predictions))
    r2 = r2_score(y_valid, predictions)

    print(f"\n{name}")
    print("-" * 45)
    print(f"MAE:  ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R²:    {r2:.4f}")

    return pipeline, {
        "model": name,
        "target_transform": "log1p" if log_target else "none",
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


def main():
    print("Loading datasets...")
    train, validation, december = load_data()

    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)
    print("December shape:", december.shape)

    train["date"] = pd.to_datetime(train["date"])

    # Chronological holdout: January-August for training,
    # September-October for validation.
    training_rows = train["date"] < "2025-09-01"
    validation_rows = train["date"] >= "2025-09-01"

    development_train = train.loc[training_rows].copy()
    development_valid = train.loc[validation_rows].copy()

    X_train = prepare_features(development_train)
    X_valid = prepare_features(development_valid)

    y_train = development_train[TARGET]
    y_valid = development_valid[TARGET]

    print("\nChronological split")
    print("Training:", len(X_train))
    print("Validation:", len(X_valid))
    print("Training dates:", development_train["date"].min(),
          "to", development_train["date"].max())
    print("Validation dates:", development_valid["date"].min(),
          "to", development_valid["date"].max())

    # Compare original and log-target versions fairly.
    models = [
        (
            "Dummy Baseline",
            DummyRegressor(strategy="mean"),
            False,
        ),
        (
            "Random Forest",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=20,
                min_samples_leaf=3,
                max_features=0.9,
                n_jobs=-1,
                random_state=42,
            ),
            False,
        ),
        (
            "Log-target Random Forest",
            RandomForestRegressor(
                n_estimators=250,
                max_depth=20,
                min_samples_leaf=3,
                max_features=0.9,
                n_jobs=-1,
                random_state=42,
            ),
            True,
        ),
        (
            "Extra Trees",
            ExtraTreesRegressor(
                n_estimators=250,
                max_depth=20,
                min_samples_leaf=3,
                max_features=0.9,
                n_jobs=-1,
                random_state=42,
            ),
            False,
        ),
    ]

    results = []
    trained_models = {}

    for name, model, log_target in models:
        print(f"\nTraining {name}...")

        pipeline, metrics = evaluate_model(
            name,
            model,
            X_train,
            y_train,
            X_valid,
            y_valid,
            log_target,
        )

        results.append(metrics)
        trained_models[name] = {
            "pipeline": pipeline,
            "log_target": log_target,
            "model": model,
        }

    results_df = pd.DataFrame(results).sort_values("MAE")

    results_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_config = trained_models[best_name]

    print("\nSelected model:", best_name)
    print("Target transformation:",
          "log1p" if best_config["log_target"] else "none")

    # Retrain the selected model on all 48,000 labeled records.
    X_full = prepare_features(train)
    y_full = train[TARGET]

    final_model = build_pipeline(best_config["model"])
    log_target = best_config["log_target"]

    print("\nRetraining selected model on all training records...")
    fit_model(final_model, X_full, y_full, log_target)

    # Predict the 12,000 external validation loads.
    X_external = prepare_features(validation)
    validation_predictions = predict_rates(
        final_model, X_external, log_target
    )

    template_path = os.path.join(
        DATA_DIR, "validation_predictions_template.csv"
    )
    template = pd.read_csv(template_path)

    prediction_map = pd.DataFrame({
        "load_id": validation["load_id"],
        "predicted_rate": validation_predictions,
    })

    output = template[["load_id"]].merge(
        prediction_map,
        on="load_id",
        how="left",
        validate="one_to_one",
    )

    if output["predicted_rate"].isna().any():
        raise ValueError("Some validation loads did not receive predictions.")

    output_path = os.path.join(ROOT, "validation_predictions.csv")
    output.to_csv(output_path, index=False)

    # Predict the fixed December chart inputs using the same model.
    X_december = prepare_features(december)

    december["predicted_rate"] = predict_rates(
        final_model, X_december, log_target
    )

    december_path = os.path.join(DATA_DIR, "december_chart_inputs.csv")
    december.to_csv(december_path, index=False)

    # Save model selection and experiment details.
    with open(os.path.join(OUTPUT_DIR, "selected_model.json"), "w") as f:
        json.dump({
            "selected_model": best_name,
            "target_transform": "log1p" if log_target else "none",
            "prediction_inverse_transform": "expm1" if log_target else "none",
            "validation_split": (
                "January-August train, September-October validation"
            ),
            "features": FEATURES,
        }, f, indent=4)

    print("\nSUCCESS")
    print("Selected model:", best_name)
    print("Validation predictions:", output_path)
    print("December predictions:", december_path)
    print("Model comparison:", results_path)


if __name__ == "__main__":
    main()
