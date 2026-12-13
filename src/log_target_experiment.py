
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from train import (
    load_data,
    prepare_features,
    build_preprocessor,
    TARGET
)

# Load data
train, _, _ = load_data()
train["date"] = pd.to_datetime(train["date"])

# Same chronological split
train_data = train[train["date"] < "2025-09-01"].copy()
valid_data = train[train["date"] >= "2025-09-01"].copy()

X_train = prepare_features(train_data)
X_valid = prepare_features(valid_data)

y_train = train_data[TARGET]
y_valid = valid_data[TARGET]

# Train Random Forest on log-transformed target
model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestRegressor(
        n_estimators=250,
        max_depth=20,
        min_samples_leaf=3,
        max_features=0.9,
        n_jobs=-1,
        random_state=42
    ))
])

print("Training Random Forest with log-transformed target...")

model.fit(X_train, np.log1p(y_train))

# Convert predictions back to dollars
log_predictions = model.predict(X_valid)
predictions = np.expm1(log_predictions)

# Ensure positive predictions
predictions = np.maximum(predictions, 0.01)

# Calculate metrics on original dollar scale
mae = mean_absolute_error(y_valid, predictions)
rmse = np.sqrt(mean_squared_error(y_valid, predictions))
r2 = r2_score(y_valid, predictions)

print("\nLOG-TARGET RANDOM FOREST RESULTS")
print("-----------------------------------")
print(f"MAE:  ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"R²:    {r2:.4f}")

# Compare errors on expensive loads
comparison = pd.DataFrame({
    "actual": y_valid.values,
    "prediction": predictions
})

comparison["absolute_error"] = abs(
    comparison["actual"] - comparison["prediction"]
)

high_rate = comparison[comparison["actual"] > 10000]

print("\nHIGH-RATE LOAD PERFORMANCE (Actual > $10,000)")
print("-----------------------------------")
print("Number of loads:", len(high_rate))

if len(high_rate) > 0:
    print(
        "MAE: $",
        round(high_rate["absolute_error"].mean(), 2)
    )

print("\nExperiment completed.")
