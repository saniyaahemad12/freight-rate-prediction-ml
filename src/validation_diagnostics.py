
import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

from train import load_data, prepare_features, build_preprocessor, TARGET

# Load training data
train, _, _ = load_data()
train["date"] = pd.to_datetime(train["date"])

# Use the same chronological split as our original experiment
train_rows = train["date"] < "2025-09-01"
valid_rows = train["date"] >= "2025-09-01"

development_train = train.loc[train_rows].copy()
development_valid = train.loc[valid_rows].copy()

X_train = prepare_features(development_train)
X_valid = prepare_features(development_valid)

y_train = development_train[TARGET]
y_valid = development_valid[TARGET]

# Recreate the selected Random Forest model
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

print("Training Random Forest...")
model.fit(X_train, y_train)

# Generate validation predictions
predictions = model.predict(X_valid)

results = development_valid[
    ["load_id", "pickup", "delivery", "distance",
     "equipment", "weight", "date", TARGET]
].copy()

results["predicted_rate"] = predictions
results["absolute_error"] = abs(
    results[TARGET] - results["predicted_rate"]
)

# 1. Overall validation performance
print("\nOVERALL VALIDATION")
print("------------------------------")
print("MAE: $", round(mean_absolute_error(y_valid, predictions), 2))

# 2. Performance by month
results["month"] = results["date"].dt.strftime("%B")

print("\nMAE BY MONTH")
print("------------------------------")
print(
    results.groupby("month", sort=False)
    .apply(lambda x: round(x["absolute_error"].mean(), 2),
           include_groups=False)
)

# 3. Performance by distance
results["distance_group"] = pd.cut(
    results["distance"],
    bins=[0, 500, 1000, 1500, 2000, 2500, 4000],
    labels=["0-500", "501-1000", "1001-1500",
            "1501-2000", "2001-2500", "2501-4000"]
)

print("\nMAE BY DISTANCE GROUP")
print("------------------------------")
print(
    results.groupby("distance_group", observed=True)
    .agg(
        load_count=("load_id", "count"),
        MAE=("absolute_error", "mean")
    ).round(2)
)

# 4. Ten largest prediction errors
print("\nTOP 10 LARGEST PREDICTION ERRORS")
print("------------------------------")

worst = results.nlargest(10, "absolute_error")

print(
    worst[[
        "load_id", "pickup", "delivery", "distance",
        TARGET, "predicted_rate", "absolute_error"
    ]].round(2).to_string(index=False)
)

# Save complete diagnostics
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_path = os.path.join(root, "outputs", "validation_diagnostics.csv")

results.to_csv(output_path, index=False)

print("\nSaved:", output_path)
