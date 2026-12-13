
import os
import pandas as pd
import matplotlib.pyplot as plt

from train import (
    load_data,
    prepare_features,
    build_preprocessor,
    FEATURES,
    TARGET,
)

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

train, _, _ = load_data()

X = prepare_features(train)
y = train[TARGET]

model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestRegressor(
        n_estimators=150,
        max_depth=20,
        min_samples_leaf=3,
        max_features=0.9,
        n_jobs=-1,
        random_state=42
    ))
])

print("Training model for feature importance...")
model.fit(X, y)

preprocessor = model.named_steps["preprocessor"]
rf = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importance = rf.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values("importance", ascending=False)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

importance_df.to_csv(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs",
        "feature_importance.csv"
    ),
    index=False
)

print("\nSaved: outputs/feature_importance.csv")
