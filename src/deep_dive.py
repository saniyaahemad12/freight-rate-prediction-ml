
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
train = pd.read_csv(os.path.join(ROOT, "data", "train_test.csv"))
valid = pd.read_csv(os.path.join(ROOT, "data", "validation.csv"))

train["date"] = pd.to_datetime(train["date"])
valid["date"] = pd.to_datetime(valid["date"])

print("\n--- DATE RANGES ---")
print("Training:", train["date"].min(), "to", train["date"].max())
print("Validation:", valid["date"].min(), "to", valid["date"].max())

print("\n--- TRAINING MONTHLY COUNTS ---")
print(train.groupby(train["date"].dt.to_period("M")).size())

print("\n--- NEGATIVE WEIGHTS ---")
for name, df in [("Training", train), ("Validation", valid)]:
    negative = df["weight"] < 0
    print(f"\n{name}:")
    print("Negative weights:", negative.sum())
    print("Zero weights:", (df["weight"] == 0).sum())
    print("Positive weights:", (df["weight"] > 0).sum())
    print("Missing weights:", df["weight"].isna().sum())
    print("Weight quantiles:")
    print(df["weight"].quantile([0, .01, .05, .25, .5, .75, .95, .99, 1]))

print("\n--- TARGET DISTRIBUTION ---")
print(train["posted_rate"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]))

print("\n--- CATEGORICAL VALUES ---")
for col in ["equipment", "pickup", "delivery"]:
    print(f"\n{col}:")
    print("Unique values:", train[col].nunique())
    print(train[col].value_counts().head(10))

print("\n--- NUMERIC CORRELATIONS WITH TARGET ---")
print(
    train.select_dtypes(include="number")
    .corr()["posted_rate"]
    .sort_values(ascending=False)
)

print("\n--- MISSING VALUE PATTERNS ---")
print(train[["weight", "market_index", "posted_rate"]].isna().sum())
print(valid[["weight", "market_index"]].isna().sum())

print("\n--- EQUIPMENT-WISE TARGET SUMMARY ---")
print(train.groupby("equipment")["posted_rate"].agg(["count", "mean", "median", "std"]))
