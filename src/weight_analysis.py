
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
df = pd.read_csv(os.path.join(ROOT, "data", "train_test.csv"))

print("\n--- NEGATIVE WEIGHT RECORDS ---")
negative = df[df["weight"] < 0]

print("Count:", len(negative))
print("\nEquipment distribution:")
print(negative["equipment"].value_counts())

print("\nMonthly distribution:")
print(
    negative.groupby(
        pd.to_datetime(negative["date"]).dt.to_period("M")
    ).size()
)

print("\nNegative weight statistics:")
print(negative[["weight", "distance", "posted_rate"]].describe())

print("\nComparison: negative vs non-negative weights")
df["negative_weight"] = df["weight"] < 0

print(
    df.groupby("negative_weight")
    .agg(
        records=("posted_rate", "count"),
        average_rate=("posted_rate", "mean"),
        median_rate=("posted_rate", "median"),
        average_distance=("distance", "mean"),
        average_weight=("weight", "mean")
    )
)

print("\n--- EXTREME TARGET RECORDS ---")
print(
    df.nlargest(10, "posted_rate")[
        ["pickup", "delivery", "distance", "equipment",
         "weight", "date", "posted_rate"]
    ].to_string(index=False)
)

print("\n--- DECEMBER INPUT DETAILS ---")
dec = pd.read_csv(
    os.path.join(ROOT, "data", "december-charts-inputs.csv")
)
print(dec.to_string(index=False))
