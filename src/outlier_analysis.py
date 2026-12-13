
import pandas as pd
from train import load_data

train, _, _ = load_data()

train["date"] = pd.to_datetime(train["date"])

print("HIGH-RATE RECORD INVESTIGATION")
print("=" * 60)

# Training target distribution
print("\nTRAINING TARGET DISTRIBUTION")
print(train["posted_rate"].describe(
    percentiles=[0.90, 0.95, 0.99, 0.995]
).round(2))

# Count unusually high rates
for threshold in [5000, 8000, 10000, 15000, 20000]:
    count = (train["posted_rate"] > threshold).sum()
    print(f"Rates above ${threshold:,}: {count}")

# Show the 20 highest-rate training records
print("\nTOP 20 HIGHEST-RATE TRAINING RECORDS")
print("-" * 60)

top = train.nlargest(20, "posted_rate")

print(
    top[[
        "load_id", "pickup", "delivery", "distance",
        "equipment", "weight", "date", "posted_rate"
    ]].to_string(index=False)
)

# Check high-rate records by equipment
print("\nHIGH-RATE RECORDS BY EQUIPMENT")
print("-" * 60)

high = train[train["posted_rate"] > 10000]

print(
    high.groupby("equipment")
    .agg(
        count=("posted_rate", "size"),
        average_rate=("posted_rate", "mean"),
        average_distance=("distance", "mean")
    ).round(2)
)

# Save high-rate records
high.to_csv("../outputs/high_rate_records.csv", index=False)

print("\nSaved outputs/high_rate_records.csv")
