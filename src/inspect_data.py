
import pandas as pd
import os

# Project data directory
DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data"
)

files = {
    "Training Data": "train_test.csv",
    "Validation Data": "validation.csv",
    "Prediction Template": "validation_predictions_template.csv",
    "December Inputs": "december-charts-inputs.csv"
}

for name, filename in files.items():

    path = os.path.join(DATA_DIR, filename)

    print("\n" + "=" * 70)
    print(name.upper())
    print("=" * 70)

    if not os.path.exists(path):
        print("FILE NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("\nDataset Shape:", df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nFirst 5 Rows:")
    print(df.head().to_string())

    print("\nStatistical Summary:")
    print(df.describe(include="all").to_string())

    print("\n" + "-" * 70)

    if "train" in filename:
        print("Potential Target Columns:")
        print([
            col for col in df.columns
            if any(word in col.lower()
                   for word in ["rate", "price", "target", "cost"])
        ])