from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

# -----------------------------------
# 1. Project paths
# -----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATA_DIR.mkdir(exist_ok=True)

# -----------------------------------
# 2. Fetch dataset from UCI
# -----------------------------------

print("Downloading German Credit Risk Dataset...")

credit_data = fetch_ucirepo(id=144)

# Separate features and target
X = credit_data.data.features.copy()
y = credit_data.data.targets.copy()

# -----------------------------------
# 3. Prepare target variable
# -----------------------------------

target_column = y.columns[0]

target_values = pd.to_numeric(
    y[target_column],
    errors="coerce"
)

target_mapping = {
    1: "Good",
    2: "Bad"
}

credit_risk = target_values.map(target_mapping)

if credit_risk.isna().any():
    raise ValueError("Unexpected target values found in dataset.")

# -----------------------------------
# 4. Combine features and target
# -----------------------------------

dataset = X.copy()

dataset["credit_risk"] = credit_risk

# -----------------------------------
# 5. Save dataset as CSV
# -----------------------------------

file_path = DATA_DIR / "german_credit.csv"

dataset.to_csv(file_path, index=False)

# -----------------------------------
# 6. Display dataset information
# -----------------------------------

print("\nDataset downloaded successfully!")

print("\nDataset Shape:")
print(dataset.shape)

print("\nFirst 5 Records:")
print(dataset.head())

print("\nTarget Distribution:")
print(dataset["credit_risk"].value_counts())

print("\nDataset Saved At:")
print(file_path)
