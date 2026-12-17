
from pathlib import Path
import pandas as pd

# -----------------------------------
# 1. Load Dataset
# -----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "german_credit.csv"

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

# -----------------------------------
# 2. Dataset Shape
# -----------------------------------

print("\nDataset Shape:")
print(df.shape)

# -----------------------------------
# 3. First 5 Records
# -----------------------------------

print("\nFirst 5 Records:")
print(df.head())

# -----------------------------------
# 4. Dataset Columns
# -----------------------------------

print("\nAll Columns:")
print(df.columns.tolist())

# -----------------------------------
# 5. Data Types
# -----------------------------------

print("\nData Types:")
print(df.dtypes)

# -----------------------------------
# 6. Numerical Features
# -----------------------------------

numerical_features = df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

# -----------------------------------
# 7. Categorical Features
# -----------------------------------

categorical_features = df.select_dtypes(
    include=["str", "category"]
).columns.tolist()

print("\nCategorical Features:")
print(categorical_features)

# -----------------------------------
# 8. Missing Values
# -----------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------------
# 9. Duplicate Records
# -----------------------------------

print("\nDuplicate Records:")
print(df.duplicated().sum())

# -----------------------------------
# 10. Statistical Summary
# -----------------------------------

print("\nNumerical Statistical Summary:")
print(df.describe())

# -----------------------------------
# 11. Target Distribution
# -----------------------------------

print("\nCredit Risk Distribution:")
print(df["credit_risk"].value_counts())

print("\nCredit Risk Percentage:")
print(df["credit_risk"].value_counts(normalize=True) * 100)

print("\n========== ANALYSIS COMPLETED ==========")
