
from pathlib import Path
import pandas as pd

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "german_credit.csv"

# 2. Load Dataset
df = pd.read_csv(DATA_PATH)

print("\n========== FEATURE ENGINEERING ==========")
print("\nOriginal Dataset Shape:", df.shape)

# 3. Credit Amount Per Month
df["credit_amount_per_month"] = (
    df["Attribute5"] / df["Attribute2"]
)

# 4. Age Group
df["age_group"] = pd.cut(
    df["Attribute13"],
    bins=[0, 25, 35, 50, float("inf")],
    labels=["Young", "Adult", "Middle_Aged", "Senior"]
)

# 5. Loan Duration Category
df["loan_duration_category"] = pd.cut(
    df["Attribute2"],
    bins=[0, 12, 36, float("inf")],
    labels=["Short_Term", "Medium_Term", "Long_Term"]
)

# 6. Credit Amount Category
df["credit_amount_category"] = pd.cut(
    df["Attribute5"],
    bins=[0, 2000, 5000, float("inf")],
    labels=["Low", "Medium", "High"]
)

# 7. Save Feature Engineered Dataset
OUTPUT_PATH = PROJECT_ROOT / "data" / "feature_engineered.csv"

df.to_csv(OUTPUT_PATH, index=False)

# 8. Display Results
print("\nNew Features Created:")
print([
    "credit_amount_per_month",
    "age_group",
    "loan_duration_category",
    "credit_amount_category"
])

print("\nUpdated Dataset Shape:", df.shape)

print("\nNew Feature Sample:")
print(
    df[
        [
            "credit_amount_per_month",
            "age_group",
            "loan_duration_category",
            "credit_amount_category"
        ]
    ].head()
)

print("\nFeature Engineering Completed Successfully!")
print("\nDataset Saved At:")
print(OUTPUT_PATH)
