
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------------
# 1. Load Dataset
# -----------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "german_credit.csv"

df = pd.read_csv(DATA_PATH)

# Create folder for graphs
PLOT_DIR = PROJECT_ROOT / "reports" / "figures"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# -----------------------------------
# 2. Define Features
# -----------------------------------

numerical_features = [
    "Attribute2",
    "Attribute5",
    "Attribute8",
    "Attribute11",
    "Attribute13",
    "Attribute16",
    "Attribute18"
]

categorical_features = [
    "Attribute1",
    "Attribute3",
    "Attribute4",
    "Attribute6",
    "Attribute7",
    "Attribute9",
    "Attribute10",
    "Attribute12",
    "Attribute14",
    "Attribute15",
    "Attribute17",
    "Attribute19",
    "Attribute20"
]

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# -----------------------------------
# 3. Target Distribution
# -----------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="credit_risk")

plt.title("Credit Risk Distribution")
plt.xlabel("Credit Risk")
plt.ylabel("Number of Customers")

plt.savefig(PLOT_DIR / "target_distribution.png")
plt.close()

# -----------------------------------
# 4. Numerical Feature Distribution
# -----------------------------------

df[numerical_features].hist(
    figsize=(14, 10),
    bins=20,
    edgecolor="black"
)

plt.suptitle("Numerical Feature Distributions")

plt.tight_layout()

plt.savefig(PLOT_DIR / "numerical_distributions.png")
plt.close()

# -----------------------------------
# 5. Numerical Features vs Credit Risk
# -----------------------------------

for column in numerical_features:

    plt.figure(figsize=(7, 5))

    sns.boxplot(
        data=df,
        x="credit_risk",
        y=column
    )

    plt.title(f"{column} vs Credit Risk")

    plt.savefig(
        PLOT_DIR / f"{column}_boxplot.png"
    )

    plt.close()

# -----------------------------------
# 6. Categorical Feature Analysis
# -----------------------------------

for column in categorical_features:

    plt.figure(figsize=(10, 5))

    sns.countplot(
        data=df,
        x=column,
        hue="credit_risk"
    )

    plt.title(f"{column} vs Credit Risk")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{column}_countplot.png"
    )

    plt.close()

# -----------------------------------
# 7. Correlation Analysis
# -----------------------------------

plt.figure(figsize=(10, 7))

correlation = df[numerical_features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Numerical Feature Correlation")

plt.tight_layout()

plt.savefig(PLOT_DIR / "correlation_heatmap.png")

plt.close()

# -----------------------------------
# 8. Final EDA Summary
# -----------------------------------

print("\nNumerical Feature Summary:")

print(df[numerical_features].describe())

print("\nCategorical Feature Summary:")

print(df[categorical_features].nunique())

print("\nEDA Completed Successfully!")

print("\nGraphs Saved At:")
print(PLOT_DIR)
