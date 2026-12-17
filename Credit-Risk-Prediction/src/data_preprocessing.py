
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "german_credit.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Dataset
df = pd.read_csv(DATA_PATH)

print("\n========== DATA PREPROCESSING ==========")
print("\nOriginal Dataset Shape:", df.shape)

# 3. Separate Features and Target
X = df.drop(columns=["credit_risk"])
y = df["credit_risk"]

# 4. Identify Numerical and Categorical Columns
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

print("\nNumerical Features:", numerical_features)
print("\nCategorical Features:", categorical_features)

# 5. Numerical Pipeline
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# 6. Categorical Pipeline
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# 7. Combine Both Pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# 8. Fit and Transform Features
X_processed = preprocessor.fit_transform(X)

# 9. Save Preprocessor
preprocessor_path = MODEL_DIR / "preprocessor.joblib"
joblib.dump(preprocessor, preprocessor_path)

# 10. Save Processed Dataset
processed_path = DATA_PATH.parent / "processed_features.csv"

processed_df = pd.DataFrame(
    X_processed.toarray()
    if hasattr(X_processed, "toarray")
    else X_processed
)

processed_df["credit_risk"] = y.values
processed_df.to_csv(processed_path, index=False)

# 11. Final Results
print("\nProcessed Dataset Shape:", X_processed.shape)
print("\nTarget Distribution:")
print(y.value_counts())

print("\nPreprocessor Saved At:")
print(preprocessor_path)

print("\nProcessed Dataset Saved At:")
print(processed_path)

print("\nData Preprocessing Completed Successfully!")
