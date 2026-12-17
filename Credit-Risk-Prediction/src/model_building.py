
from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "feature_engineered.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Dataset
df = pd.read_csv(DATA_PATH)

print("\n========== MODEL BUILDING ==========")
print("\nDataset Shape:", df.shape)

# 3. Separate Features and Target
X = df.drop(columns=["credit_risk"])
y = df["credit_risk"]

# 4. Identify Feature Types
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# 5. Create Numerical Pipeline
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# 6. Create Categorical Pipeline
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# 7. Combine Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# 8. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 9. Define Machine Learning Models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# 10. Train All Models
trained_models = {}

for model_name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    trained_models[model_name] = pipeline

    print(f"\n{model_name} trained successfully!")

# 11. Save Trained Models
for model_name, pipeline in trained_models.items():

    file_name = (
        model_name.lower()
        .replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / file_name
    )

# 12. Save Test Data for Evaluation
TEST_DIR = PROJECT_ROOT / "data" / "split"
TEST_DIR.mkdir(parents=True, exist_ok=True)

X_test.to_csv(TEST_DIR / "X_test.csv", index=False)

y_test.to_frame().to_csv(
    TEST_DIR / "y_test.csv",
    index=False
)

print("\nAll Models Trained Successfully!")
print("\nSaved Models:")

for model_name in trained_models:
    print(model_name)

print("\nModels Saved At:", MODEL_DIR)
print("\n========== MODEL BUILDING COMPLETED ==========")
