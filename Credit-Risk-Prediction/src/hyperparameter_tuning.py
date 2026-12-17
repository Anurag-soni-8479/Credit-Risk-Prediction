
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

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import make_scorer, f1_score

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "split"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Training Data Only
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv")["credit_risk"]

print("\n========== HYPERPARAMETER TUNING ==========")
print("\nTraining Data Shape:", X_train.shape)

# 3. Identify Feature Types
numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

# 4. Numerical Preprocessing
numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# 5. Categorical Preprocessing
categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# 6. Combine Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)

# 7. Define Models and Parameter Grids
model_parameters = {
    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),
        "params": {
            "classifier__C": [0.01, 0.1, 1, 10],
            "classifier__solver": ["liblinear", "lbfgs"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(
            random_state=42
        ),
        "params": {
            "classifier__max_depth": [3, 5, 10, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42
        ),
        "params": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2]
        }
    }
}

# 8. F1 Scorer for Bad Class
f1_bad_scorer = make_scorer(
    f1_score,
    pos_label="Bad"
)

# 9. Cross Validation
cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 10. Run GridSearchCV
tuning_results = []
best_score = -1
best_model = None
best_model_name = None

for model_name, configuration in model_parameters.items():

    print(f"\nTuning {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", configuration["model"])
        ]
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=configuration["params"],
        scoring=f1_bad_scorer,
        cv=cross_validation,
        n_jobs=-1,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("Best Cross-Validation F1 Score:")
    print(grid_search.best_score_)

    tuning_results.append({
        "Model": model_name,
        "Best F1 Score": grid_search.best_score_,
        "Best Parameters": str(grid_search.best_params_)
    })

    if grid_search.best_score_ > best_score:
        best_score = grid_search.best_score_
        best_model = grid_search.best_estimator_
        best_model_name = model_name

# 11. Save Tuning Results
results_df = pd.DataFrame(tuning_results)

results_path = REPORT_DIR / "hyperparameter_tuning_results.csv"
results_df.to_csv(results_path, index=False)

# 12. Save Best Model
best_model_path = MODEL_DIR / "best_model.joblib"
joblib.dump(best_model, best_model_path)

print("\n========== TUNING SUMMARY ==========")
print(results_df.to_string(index=False))

print("\nBest Model:", best_model_name)
print("Best Cross-Validation F1 Score:", best_score)

print("\nBest Model Saved At:")
print(best_model_path)

print("\nTuning Results Saved At:")
print(results_path)

print("\n========== HYPERPARAMETER TUNING COMPLETED ==========")
