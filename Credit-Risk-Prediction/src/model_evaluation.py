
from pathlib import Path
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "split"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Test Data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["credit_risk"]

# 3. Load Trained Models
model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib"
}

results = []
trained_models = {}

print("\n========== MODEL EVALUATION ==========")

# 4. Evaluate Each Model
for model_name, file_name in model_files.items():

    model_path = MODEL_DIR / file_name
    model = joblib.load(model_path)

    trained_models[model_name] = model

    # Predictions
    y_pred = model.predict(X_test)

    # Probability of Bad class
    bad_class_index = list(model.classes_).index("Bad")
    y_probability = model.predict_proba(X_test)[:, bad_class_index]

    # Evaluation Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, pos_label="Bad", zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, pos_label="Bad", zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, pos_label="Bad", zero_division=0
    )
    roc_auc = roc_auc_score(
        (y_test == "Bad").astype(int),
        y_probability
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    print(f"\n{model_name}")
    print("-" * 40)
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

    # Confusion Matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["Good", "Bad"]
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Good", "Bad"],
        yticklabels=["Good", "Bad"]
    )
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    chart_name = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(FIGURE_DIR / chart_name)
    plt.close()

# 5. Create Comparison Table
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# 6. Save Evaluation Results
results_path = REPORT_DIR / "model_evaluation.csv"
results_df.to_csv(results_path, index=False)

# 7. Plot ROC Curves
plt.figure(figsize=(8, 6))

for model_name, model in trained_models.items():

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        pos_label="Bad",
        ax=plt.gca(),
        name=model_name
    )

plt.title("ROC Curve Comparison")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "roc_curve_comparison.png")
plt.close()

print("\nEvaluation Results Saved At:")
print(results_path)

print("\nEvaluation Graphs Saved At:")
print(FIGURE_DIR)

print("\n========== MODEL EVALUATION COMPLETED ==========")
