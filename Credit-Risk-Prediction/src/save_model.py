
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DATA_DIR = PROJECT_ROOT / "data" / "split"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== FINAL MODEL EVALUATION ==========")

# 2. Load Best Tuned Model
best_model = joblib.load(MODEL_PATH)

print("\nBest Model Loaded Successfully!")

# 3. Load Test Data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv")["credit_risk"]

# 4. Make Predictions
y_pred = best_model.predict(X_test)

bad_class_index = list(best_model.classes_).index("Bad")
y_probability = best_model.predict_proba(X_test)[:, bad_class_index]

# 5. Calculate Evaluation Metrics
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

# 6. Display Final Results
print("\n========== FINAL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["Good", "Bad"]))

# 7. Save Final Evaluation Report
final_results = pd.DataFrame([{
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc
}])

report_path = REPORT_DIR / "final_model_performance.csv"
final_results.to_csv(report_path, index=False)

# 8. Verify Saved Model
loaded_model = joblib.load(MODEL_PATH)

print("\nModel File:")
print(MODEL_PATH)

print("\nModel Size:")
print(f"{MODEL_PATH.stat().st_size / 1024:.2f} KB")

print("\nFinal Report Saved At:")
print(report_path)

print("\nModel Saving and Final Evaluation Completed Successfully!")
