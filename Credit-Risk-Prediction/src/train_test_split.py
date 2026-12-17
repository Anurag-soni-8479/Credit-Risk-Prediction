
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "feature_engineered.csv"
SPLIT_DIR = PROJECT_ROOT / "data" / "split"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Dataset
df = pd.read_csv(DATA_PATH)

print("\n========== TRAIN TEST SPLIT ==========")
print("\nDataset Shape:", df.shape)

# 3. Separate Features and Target
X = df.drop(columns=["credit_risk"])
y = df["credit_risk"]

# 4. Split Dataset (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 5. Save Training and Testing Data
X_train.to_csv(SPLIT_DIR / "X_train.csv", index=False)
X_test.to_csv(SPLIT_DIR / "X_test.csv", index=False)

y_train.to_frame().to_csv(
    SPLIT_DIR / "y_train.csv", index=False
)
y_test.to_frame().to_csv(
    SPLIT_DIR / "y_test.csv", index=False
)

# 6. Display Results
print("\nTraining Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\nTrain-Test Split Completed Successfully!")

print("\nFiles Saved At:")
print(SPLIT_DIR)
