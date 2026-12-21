
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("dataset/student_data.csv", sep=";")

features = ["studytime", "absences", "G1", "G2"]

X = data[features].apply(pd.to_numeric)
y = (pd.to_numeric(data["G3"]) >= 10).astype(int)

# ==========================================
# 2. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================================
# 3. TRAIN MODEL
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# ==========================================
# 4. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# 5. CALCULATE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 45)
print("       STUDENTIQ MODEL EVALUATION")
print("=" * 45)

print(f"\nTotal Students: {len(data)}")
print(f"Training Records: {len(X_train)}")
print(f"Testing Records: {len(X_test)}")

print("\nMODEL PERFORMANCE")
print("-" * 45)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-Score:  {f1 * 100:.2f}%")

print("\nCONFUSION MATRIX")
print("-" * 45)
print("Rows = Actual | Columns = Predicted")
print("Labels: 0 = Fail, 1 = Pass")

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

print(matrix)

print("\nCLASSIFICATION REPORT")
print("-" * 45)

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0
    )
)

print("=" * 45)
print("       EVALUATION COMPLETED")
print("=" * 45)
