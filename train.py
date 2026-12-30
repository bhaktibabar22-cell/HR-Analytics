
import numpy as np
import pandas as pd

# Load HR dataset
df = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")

print("Shape:", df.shape)
print(df.dtypes)

print("Missing before cleaning:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())

if "EmployeeNumber" in df.columns:
    print("Duplicate Employee Numbers:",
          df["EmployeeNumber"].duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("Attrition values:\n", df["Attrition"].value_counts())

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Select features
NUMERIC = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "TotalWorkingYears"
]

CATEGORICAL = [
    "Department",
    "JobRole",
    "MaritalStatus",
    "OverTime"
]

# Input and target
X = df[NUMERIC + CATEGORICAL]
y = df["Attrition"].map({"No": 0, "Yes": 1})

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Numeric preprocessing
numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])

# Categorical preprocessing
preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ]), CATEGORICAL),
])

# Create model
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])

# Train model
model.fit(X_train, y_train)

# Predictions
predicted = model.predict(X_test)

print(f"Train/test rows: {len(X_train)}/{len(X_test)}")

print(
    f"Majority baseline accuracy: "
    f"{accuracy_score(y_test, np.zeros_like(y_test)):.4f}"
)

print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
print(f"Precision: {precision_score(y_test, predicted, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, predicted, zero_division=0):.4f}")
print(f"F1:        {f1_score(y_test, predicted, zero_division=0):.4f}")

print("Confusion matrix (actual rows, predicted columns; order No, Yes):")
print(confusion_matrix(y_test, predicted, labels=[0, 1]))

# Save model
import joblib

joblib.dump(model, "hr-attrition.joblib")
print("Saved model: hr-attrition.joblib")

# Reload model
reloaded = joblib.load("hr-attrition.joblib")

# New employee data
payload = {
    "Age": 25,
    "MonthlyIncome": 3000,
    "YearsAtCompany": 2,
    "TotalWorkingYears": 3,
    "Department": "Research & Development",
    "JobRole": "Research Scientist",
    "MaritalStatus": "Single",
    "OverTime": "Yes"
}

row = pd.DataFrame([payload])

yes_column = list(reloaded.classes_).index(1)

prediction = reloaded.predict(row)[0]

probability = reloaded.predict_proba(row)[0, yes_column]

print("Prediction:", "Yes" if prediction == 1 else "No")
print("Attrition probability:", probability)

# Verify saved model predictions
np.testing.assert_array_equal(
    reloaded.predict(X_test), predicted
)

np.testing.assert_allclose(
    reloaded.predict_proba(X_test),
    model.predict_proba(X_test)
)

print("Model verification successful!")

# MLflow tracking
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("HR Employee Attrition")

with mlflow.start_run():

    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("split_seed", 42)

    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(
            y_test, predicted, zero_division=0
        ),
        "recall": recall_score(
            y_test, predicted, zero_division=0
        ),
        "f1": f1_score(
            y_test, predicted, zero_division=0
        ),
    })

    mlflow.log_artifact("hr-attrition.joblib")

print("MLflow tracking completed!")
