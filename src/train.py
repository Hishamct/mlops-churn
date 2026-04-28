import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import subprocess

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ---------------------------
# Load Data
# ---------------------------
df = pd.read_csv("data/data.csv")

# ---------------------------
# Data Cleaning
# ---------------------------
# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Drop missing values
df = df.dropna()

# Drop customerID (not useful)
df = df.drop("customerID", axis=1)

# ---------------------------
# Encode Target
# ---------------------------
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# ---------------------------
# Encode Categorical Columns
# ---------------------------
categorical_cols = df.select_dtypes(include=["object"]).columns

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# ---------------------------
# Split Data
# ---------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Train Model
# ---------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------------------
# Evaluate
# ---------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# ---------------------------
# MLflow Tracking
# ---------------------------
mlflow.set_experiment("churn_prediction")

with mlflow.start_run():
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(model, "model")

    # Link with Git commit
    commit = subprocess.getoutput("git rev-parse HEAD")
    mlflow.log_param("git_commit", commit)

# ---------------------------
# Save Model
# ---------------------------
joblib.dump(model, "model.pkl")

print(f"Model trained with accuracy: {accuracy}")