
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt


# File paths
BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "gestures.csv")
MODEL_PATH = os.path.join(BASE_DIR, "gesture_model.pkl")
MATRIX_PATH = os.path.join(BASE_DIR, "confusion_matrix.png")


# Load dataset
df = pd.read_csv(CSV_PATH)

# Keep only the gestures we want
df = df[df["label"].isin(["LEFT", "RIGHT", "JUMP"])]

# Separate features and labels
X = df.drop(columns=["label"])
y = df["label"]

print("Broj uzoraka po gesti:")
print(y.value_counts())


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create Random Forest classifier
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


# Train model
print("\nTreniram model...")
model.fit(X_train, y_train)


# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification report:")
print(classification_report(y_test, predictions))

# Confusion matrix
labels = ["LEFT", "RIGHT", "JUMP"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\nConfusion matrix:")
print(cm)

# Save confusion matrix image
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot()
plt.title("Gesture Classification - Confusion Matrix")
plt.savefig(MATRIX_PATH)
plt.close()


# Save trained model
joblib.dump(model, MODEL_PATH)

print(f"\nModel spremljen u: {MODEL_PATH}")
print(f"Confusion matrix spremljen u: {MATRIX_PATH}")
