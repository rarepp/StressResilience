import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LABEL_NAMES = {
    1: "Baseline",
    2: "Stress",
    3: "Amusement",
    4: "Meditation",
}


def train_and_evaluate(X_train, X_test, y_train, y_test, random_state=42):
  """Antreneaza si evalueaza modelul pe split-ul subject-independent."""
  pipeline = Pipeline([
      ("scaler", StandardScaler()),
      (
          "clf",
          RandomForestClassifier(
              n_estimators=200,
              class_weight="balanced",  # util deoarece Baseline este mai lung decat Stress/Amusement
              random_state=random_state,
              n_jobs=-1,
          ),
      ),
  ])

  pipeline.fit(X_train, y_train)
  y_pred = pipeline.predict(X_test)

  acc = accuracy_score(y_test, y_pred)
  target_names = [LABEL_NAMES[i] for i in sorted(y_test.unique())]

  print(f"\nTest Accuracy: {acc:.4f}")
  print("\nClassification Report:")
  print(classification_report(y_test, y_pred, target_names=target_names))

  print("Confusion Matrix:")
  print(confusion_matrix(y_test, y_pred))

  return pipeline