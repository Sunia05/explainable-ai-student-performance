"""
train.py
--------
Trains Logistic Regression and Random Forest models on the preprocessed
student data, prints evaluation metrics, and saves both models to disk.
"""

import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ── 1. Paths ──────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 2. Load preprocessed data ─────────────────────────────────────────────────
def load_splits():
    def load(name):
        with open(os.path.join(DATA_DIR, name), 'rb') as f:
            return pickle.load(f)

    X_train = load('X_train.pkl')
    X_test  = load('X_test.pkl')
    y_train = load('y_train.pkl')
    y_test  = load('y_test.pkl')
    print("Data loaded successfully.")
    return X_train, X_test, y_train, y_test

# ── 3. Train models ───────────────────────────────────────────────────────────
def train_logistic_regression(X_train, y_train):
    print("\n── Logistic Regression ──────────────────")
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(max_iter=2000, random_state=42))
    ])
    model.fit(X_train, y_train)
    print("Training complete.")
    return model

def train_random_forest(X_train, y_train):
    print("\n── Random Forest ────────────────────────")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Training complete.")
    return model

def train_decision_tree(X_train, y_train):
    print("\n── Decision Tree ────────────────────────")
    model = DecisionTreeClassifier(
        max_depth=6,        # limit depth so tree doesn't overfit
        random_state=42
    )
    model.fit(X_train, y_train)
    print("Training complete.")
    return model

# ── 4. Evaluate a model ───────────────────────────────────────────────────────
def evaluate(model, X_test, y_test, model_name):
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nResults for: {model_name}")
    print(f"  Accuracy : {accuracy * 100:.2f}%")
    print()
    print("  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fail', 'Pass']))
    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(f"             Predicted Fail  Predicted Pass")
    print(f"  Actual Fail      {cm[0][0]}               {cm[0][1]}")
    print(f"  Actual Pass      {cm[1][0]}              {cm[1][1]}")

    return accuracy, y_pred

# ── 5. Save models ────────────────────────────────────────────────────────────
def save_model(model, filename):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  Saved → outputs/{filename}")

# ── 6. Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Load data
    X_train, X_test, y_train, y_test = load_splits()

    # Train
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    dt_model = train_decision_tree(X_train, y_train)

    # Evaluate
    lr_acc, _ = evaluate(lr_model, X_test, y_test, "Logistic Regression")
    rf_acc, _ = evaluate(rf_model, X_test, y_test, "Random Forest")
    dt_acc, _ = evaluate(dt_model, X_test, y_test, "Decision Tree")

    # Summary
    print("\n── Summary ──────────────────────────────")
    print(f"  Logistic Regression accuracy : {lr_acc * 100:.2f}%")
    print(f"  Random Forest accuracy       : {rf_acc * 100:.2f}%")
    print(f"  Decision Tree accuracy       : {dt_acc * 100:.2f}%")
    best = max([("Logistic Regression", lr_acc),
                ("Random Forest",       rf_acc),
                ("Decision Tree",       dt_acc)],
               key=lambda x: x[1])
    print(f"  Best model                   : {best[0]}")

    # Save all three models
    print("\nSaving models...")
    save_model(lr_model, 'logistic_regression.pkl')
    save_model(rf_model, 'random_forest.pkl')
    save_model(dt_model, 'decision_tree.pkl')

    print("\nTraining complete!")
