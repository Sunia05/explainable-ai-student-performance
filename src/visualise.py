"""
visualise.py
------------
Generates and saves all visualisation charts for the project:
  1. Confusion matrices (Logistic Regression vs Random Forest)
  2. Model accuracy comparison bar chart
  3. Random Forest built-in feature importance
  4. SHAP beeswarm plots (both models)
  5. SHAP waterfall for one student (both models)
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, accuracy_score
import shap

# ── 1. Paths ──────────────────────────────────────────────────────────────────
DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 2. Load everything ────────────────────────────────────────────────────────
def load(name, folder=DATA_DIR):
    with open(os.path.join(folder, name), 'rb') as f:
        return pickle.load(f)

def load_all():
    X_test   = load('X_test.pkl')
    y_test   = load('y_test.pkl')
    lr_model = load('logistic_regression.pkl', folder=OUTPUT_DIR)
    rf_model = load('random_forest.pkl',       folder=OUTPUT_DIR)
    dt_model = load('decision_tree.pkl',       folder=OUTPUT_DIR)
    rf_shap  = load('random_forest_shap_values.pkl',       folder=OUTPUT_DIR)
    lr_shap  = load('logistic_regression_shap_values.pkl', folder=OUTPUT_DIR)
    dt_shap  = load('decision_tree_shap_values.pkl',       folder=OUTPUT_DIR)
    rf_exp   = load('random_forest_explainer.pkl',         folder=OUTPUT_DIR)
    lr_exp   = load('logistic_regression_explainer.pkl',   folder=OUTPUT_DIR)
    dt_exp   = load('decision_tree_explainer.pkl',         folder=OUTPUT_DIR)
    print("All files loaded.")
    return X_test, y_test, lr_model, rf_model, dt_model, \
           rf_shap, lr_shap, dt_shap, rf_exp, lr_exp, dt_exp

# ── 3. Chart 1: Three-way Confusion Matrices ─────────────────────────────────
def plot_confusion_matrices(lr_model, rf_model, dt_model, X_test, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle('Confusion Matrices — All Models', fontsize=15, fontweight='bold')

    models      = [lr_model,              rf_model,        dt_model]
    model_names = ['Logistic Regression', 'Random Forest', 'Decision Tree']
    colours     = ['Blues',               'Greens',        'Oranges']

    for ax, model, name, cmap in zip(axes, models, model_names, colours):
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        acc    = accuracy_score(y_test, y_pred) * 100

        im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
        ax.set_title(f'{name}\nAccuracy: {acc:.2f}%', fontsize=11, fontweight='bold')
        ax.set_xlabel('Predicted Label', fontsize=10)
        ax.set_ylabel('True Label',      fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Fail', 'Pass'])
        ax.set_yticks([0, 1]); ax.set_yticklabels(['Fail', 'Pass'])

        for i in range(2):
            for j in range(2):
                colour = 'white' if cm[i, j] > cm.max() / 2 else 'black'
                ax.text(j, i, str(cm[i, j]),
                        ha='center', va='center',
                        fontsize=18, fontweight='bold', color=colour)
        plt.colorbar(im, ax=ax)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'confusion_matrices.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: outputs/confusion_matrices.png")

# ── 4. Chart 2: Three-model Accuracy Comparison ──────────────────────────────
def plot_accuracy_comparison(lr_model, rf_model, dt_model, X_test, y_test):
    lr_acc = accuracy_score(y_test, lr_model.predict(X_test)) * 100
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test)) * 100
    dt_acc = accuracy_score(y_test, dt_model.predict(X_test)) * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        ['Logistic\nRegression', 'Random\nForest', 'Decision\nTree'],
        [lr_acc, rf_acc, dt_acc],
        color=['#4C72B0', '#55A868', '#DD8452'],
        width=0.4, edgecolor='black'
    )
    for bar, val in zip(bars, [lr_acc, rf_acc, dt_acc]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f'{val:.2f}%',
                ha='center', va='bottom',
                fontsize=12, fontweight='bold')

    ax.set_ylim(70, 100)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'accuracy_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: outputs/accuracy_comparison.png")

# ── 5. Chart 3: Random Forest Built-in Feature Importance ────────────────────
def plot_rf_feature_importance(rf_model, X_test):
    importances = rf_model.feature_importances_
    features    = X_test.columns.tolist()

    # Sort descending
    indices = np.argsort(importances)[::-1]
    sorted_features    = [features[i]    for i in indices]
    sorted_importances = [importances[i] for i in indices]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        sorted_features[::-1],          # reverse so highest is at top
        sorted_importances[::-1],
        color='#4C72B0', edgecolor='black'
    )

    ax.set_xlabel('Feature Importance Score', fontsize=12)
    ax.set_title('Random Forest — Built-in Feature Importance\n(Mean Decrease in Impurity)',
                 fontsize=13, fontweight='bold')
    ax.xaxis.grid(True, linestyle='--', alpha=0.6)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'rf_feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: outputs/rf_feature_importance.png")

# ── 6. Chart 4: SHAP Beeswarm (both models) ──────────────────────────────────
def plot_beeswarm(shap_values, X_test, model_name):
    sv = shap_values[..., 1] if np.array(shap_values).ndim == 3 else shap_values
    fname = f"{model_name.lower().replace(' ', '_')}_shap_beeswarm.png"
    path  = os.path.join(OUTPUT_DIR, fname)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_test, plot_type='dot', show=False)
    plt.title(f'SHAP Beeswarm — {model_name}', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: outputs/{fname}")

# ── 7. Chart 5: SHAP Waterfall for student #0 (both models) ──────────────────
def plot_waterfall(shap_values, explainer, X_test, model_name, student_index=0):
    sv = shap_values[..., 1] if np.array(shap_values).ndim == 3 else shap_values
    base_val = (
        explainer.expected_value[1]
        if hasattr(explainer.expected_value, '__len__')
        else explainer.expected_value
    )
    explanation = shap.Explanation(
        values        = np.array(sv)[student_index],
        base_values   = base_val,
        data          = X_test.iloc[student_index].values,
        feature_names = X_test.columns.tolist()
    )
    fname = f"{model_name.lower().replace(' ', '_')}_shap_student_{student_index}.png"
    path  = os.path.join(OUTPUT_DIR, fname)

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, show=False)
    plt.title(f'SHAP Waterfall — Student #{student_index} ({model_name})',
              fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: outputs/{fname}")

# ── 8. Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    X_test, y_test, lr_model, rf_model, dt_model, \
        rf_shap, lr_shap, dt_shap, rf_exp, lr_exp, dt_exp = load_all()

    print("\nGenerating charts...")

    plot_confusion_matrices(lr_model, rf_model, dt_model, X_test, y_test)
    plot_accuracy_comparison(lr_model, rf_model, dt_model, X_test, y_test)
    plot_rf_feature_importance(rf_model, X_test)
    plot_beeswarm(rf_shap, X_test, "Random Forest")
    plot_beeswarm(lr_shap, X_test, "Logistic Regression")
    plot_beeswarm(dt_shap, X_test, "Decision Tree")
    plot_waterfall(rf_shap, rf_exp, X_test, "Random Forest")
    plot_waterfall(lr_shap, lr_exp, X_test, "Logistic Regression")
    plot_waterfall(dt_shap, dt_exp, X_test, "Decision Tree")

    print("\nAll visualisations complete!")
