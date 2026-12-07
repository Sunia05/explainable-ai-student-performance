"""
explain.py
----------
Uses SHAP to explain predictions from both the Random Forest and
Logistic Regression models. Generates and saves:
  - Summary bar plot       (overall feature importance)
  - Beeswarm plot          (how each feature affects predictions)
  - Single-student plot    (why one specific student got their prediction)
  - Saves shap_values to disk for use in the Streamlit app
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import shap

# ── 1. Paths ──────────────────────────────────────────────────────────────────
DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 2. Load data and models ───────────────────────────────────────────────────
def load(name, folder=DATA_DIR):
    with open(os.path.join(folder, name), 'rb') as f:
        return pickle.load(f)

def load_all():
    X_train = load('X_train.pkl')
    X_test  = load('X_test.pkl')
    y_test  = load('y_test.pkl')
    rf_model = load('random_forest.pkl',       folder=OUTPUT_DIR)
    lr_model = load('logistic_regression.pkl', folder=OUTPUT_DIR)
    dt_model = load('decision_tree.pkl',       folder=OUTPUT_DIR)
    print("Models and data loaded.")
    return X_train, X_test, y_test, rf_model, lr_model, dt_model

# ── 3. SHAP for Random Forest (TreeExplainer — fast and exact) ────────────────
def explain_random_forest(rf_model, X_train, X_test):
    print("\nComputing SHAP values for Random Forest...")
    explainer   = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_test)

    # shap_values is a list: [FAIL class, PASS class]
    # We use index 1 = PASS class (probability of passing)
    sv_pass = shap_values[..., 1] if shap_values.ndim == 3 else shap_values[1]

    print(f"  SHAP values shape: {np.array(sv_pass).shape}")
    return explainer, shap_values, sv_pass

# ── 4. SHAP for Logistic Regression (LinearExplainer) ────────────────────────
def explain_logistic_regression(lr_model, X_train, X_test):
    print("\nComputing SHAP values for Logistic Regression...")
    # If model is a Pipeline, extract the scaler and LR step separately
    from sklearn.pipeline import Pipeline
    if isinstance(lr_model, Pipeline):
        scaler    = lr_model[:-1]          # all steps except last
        lr_step   = lr_model[-1]           # just the LogisticRegression
        X_train_t = scaler.transform(X_train)
        X_test_t  = scaler.transform(X_test)
        import pandas as pd
        X_train_t = pd.DataFrame(X_train_t, columns=X_train.columns)
        X_test_t  = pd.DataFrame(X_test_t,  columns=X_test.columns)
    else:
        lr_step   = lr_model
        X_train_t = X_train
        X_test_t  = X_test

    explainer   = shap.LinearExplainer(lr_step, X_train_t)
    shap_values = explainer.shap_values(X_test_t)
    print(f"  SHAP values shape: {np.array(shap_values).shape}")
    # Return X_test_t so plots use the scaled version
    return explainer, shap_values, X_test_t

# ── 5. Plot: Summary bar chart ────────────────────────────────────────────────
def plot_summary_bar(sv_pass, X_test, model_name):
    """
    Bar chart showing the average impact of each feature across all students.
    Longer bar = more important feature overall.
    """
    filename = f"{model_name.lower().replace(' ', '_')}_shap_bar.png"
    path     = os.path.join(OUTPUT_DIR, filename)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_pass, X_test, plot_type='bar', show=False)
    plt.title(f'SHAP Feature Importance — {model_name}', fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: outputs/{filename}")

# ── 6. Plot: Beeswarm plot ────────────────────────────────────────────────────
def plot_beeswarm(sv_pass, X_test, model_name):
    """
    Each dot is one student.
    - Colour shows whether the feature value was high (red) or low (blue)
    - Position on x-axis shows whether it pushed toward Pass or Fail
    """
    filename = f"{model_name.lower().replace(' ', '_')}_shap_beeswarm.png"
    path     = os.path.join(OUTPUT_DIR, filename)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv_pass, X_test, plot_type='dot', show=False)
    plt.title(f'SHAP Beeswarm Plot — {model_name}', fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: outputs/{filename}")

# ── 7. Plot: Single-student waterfall ─────────────────────────────────────────
def plot_single_student(explainer, shap_values, X_test, student_index, model_name):
    """
    Shows exactly why the model gave a specific prediction for one student.
    Red bars push toward Fail, blue bars push toward Pass.
    """
    filename = f"{model_name.lower().replace(' ', '_')}_shap_student_{student_index}.png"
    path     = os.path.join(OUTPUT_DIR, filename)

    sv_pass = shap_values[..., 1] if np.array(shap_values).ndim == 3 else shap_values

    # Build a SHAP Explanation object for the waterfall plot
    base_val = (
        explainer.expected_value[1]
        if hasattr(explainer.expected_value, '__len__')
        else explainer.expected_value
    )
    explanation = shap.Explanation(
        values    = np.array(sv_pass)[student_index],
        base_values = base_val,
        data      = X_test.iloc[student_index].values,
        feature_names = X_test.columns.tolist()
    )

    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation, show=False)
    plt.title(f'SHAP — Student #{student_index} Explanation ({model_name})', fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: outputs/{filename}")

# ── 8. Save SHAP values for the Streamlit app ─────────────────────────────────
def save_shap_values(shap_values, explainer, name):
    sv_path  = os.path.join(OUTPUT_DIR, f'{name}_shap_values.pkl')
    exp_path = os.path.join(OUTPUT_DIR, f'{name}_explainer.pkl')
    with open(sv_path, 'wb') as f:
        pickle.dump(shap_values, f)
    with open(exp_path, 'wb') as f:
        pickle.dump(explainer, f)
    print(f"  Saved SHAP values and explainer for {name}")

# ── 9. Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    X_train, X_test, y_test, rf_model, lr_model, dt_model = load_all()

    # ── Random Forest SHAP ──
    print("\n=== Random Forest ===")
    rf_explainer, rf_shap_values, rf_sv_pass = explain_random_forest(
        rf_model, X_train, X_test
    )
    plot_summary_bar(rf_sv_pass,  X_test, "Random Forest")
    plot_beeswarm(rf_sv_pass,     X_test, "Random Forest")
    plot_single_student(rf_explainer, rf_shap_values, X_test,
                        student_index=0, model_name="Random Forest")
    save_shap_values(rf_shap_values, rf_explainer, 'random_forest')

    # ── Decision Tree SHAP ──
    print("\n=== Decision Tree ===")
    dt_explainer, dt_shap_values, dt_sv_pass = explain_random_forest(
        dt_model, X_train, X_test   # TreeExplainer works for DT too
    )
    plot_summary_bar(dt_sv_pass,  X_test, "Decision Tree")
    plot_beeswarm(dt_sv_pass,     X_test, "Decision Tree")
    plot_single_student(dt_explainer, dt_shap_values, X_test,
                        student_index=0, model_name="Decision Tree")
    save_shap_values(dt_shap_values, dt_explainer, 'decision_tree')

    # ── Logistic Regression SHAP ──
    print("\n=== Logistic Regression ===")
    lr_explainer, lr_shap_values, lr_X_test = explain_logistic_regression(
        lr_model, X_train, X_test
    )
    plot_summary_bar(lr_shap_values, lr_X_test, "Logistic Regression")
    plot_beeswarm(lr_shap_values,    lr_X_test, "Logistic Regression")
    plot_single_student(lr_explainer, lr_shap_values, lr_X_test,
                        student_index=0, model_name="Logistic Regression")
    save_shap_values(lr_shap_values, lr_explainer, 'logistic_regression')

    print("\nSHAP explanation complete!")
