"""
app.py  —  Explainable AI for Student Performance Prediction
MSc Data Science Minor Project
Run:  streamlit run app/app.py
"""

import os, sys, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import streamlit as st
from sklearn.pipeline import Pipeline

ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR   = os.path.join(ROOT, 'data')
OUTPUT_DIR = os.path.join(ROOT, 'outputs')
sys.path.insert(0, os.path.join(ROOT, 'src'))

# ── Auto-setup: run pipeline if model files are missing ──────────────────────
def _needs_setup():
    needed = [
        os.path.join(DATA_DIR,   'y_train.pkl'),
        os.path.join(OUTPUT_DIR, 'random_forest.pkl'),
        os.path.join(OUTPUT_DIR, 'random_forest_explainer.pkl'),
    ]
    return any(not os.path.exists(p) for p in needed)

if _needs_setup():
    import preprocess, train, explain as _explain
    st.info("⏳ First-time setup: training models and computing SHAP values… (takes ~1 min)")
    # preprocess
    df = preprocess.load_data()
    df, lm = preprocess.encode(df)
    Xtr, Xte, ytr, yte = preprocess.split(df)
    preprocess.save(Xtr, Xte, ytr, yte, lm)
    # train
    X_train, X_test, y_train, y_test = train.load_splits()
    lr = train.train_logistic_regression(X_train, y_train)
    rf = train.train_random_forest(X_train, y_train)
    dt = train.train_decision_tree(X_train, y_train)
    train.save_model(lr, 'logistic_regression.pkl')
    train.save_model(rf, 'random_forest.pkl')
    train.save_model(dt, 'decision_tree.pkl')
    # explain
    X_train2, X_test2, _, _ = train.load_splits()
    rf_exp, rf_sv, _ = _explain.explain_random_forest(rf, X_train2, X_test2)
    _explain.save_shap_values(rf_sv, rf_exp, 'random_forest')
    dt_exp, dt_sv, _ = _explain.explain_random_forest(dt, X_train2, X_test2)
    _explain.save_shap_values(dt_sv, dt_exp, 'decision_tree')
    lr_exp, lr_sv, lr_Xte = _explain.explain_logistic_regression(lr, X_train2, X_test2)
    _explain.save_shap_values(lr_sv, lr_exp, 'logistic_regression')
    st.rerun()

st.set_page_config(page_title="XAI Student App", page_icon="🎓", layout="wide")

# ── Load everything once ──────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    def ld(name, folder=DATA_DIR):
        with open(os.path.join(folder, name), 'rb') as f:
            return pickle.load(f)

    X_test    = ld('X_test.pkl')
    y_test    = ld('y_test.pkl')
    label_map = ld('label_map.pkl')
    lr_model  = ld('logistic_regression.pkl', folder=OUTPUT_DIR)
    rf_model  = ld('random_forest.pkl',       folder=OUTPUT_DIR)
    dt_model  = ld('decision_tree.pkl',       folder=OUTPUT_DIR)
    rf_exp    = ld('random_forest_explainer.pkl',         folder=OUTPUT_DIR)
    lr_exp    = ld('logistic_regression_explainer.pkl',   folder=OUTPUT_DIR)
    dt_exp    = ld('decision_tree_explainer.pkl',         folder=OUTPUT_DIR)
    rf_shap   = ld('random_forest_shap_values.pkl',       folder=OUTPUT_DIR)
    lr_shap   = ld('logistic_regression_shap_values.pkl', folder=OUTPUT_DIR)
    dt_shap   = ld('decision_tree_shap_values.pkl',       folder=OUTPUT_DIR)

    # Scaled X_test for LR SHAP
    if isinstance(lr_model, Pipeline):
        scaler    = lr_model[:-1]
        X_test_lr = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    else:
        X_test_lr = X_test

    return (X_test, X_test_lr, y_test, label_map,
            lr_model, rf_model, dt_model,
            rf_exp, lr_exp, dt_exp,
            rf_shap, lr_shap, dt_shap)

(X_test, X_test_lr, y_test, label_map,
 lr_model, rf_model, dt_model,
 rf_exp, lr_exp, dt_exp,
 rf_shap, lr_shap, dt_shap) = load_all()

@st.cache_data
def load_raw():
    return pd.read_csv(os.path.join(DATA_DIR, 'student_data.csv'))
raw_df = load_raw()

FEATURES = X_test.columns.tolist()

# ── Helpers ───────────────────────────────────────────────────────────────────
def make_waterfall(sv, explainer, X, idx, model_name):
    arr = np.array(sv)
    vals = arr[..., 1][idx] if arr.ndim == 3 else arr[idx]
    base = (explainer.expected_value[1]
            if hasattr(explainer.expected_value, '__len__')
            else explainer.expected_value)
    exp = shap.Explanation(
        values=vals, base_values=base,
        data=X.iloc[idx].values, feature_names=X.columns.tolist()
    )
    fig, _ = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(exp, show=False)
    plt.title(f'SHAP — Why did {model_name} predict this?', fontsize=11)
    plt.tight_layout()
    return fig

def make_waterfall_from_row(sv_row, explainer, row_values, feature_names, model_name):
    base = (explainer.expected_value[1]
            if hasattr(explainer.expected_value, '__len__')
            else explainer.expected_value)
    exp = shap.Explanation(
        values=sv_row, base_values=base,
        data=row_values, feature_names=feature_names
    )
    fig, _ = plt.subplots(figsize=(9, 5))
    shap.plots.waterfall(exp, show=False)
    plt.title(f'SHAP — {model_name} Explanation', fontsize=11)
    plt.tight_layout()
    return fig

def make_summary_bar(sv, X, model_name):
    arr = np.array(sv)
    vals = arr[..., 1] if arr.ndim == 3 else arr
    fig, _ = plt.subplots(figsize=(8, 6))
    shap.summary_plot(vals, X, plot_type='bar', show=False)
    plt.title(f'Feature Importance — {model_name}', fontsize=11)
    plt.tight_layout()
    return fig

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🎓 XAI Student App")
st.sidebar.markdown("**MSc Data Science Minor Project**")
st.sidebar.divider()
page = st.sidebar.radio("Navigate", [
    "🏠 Home",
    "🔍 Predict a Student",
    "🎛️ What-If Tool",
    "📊 Model Comparison",
    "📈 Feature Importance",
    "📋 Dataset Explorer"
])

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.title("🎓 Explainable AI — Student Performance Prediction")
    st.markdown("Predict whether a student will **Pass or Fail** and understand *why* using SHAP.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Students",     "500")
    c2.metric("Features",     "20")
    c3.metric("Models",       "3")
    c4.metric("Best Model",   "Random Forest")
    c5.metric("Best Accuracy","96.00%")

    st.divider()
    st.subheader("📌 All Features")
    fdf = pd.DataFrame({
        'Feature'    : FEATURES,
        'Description': [
            'Student age','Gender','Attendance %','Daily study hours',
            'Maths marks','Science marks','English marks','Hindi marks',
            'Social Studies marks','Average marks','Homework completion %',
            'Library visits/month','Past failures','Extracurricular (Yes/No)',
            'Private tuition (Yes/No)','Internet at home (Yes/No)',
            'Parent education level','Health rating 1–5',
            'School support (Yes/No)','Family support (Yes/No)'
        ]
    })
    st.dataframe(fdf, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📊 Model Summary")
    mdf = pd.DataFrame({
        'Model'   : ['Logistic Regression','Random Forest','Decision Tree'],
        'Accuracy': ['80.00%','96.00%','83.00%'],
        'Type'    : ['Linear','Ensemble (100 trees)','Single tree (depth 6)'],
        'Best for': ['Simple baseline','Best predictions','Human-readable rules']
    })
    st.dataframe(mdf, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT A STUDENT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict a Student":
    st.title("🔍 Predict a Student's Outcome")

    idx = st.slider("Select student (from test set)", 0, len(X_test)-1, 0)
    raw = raw_df.iloc[idx]
    actual_icon = "✅ Pass" if raw['result'] == 'Pass' else "❌ Fail"

    st.subheader(f"Student #{idx}  —  ID: {raw['student_id']}")
    st.markdown(f"**Actual Result:** {actual_icon}")

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Attendance",    f"{raw['attendance_pct']}%")
    c2.metric("Avg Marks",     f"{raw['avg_marks']}")
    c3.metric("Study Hrs/Day", f"{raw['study_hours_per_day']}")
    c4.metric("Failures",      int(raw['failures']))
    c5.metric("Homework",      f"{raw['homework_completion']}%")

    # Subject marks chart
    st.subheader("📚 Subject-wise Marks")
    subjects = ['math_marks','science_marks','english_marks','hindi_marks','social_marks']
    marks    = [raw[s] for s in subjects]
    labels   = ['Maths','Science','English','Hindi','Social']
    colors   = ['#4C72B0' if m >= 40 else '#C44E52' for m in marks]
    fig, ax  = plt.subplots(figsize=(8,3))
    ax.bar(labels, marks, color=colors, edgecolor='black')
    ax.axhline(40, color='red', linestyle='--', linewidth=1.2, label='Pass mark (40)')
    for i, (l, v) in enumerate(zip(labels, marks)):
        ax.text(i, v+1, str(v), ha='center', fontsize=10, fontweight='bold')
    ax.set_ylim(0,110); ax.set_ylabel('Marks')
    ax.set_title('Subject Marks  (Red bar = below pass mark)')
    ax.legend(); plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.divider()
    st.subheader("🤖 Predictions from All 3 Models")

    for model, name, sv, exp, X_use in [
        (lr_model,"Logistic Regression", lr_shap, lr_exp, X_test_lr),
        (rf_model,"Random Forest",       rf_shap, rf_exp, X_test),
        (dt_model,"Decision Tree",       dt_shap, dt_exp, X_test),
    ]:
        prob  = model.predict_proba(X_test.iloc[idx].values.reshape(1,-1))[0]
        pred  = model.predict(X_test.iloc[idx].values.reshape(1,-1))[0]
        label = "✅ PASS" if pred==1 else "❌ FAIL"
        conf  = prob[pred]*100

        with st.expander(f"{name}  →  {label}  ({conf:.1f}% confident)", expanded=True):
            col1, col2 = st.columns([1,2])
            with col1:
                if pred==1: st.success(f"**{label}**")
                else:       st.error(f"**{label}**")
                st.markdown(f"Pass: `{prob[1]*100:.1f}%`")
                st.markdown(f"Fail: `{prob[0]*100:.1f}%`")
            with col2:
                fig = make_waterfall(sv, exp, X_use, idx, name)
                st.pyplot(fig); plt.close()

    with st.expander("📋 All features for this student"):
        st.dataframe(
            pd.DataFrame({'Feature': raw.index, 'Value': raw.values}).reset_index(drop=True),
            use_container_width=True
        )

# ══════════════════════════════════════════════════════════════════════════════
# WHAT-IF TOOL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎛️ What-If Tool":
    st.title("🎛️ What-If Tool")
    st.markdown(
        "Manually set any student's details and instantly see what all 3 models predict. "
        "Great for exploring *'what if this student studied more?'*"
    )

    st.subheader("Set Student Profile")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**📋 Personal Details**")
        age    = st.slider("Age", 15, 19, 17)
        gender = st.selectbox("Gender", ["Male", "Female"])
        health = st.slider("Health (1=Poor, 5=Excellent)", 1, 5, 3)
        parent_edu = st.selectbox("Parent Education", ["Low","Medium","High"])
        internet   = st.selectbox("Internet Access", ["Yes","No"])
        tuition    = st.selectbox("Private Tuition", ["Yes","No"])
        extracurr  = st.selectbox("Extracurricular", ["Yes","No"])
        school_sup = st.selectbox("School Support",  ["Yes","No"])
        family_sup = st.selectbox("Family Support",  ["Yes","No"])

    with c2:
        st.markdown("**📚 Academic Details**")
        attendance   = st.slider("Attendance (%)",          40, 100, 75)
        study_hrs    = st.slider("Study Hours/Day",         1,  8,   3)
        math_m       = st.slider("Maths Marks",             0,  100, 55)
        science_m    = st.slider("Science Marks",           0,  100, 55)
        english_m    = st.slider("English Marks",           0,  100, 55)
        hindi_m      = st.slider("Hindi Marks",             0,  100, 55)
        social_m     = st.slider("Social Studies Marks",    0,  100, 55)
        homework     = st.slider("Homework Completion (%)", 0,  100, 60)
        library_v    = st.slider("Library Visits/Month",    0,  14,  3)
        failures     = st.slider("Past Failures",           0,  3,   0)

    avg_m = round((math_m + science_m + english_m + hindi_m + social_m) / 5, 1)
    st.info(f"📊 Calculated Average Marks: **{avg_m}**")

    # Encode inputs the same way as training
    def encode_val(col, val):
        if col in label_map:
            return label_map[col].get(val, 0)
        return val

    input_dict = {
        'age'                : age,
        'gender'             : encode_val('gender',           gender),
        'attendance_pct'     : attendance,
        'study_hours_per_day': study_hrs,
        'math_marks'         : math_m,
        'science_marks'      : science_m,
        'english_marks'      : english_m,
        'hindi_marks'        : hindi_m,
        'social_marks'       : social_m,
        'avg_marks'          : avg_m,
        'homework_completion': homework,
        'library_visits'     : library_v,
        'failures'           : failures,
        'extracurricular'    : encode_val('extracurricular',  extracurr),
        'tuition'            : encode_val('tuition',          tuition),
        'internet_access'    : encode_val('internet_access',  internet),
        'parent_education'   : encode_val('parent_education', parent_edu),
        'health'             : health,
        'school_support'     : encode_val('school_support',   school_sup),
        'family_support'     : encode_val('family_support',   family_sup),
    }

    input_df  = pd.DataFrame([input_dict])[FEATURES]
    input_arr = input_df.values

    st.divider()
    st.subheader("🤖 Predictions")

    col1, col2, col3 = st.columns(3)
    for col, model, name in [
        (col1, lr_model, "Logistic Regression"),
        (col2, rf_model, "Random Forest"),
        (col3, dt_model, "Decision Tree"),
    ]:
        prob  = model.predict_proba(input_arr)[0]
        pred  = model.predict(input_arr)[0]
        label = "✅ PASS" if pred==1 else "❌ FAIL"
        conf  = prob[pred]*100
        with col:
            st.markdown(f"### {name}")
            if pred==1: st.success(f"**{label}** — {conf:.1f}%")
            else:       st.error(f"**{label}** — {conf:.1f}%")
            st.markdown(f"Pass: `{prob[1]*100:.1f}%`  |  Fail: `{prob[0]*100:.1f}%`")

    st.divider()
    st.subheader("🔍 SHAP Explanation — Why Random Forest predicted this")
    st.markdown("Which features pushed this student toward Pass or Fail?")

    # Compute SHAP for the custom input using Random Forest
    rf_exp_new   = shap.TreeExplainer(rf_model)
    sv_new       = rf_exp_new.shap_values(input_df)
    sv_row       = sv_new[..., 1][0] if np.array(sv_new).ndim == 3 else sv_new[0]
    base_val_new = (rf_exp_new.expected_value[1]
                    if hasattr(rf_exp_new.expected_value, '__len__')
                    else rf_exp_new.expected_value)
    exp_new = shap.Explanation(
        values=sv_row, base_values=base_val_new,
        data=input_df.iloc[0].values, feature_names=FEATURES
    )
    fig, _ = plt.subplots(figsize=(9,5))
    shap.plots.waterfall(exp_new, show=False)
    plt.title("SHAP — Random Forest Explanation for This Student", fontsize=11)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Subject marks chart for what-if student
    st.subheader("📚 Subject Marks Preview")
    s_labels = ['Maths','Science','English','Hindi','Social']
    s_marks  = [math_m, science_m, english_m, hindi_m, social_m]
    s_colors = ['#4C72B0' if m >= 40 else '#C44E52' for m in s_marks]
    fig, ax  = plt.subplots(figsize=(7,3))
    ax.bar(s_labels, s_marks, color=s_colors, edgecolor='black')
    ax.axhline(40, color='red', linestyle='--', linewidth=1.2, label='Pass mark')
    for i,(l,v) in enumerate(zip(s_labels,s_marks)):
        ax.text(i, v+1, str(v), ha='center', fontsize=10, fontweight='bold')
    ax.set_ylim(0,110); ax.legend(); plt.tight_layout()
    st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Model Comparison":
    st.title("📊 Model Comparison")
    from sklearn.metrics import accuracy_score, classification_report

    lr_acc = accuracy_score(y_test, lr_model.predict(X_test)) * 100
    rf_acc = accuracy_score(y_test, rf_model.predict(X_test)) * 100
    dt_acc = accuracy_score(y_test, dt_model.predict(X_test)) * 100

    c1,c2,c3 = st.columns(3)
    c1.metric("Logistic Regression", f"{lr_acc:.2f}%")
    c2.metric("Random Forest",       f"{rf_acc:.2f}%", delta=f"{rf_acc-lr_acc:+.2f}% vs LR")
    c3.metric("Decision Tree",       f"{dt_acc:.2f}%", delta=f"{dt_acc-lr_acc:+.2f}% vs LR")

    st.divider()
    st.subheader("Accuracy Comparison")
    st.image(os.path.join(OUTPUT_DIR,'accuracy_comparison.png'), use_container_width=True)

    st.divider()
    st.subheader("Confusion Matrices")
    st.markdown("""
    - **Top-left**: Correctly predicted Fail ✅
    - **Bottom-right**: Correctly predicted Pass ✅
    - **Top-right**: Predicted Pass but actually Failed ❌
    - **Bottom-left**: Predicted Fail but actually Passed ❌
    """)
    st.image(os.path.join(OUTPUT_DIR,'confusion_matrices.png'), use_container_width=True)

    st.divider()
    st.subheader("Classification Reports")
    c1,c2,c3 = st.columns(3)
    for col, model, name in [
        (c1,lr_model,"Logistic Regression"),
        (c2,rf_model,"Random Forest"),
        (c3,dt_model,"Decision Tree"),
    ]:
        with col:
            st.markdown(f"**{name}**")
            st.code(classification_report(y_test, model.predict(X_test),
                                          target_names=['Fail','Pass']))

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Feature Importance":
    st.title("📈 Feature Importance")

    model_choice = st.radio(
        "Select model",
        ["Random Forest","Logistic Regression","Decision Tree"],
        horizontal=True
    )
    sv_map = {
        "Random Forest"      : (rf_shap, X_test),
        "Logistic Regression": (lr_shap, X_test_lr),
        "Decision Tree"      : (dt_shap, X_test),
    }
    sv, X_use = sv_map[model_choice]

    st.subheader(f"SHAP Summary Bar — {model_choice}")
    fig = make_summary_bar(sv, X_use, model_choice)
    st.pyplot(fig); plt.close()

    st.divider()
    st.subheader(f"SHAP Beeswarm — {model_choice}")
    st.markdown("Each dot = one student. **Red** = high value, **Blue** = low.  "
                "Right = pushes toward **Pass**, Left = pushes toward **Fail**.")
    fname = f"{model_choice.lower().replace(' ','_')}_shap_beeswarm.png"
    st.image(os.path.join(OUTPUT_DIR, fname), use_container_width=True)

    if model_choice == "Random Forest":
        st.divider()
        st.subheader("Random Forest Built-in Feature Importance")
        st.image(os.path.join(OUTPUT_DIR,'rf_feature_importance.png'),
                 use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Dataset Explorer":
    st.title("📋 Dataset Explorer")
    st.markdown("Browse all 500 students. Use filters to narrow down.")

    c1,c2,c3 = st.columns(3)
    res_f = c1.selectbox("Result", ["All","Pass","Fail"])
    gen_f = c2.selectbox("Gender", ["All","Male","Female"])
    att_f = c3.slider("Min Attendance %", 40, 100, 40)

    filtered = raw_df.copy()
    if res_f != "All": filtered = filtered[filtered['result']==res_f]
    if gen_f != "All": filtered = filtered[filtered['gender']==gen_f]
    filtered = filtered[filtered['attendance_pct'] >= att_f]

    st.markdown(f"Showing **{len(filtered)}** students")
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True, height=400)

    st.divider()
    if len(filtered) > 0:
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Avg Attendance",  f"{filtered['attendance_pct'].mean():.1f}%")
        c2.metric("Avg Marks",       f"{filtered['avg_marks'].mean():.1f}")
        c3.metric("Avg Study Hrs",   f"{filtered['study_hours_per_day'].mean():.1f}")
        c4.metric("Pass Rate",
                  f"{(filtered['result']=='Pass').sum()/len(filtered)*100:.1f}%")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center;color:grey;font-size:12px;'>"
    "MSc Data Science Minor Project · Explainable AI for Student Performance Prediction"
    "</div>",
    unsafe_allow_html=True
)
