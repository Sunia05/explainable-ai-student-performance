# Explainable AI for Student Performance Prediction
## MSc Data Science Minor Project Report

---

## Abstract

This project develops a machine learning system to predict student academic
performance (Pass or Fail) and explains the predictions using SHAP
(SHapley Additive exPlanations). Three classification models — Logistic
Regression, Decision Tree, and Random Forest — were trained on a dataset of
500 students containing academic, behavioural, and demographic features.
Random Forest achieved the highest accuracy of 96%. SHAP analysis revealed
that attendance percentage, average marks, and past failures are the most
influential predictors. An interactive web application was developed using
Streamlit, allowing educators to predict outcomes and understand the
reasoning behind each prediction.

---

## 1. Introduction

### 1.1 Background
Student academic failure is a significant challenge in educational institutions.
Early identification of at-risk students allows educators to intervene before
it is too late. Machine learning models can predict student outcomes with high
accuracy, but their "black box" nature makes them difficult to trust in
educational settings where decisions must be explainable.

### 1.2 Motivation
Explainable AI (XAI) bridges the gap between predictive accuracy and human
understanding. By using SHAP values, this project not only predicts whether a
student will pass or fail but also explains which factors contributed most to
that prediction — making the system useful for teachers, counsellors, and
education policymakers.

### 1.3 Objectives
1. Build a dataset of 500 students with realistic academic features
2. Train and compare three classification models
3. Apply SHAP to explain model predictions at both global and individual level
4. Deploy an interactive web application for real-world use

---

## 2. Dataset

### 2.1 Dataset Description
A synthetic dataset of 500 students was created with realistic patterns
(e.g. lower attendance correlates with higher failure rate). The dataset
contains 20 input features and 1 target variable.

### 2.2 Target Variable
- **Pass** — Average marks ≥ 40 AND attendance ≥ 60% AND failures < 2
- **Fail** — Otherwise

| Class | Count | Percentage |
|-------|-------|------------|
| Fail  | 263   | 52.6%      |
| Pass  | 237   | 47.4%      |

### 2.3 Features

| Feature | Type | Description |
|---------|------|-------------|
| attendance_pct | Numeric | Attendance percentage (40–100%) |
| math_marks | Numeric | Mathematics marks (0–100) |
| science_marks | Numeric | Science marks (0–100) |
| english_marks | Numeric | English marks (0–100) |
| hindi_marks | Numeric | Hindi marks (0–100) |
| social_marks | Numeric | Social Studies marks (0–100) |
| avg_marks | Numeric | Average of all subject marks |
| study_hours_per_day | Numeric | Daily study hours (0.5–8) |
| homework_completion | Numeric | Homework completion percentage |
| library_visits | Numeric | Monthly library visits |
| failures | Numeric | Number of past class failures |
| health | Numeric | Health rating (1=poor, 5=excellent) |
| age | Numeric | Student age (15–19) |
| gender | Categorical | Male / Female |
| extracurricular | Categorical | Yes / No |
| tuition | Categorical | Yes / No |
| internet_access | Categorical | Yes / No |
| parent_education | Categorical | Low / Medium / High |
| school_support | Categorical | Yes / No |
| family_support | Categorical | Yes / No |

### 2.4 Train/Test Split
- Training set: 400 students (80%)
- Test set: 100 students (20%)
- Stratified split to maintain class balance

---

## 3. Methodology

### 3.1 Data Preprocessing
1. **Loading** — Dataset loaded from CSV using Pandas
2. **Target encoding** — Pass = 1, Fail = 0
3. **Categorical encoding** — Label encoding applied to 7 categorical columns
4. **Train/test split** — 80/20 stratified split using scikit-learn

### 3.2 Models

#### 3.2.1 Logistic Regression
Logistic Regression is a linear classification model that estimates the
probability of a binary outcome. It is simple, fast, and interpretable.
A StandardScaler pipeline was used to normalise features before training.
- max_iter = 2000
- random_state = 42

#### 3.2.2 Decision Tree
A Decision Tree makes predictions by learning a series of if-else rules
from the training data. It is the most human-readable model — the full
decision path can be traced for any prediction.
- max_depth = 6 (to prevent overfitting)
- random_state = 42

#### 3.2.3 Random Forest
Random Forest is an ensemble method that builds 100 Decision Trees on
random subsets of the data and averages their predictions. It is more
robust and accurate than a single tree.
- n_estimators = 100
- random_state = 42

### 3.3 Explainability — SHAP
SHAP (SHapley Additive exPlanations) assigns each feature a value
representing its contribution to a specific prediction.

- **TreeExplainer** — used for Random Forest and Decision Tree (fast, exact)
- **LinearExplainer** — used for Logistic Regression

Three types of SHAP visualisations were generated:
1. **Summary Bar Plot** — Average feature importance across all students
2. **Beeswarm Plot** — Individual student-level feature contributions
3. **Waterfall Plot** — Explanation for a single student's prediction

---

## 4. Results

### 4.1 Model Accuracy

| Model | Accuracy | Precision (Fail) | Recall (Fail) | F1 (Fail) |
|-------|----------|-----------------|---------------|-----------|
| Logistic Regression | 80.00% | 0.88 | 0.72 | 0.79 |
| Decision Tree | 83.00% | 0.85 | 0.83 | 0.84 |
| **Random Forest** | **96.00%** | **0.96** | **0.96** | **0.96** |

Random Forest significantly outperforms the other two models on all metrics.

### 4.2 Confusion Matrix Analysis

**Random Forest (best model):**
```
                  Predicted FAIL   Predicted PASS
  Actual FAIL          51               2
  Actual PASS           2              45
```
- 51 out of 53 failing students correctly identified
- Only 2 false negatives (failing students missed)
- Only 2 false positives (passing students wrongly flagged)

### 4.3 SHAP Feature Importance (Random Forest)

The top 5 most influential features identified by SHAP:

| Rank | Feature | Importance | Interpretation |
|------|---------|------------|----------------|
| 1 | avg_marks | Highest | Average marks is the strongest predictor |
| 2 | attendance_pct | High | Low attendance strongly predicts failure |
| 3 | failures | High | Past failures increase fail risk significantly |
| 4 | study_hours_per_day | Medium | More study hours → better outcomes |
| 5 | homework_completion | Medium | Completing homework correlates with passing |

### 4.4 Key Findings from SHAP

1. **Average marks** is the single most important predictor — students with
   avg_marks below 40 are almost always predicted to fail
2. **Attendance** below 60% is a strong fail indicator regardless of marks
3. **Past failures** compound the risk — a student with 2+ previous failures
   has a significantly higher chance of failing again
4. **Study hours** and **homework completion** are positively correlated
   with passing but have less impact than marks and attendance
5. Demographic features (gender, age) have minimal predictive impact,
   suggesting the model focuses on academic behaviour rather than background

---

## 5. Web Application

A Streamlit web application was developed with six pages:

| Page | Description |
|------|-------------|
| 🏠 Home | Project overview, feature list, model summary |
| 🔍 Predict a Student | Select any test student, see prediction + SHAP waterfall |
| 🎛️ What-If Tool | Manually set student details, get instant predictions |
| 📊 Model Comparison | Compare all 3 models with confusion matrices |
| 📈 Feature Importance | SHAP summary and beeswarm plots |
| 📋 Dataset Explorer | Browse and filter all 500 students |

The What-If Tool is particularly valuable for educators — they can simulate
"what if this student improves their attendance to 80%?" and immediately
see how the prediction changes.

---

## 6. Discussion

### 6.1 Why Random Forest Performs Best
Random Forest combines 100 decision trees, each trained on a slightly
different random subset of the data. This reduces overfitting and variance.
The ensemble approach makes it robust to noisy or missing patterns that
would mislead a single Decision Tree or linear model.

### 6.2 Importance of Explainability
A 96% accurate model that cannot explain its decisions has limited value
in education. SHAP makes the model trustworthy by showing teachers exactly
why a student was predicted to fail — enabling targeted interventions
(e.g. improving attendance, providing tuition support).

### 6.3 Limitations
1. **Synthetic data** — The dataset was generated programmatically.
   Real school data would produce more reliable and generalisable models.
2. **Static prediction** — The model predicts at a single point in time.
   A longitudinal model tracking students over time would be more useful.
3. **Binary outcome** — Pass/Fail is a simplification. Predicting grade
   bands (A/B/C/D/F) would provide more nuanced guidance.
4. **Class imbalance** — The dataset has slightly more fail cases (52.6%)
   which could bias predictions toward fail.

### 6.4 Future Work
1. Collect and use real anonymised student data from schools/colleges
2. Add a longitudinal component — track the same student across terms
3. Extend to multi-class prediction (grade bands)
4. Integrate with school management systems for automated early warnings
5. Add fairness analysis — ensure model is not biased by gender or
   socioeconomic background

---

## 7. Conclusion

This project successfully demonstrates the application of Explainable AI
to student performance prediction. Three machine learning models were
trained and evaluated, with Random Forest achieving 96% accuracy on the
test set. SHAP analysis provided transparent, interpretable explanations
identifying attendance, average marks, and past failures as the key
predictors of student outcomes.

The interactive Streamlit web application makes the system accessible to
non-technical users such as teachers and counsellors. The What-If Tool
enables scenario planning — educators can explore how changes in student
behaviour (more study hours, better attendance) would affect predicted
outcomes.

This project demonstrates that machine learning can be both accurate and
explainable — a critical requirement for AI systems in high-stakes
domains like education.

---

## 8. References

1. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting
   model predictions. *Advances in Neural Information Processing Systems*, 30.

2. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

3. Cortez, P., & Silva, A. (2008). Using data mining to predict secondary
   school student performance. *EUROSIS*.

4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.

5. Streamlit Inc. (2024). Streamlit — The fastest way to build data apps.
   https://streamlit.io

---

## Appendix — How to Run the Project

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run all scripts
```bash
python data/generate_dataset.py
python src/preprocess.py
python src/train.py
python src/explain.py
python src/visualise.py
```

### Launch web app
```bash
streamlit run app/app.py
```

### GitHub Repository
https://github.com/Sunia05/explainable-ai-student-performance

### Live Web Application
https://sunia-xai-student.streamlit.app
(Replace with your actual Streamlit URL after deployment)

---

*Report prepared for MSc Data Science Minor Project*
*Tools used: Python, Pandas, NumPy, Scikit-learn, SHAP, Matplotlib, Streamlit*
