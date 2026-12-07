# 🎓 Explainable AI for Student Performance Prediction
**MSc Data Science Minor Project**

## Overview
This project predicts whether a student will **Pass or Fail** using three machine learning models and explains every prediction using **SHAP (SHapley Additive exPlanations)**.

## Models Used
| Model | Accuracy |
|---|---|
| Logistic Regression | 80.00% |
| Decision Tree | 83.00% |
| Random Forest | **96.00%** ✅ Best |

## Features in Dataset (20 features, 500 students)
- Attendance percentage
- Subject marks: Maths, Science, English, Hindi, Social Studies
- Average marks, Homework completion
- Study hours per day, Library visits
- Past failures, Health rating
- Extracurricular, Tuition, Internet access
- Parent education, School/Family support

## Project Structure
```
EXPLAINABLE_AI/
├── data/
│   ├── generate_dataset.py   ← Generate synthetic dataset
│   └── student_data.csv      ← 500 student records
├── src/
│   ├── preprocess.py         ← Data cleaning & encoding
│   ├── train.py              ← Train LR, RF, DT models
│   ├── explain.py            ← SHAP explainability
│   └── visualise.py          ← Generate all charts
├── outputs/                  ← Saved charts & models
├── app/
│   └── app.py                ← Streamlit web app
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate dataset
```bash
python data/generate_dataset.py
```

### 3. Run all scripts in order
```bash
python src/preprocess.py
python src/train.py
python src/explain.py
python src/visualise.py
```

### 4. Launch the web app
```bash
streamlit run app/app.py
```
Then open: http://localhost:8501

## App Pages
- 🏠 **Home** — Project overview and feature list
- 🔍 **Predict a Student** — Pick any test student, see prediction + SHAP explanation
- 🎛️ **What-If Tool** — Set custom student details and see instant predictions
- 📊 **Model Comparison** — Compare all 3 models
- 📈 **Feature Importance** — SHAP charts for each model
- 📋 **Dataset Explorer** — Browse and filter all 500 students

## Tech Stack
Python · Pandas · NumPy · Scikit-learn · SHAP · Matplotlib · Streamlit
