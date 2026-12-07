"""
preprocess.py
-------------
Loads the new student dataset, encodes categorical columns,
and splits into train/test sets.
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split

# ── 1. Paths ──────────────────────────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'student_data.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')

# ── 2. Features and target ────────────────────────────────────────────────────
FEATURES = [
    'age', 'gender', 'attendance_pct', 'study_hours_per_day',
    'math_marks', 'science_marks', 'english_marks', 'hindi_marks',
    'social_marks', 'avg_marks', 'homework_completion', 'library_visits',
    'failures', 'extracurricular', 'tuition', 'internet_access',
    'parent_education', 'health', 'school_support', 'family_support'
]
TARGET = 'result'

# ── 3. Load ───────────────────────────────────────────────────────────────────
def load_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Pass: {(df[TARGET]=='Pass').sum()}  |  Fail: {(df[TARGET]=='Fail').sum()}")
    return df

# ── 4. Encode categorical columns ─────────────────────────────────────────────
def encode(df):
    df = df.copy()
    cat_cols = df[FEATURES].select_dtypes(include='str').columns.tolist()
    print(f"Encoding: {cat_cols}")

    label_map = {}
    for col in cat_cols:
        vals = sorted(df[col].unique())
        mapping = {v: i for i, v in enumerate(vals)}
        df[col] = df[col].map(mapping)
        label_map[col] = mapping

    # Encode target: Pass=1, Fail=0
    df[TARGET] = (df[TARGET] == 'Pass').astype(int)
    return df, label_map

# ── 5. Split ──────────────────────────────────────────────────────────────────
def split(df):
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test

# ── 6. Save ───────────────────────────────────────────────────────────────────
def save(X_train, X_test, y_train, y_test, label_map):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name, obj in [('X_train', X_train), ('X_test', X_test),
                      ('y_train', y_train), ('y_test', y_test),
                      ('label_map', label_map)]:
        with open(os.path.join(OUTPUT_DIR, f'{name}.pkl'), 'wb') as f:
            pickle.dump(obj, f)
    print("Saved all splits to data/")

# ── 7. Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = load_data()
    df, label_map = encode(df)
    X_train, X_test, y_train, y_test = split(df)
    save(X_train, X_test, y_train, y_test, label_map)
    print("\nPreprocessing complete!")
