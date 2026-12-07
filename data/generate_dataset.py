"""
generate_dataset.py
-------------------
Generates a realistic synthetic student dataset with 500 students.
Patterns built in:
  - Low attendance → higher chance of fail
  - Low marks → higher chance of fail
  - More study hours → better marks
  - Past failures → higher fail risk
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 500

# ── 1. Basic demographics ─────────────────────────────────────────────────────
student_id = [f"STU{str(i).zfill(4)}" for i in range(1, N+1)]
age        = np.random.randint(15, 20, N)
gender     = np.random.choice(['Male', 'Female'], N)

# ── 2. Study behaviour ────────────────────────────────────────────────────────
study_hours      = np.round(np.random.uniform(0.5, 8.0, N), 1)
attendance_pct   = np.round(np.random.uniform(40.0, 100.0, N), 1)
homework_pct     = np.round(np.clip(
                       study_hours * 10 + np.random.normal(0, 8, N), 20, 100), 1)
library_visits   = np.random.randint(0, 15, N)

# ── 3. Academic marks (influenced by study hours + attendance) ────────────────
def gen_marks(study_hours, attendance_pct, noise=10):
    base = (study_hours / 8.0) * 50 + (attendance_pct / 100.0) * 35
    marks = base + np.random.normal(0, noise, N)
    return np.round(np.clip(marks, 10, 100), 1)

math_marks    = gen_marks(study_hours, attendance_pct, noise=10)
science_marks = gen_marks(study_hours, attendance_pct, noise=12)
english_marks = gen_marks(study_hours, attendance_pct, noise=8)
hindi_marks   = gen_marks(study_hours, attendance_pct, noise=9)
social_marks  = gen_marks(study_hours, attendance_pct, noise=11)

avg_marks = np.round(
    (math_marks + science_marks + english_marks + hindi_marks + social_marks) / 5, 1
)

# ── 4. Other academic factors ─────────────────────────────────────────────────
failures          = np.random.choice([0, 1, 2, 3], N, p=[0.60, 0.25, 0.10, 0.05])
extracurricular   = np.random.choice(['Yes', 'No'], N, p=[0.55, 0.45])
tuition           = np.random.choice(['Yes', 'No'], N, p=[0.45, 0.55])
internet_access   = np.random.choice(['Yes', 'No'], N, p=[0.70, 0.30])
parent_education  = np.random.choice(['Low', 'Medium', 'High'], N, p=[0.25, 0.45, 0.30])
health            = np.random.randint(1, 6, N)   # 1=poor, 5=excellent
school_support    = np.random.choice(['Yes', 'No'], N, p=[0.40, 0.60])
family_support    = np.random.choice(['Yes', 'No'], N, p=[0.65, 0.35])

# ── 5. Create Pass/Fail target ────────────────────────────────────────────────
# Logic: fail if avg_marks < 40 OR attendance < 60 OR failures >= 2
fail_condition = (
    (avg_marks < 40) |
    (attendance_pct < 60) |
    (failures >= 2)
)
# Add some noise so it's not perfectly deterministic
noise_flip = np.random.random(N) < 0.05   # 5% random flip
result = np.where(fail_condition ^ noise_flip, 'Fail', 'Pass')

# ── 6. Assemble DataFrame ─────────────────────────────────────────────────────
df = pd.DataFrame({
    'student_id'         : student_id,
    'age'                : age,
    'gender'             : gender,
    'attendance_pct'     : attendance_pct,
    'study_hours_per_day': study_hours,
    'math_marks'         : math_marks,
    'science_marks'      : science_marks,
    'english_marks'      : english_marks,
    'hindi_marks'        : hindi_marks,
    'social_marks'       : social_marks,
    'avg_marks'          : avg_marks,
    'homework_completion': homework_pct,
    'library_visits'     : library_visits,
    'failures'           : failures,
    'extracurricular'    : extracurricular,
    'tuition'            : tuition,
    'internet_access'    : internet_access,
    'parent_education'   : parent_education,
    'health'             : health,
    'school_support'     : school_support,
    'family_support'     : family_support,
    'result'             : result
})

# ── 7. Save ───────────────────────────────────────────────────────────────────
out_path = r'd:\EXPLAINABLE_AI\data\student_data.csv'
df.to_csv(out_path, index=False)

print(f"Dataset saved: {out_path}")
print(f"Shape        : {df.shape}")
print(f"\nPass/Fail split:")
print(df['result'].value_counts())
print(f"\nSample rows:")
print(df.head(5).to_string())
