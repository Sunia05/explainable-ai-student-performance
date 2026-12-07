"""
make_ppt.py
-----------
Generates a professional PowerPoint presentation for the MSc project.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import os

# ── Colours ───────────────────────────────────────────────────────────────────
DARK_BLUE  = RGBColor(0x1a, 0x1a, 0x2e)
MID_BLUE   = RGBColor(0x16, 0x21, 0x3e)
ACCENT     = RGBColor(0x0f, 0x34, 0x60)
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GREY = RGBColor(0xF0, 0xF4, 0xF8)
GREEN      = RGBColor(0x27, 0xAE, 0x60)
RED        = RGBColor(0xE7, 0x4C, 0x3C)
YELLOW     = RGBColor(0xF3, 0x9C, 0x12)

OUTPUT_PATH = r'd:\EXPLAINABLE_AI\PRESENTATION.pptx'
OUTPUTS_DIR = r'd:\EXPLAINABLE_AI\outputs'

prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]   # completely blank layout

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def add_slide():
    return prs.slides.add_slide(BLANK)

def bg(slide, colour=DARK_BLUE):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = colour

def box(slide, text, x, y, w, h,
        font_size=18, bold=False, colour=WHITE,
        bg_colour=None, align=PP_ALIGN.LEFT, italic=False):
    txBox = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf    = txBox.text_frame
    tf.word_wrap = True
    p  = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(font_size)
    run.font.bold  = bold
    run.font.color.rgb = colour
    run.font.italic    = italic
    if bg_colour:
        txBox.fill.solid()
        txBox.fill.fore_color.rgb = bg_colour
    return txBox

def rect(slide, x, y, w, h, colour=MID_BLUE):
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = colour
    shape.line.fill.background()
    return shape

def add_image(slide, path, x, y, w, h):
    if os.path.exists(path):
        slide.shapes.add_picture(path, Inches(x), Inches(y),
                                 Inches(w), Inches(h))

def header_bar(slide, title, subtitle=None):
    rect(slide, 0, 0, 13.33, 1.4, DARK_BLUE)
    box(slide, title, 0.4, 0.1, 12, 0.7,
        font_size=28, bold=True, colour=WHITE)
    if subtitle:
        box(slide, subtitle, 0.4, 0.85, 12, 0.5,
            font_size=14, colour=RGBColor(0xAA, 0xCC, 0xFF))

def bullet(slide, items, x, y, w, h, font_size=15, colour=WHITE, spacing=0.42):
    for i, item in enumerate(items):
        box(slide, f"▸  {item}", x, y + i*spacing, w, 0.4,
            font_size=font_size, colour=colour)

def metric_card(slide, label, value, x, y, val_colour=GREEN):
    rect(slide, x, y, 2.8, 1.1, MID_BLUE)
    box(slide, value, x+0.1, y+0.05, 2.6, 0.55,
        font_size=26, bold=True, colour=val_colour, align=PP_ALIGN.CENTER)
    box(slide, label, x+0.1, y+0.6, 2.6, 0.45,
        font_size=11, colour=LIGHT_GREY, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 1 — TITLE
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
rect(s, 0, 2.5, 13.33, 0.06, RGBColor(0x0f,0x34,0x60))

box(s, "Explainable AI for", 1, 0.6, 11, 0.9,
    font_size=36, bold=True, colour=WHITE, align=PP_ALIGN.CENTER)
box(s, "Student Performance Prediction", 1, 1.4, 11, 0.9,
    font_size=36, bold=True, colour=RGBColor(0x64,0xB5,0xF6),
    align=PP_ALIGN.CENTER)
box(s, "MSc Data Science  —  Minor Project", 1, 2.6, 11, 0.6,
    font_size=18, colour=LIGHT_GREY, align=PP_ALIGN.CENTER)
box(s, "Models: Logistic Regression  |  Decision Tree  |  Random Forest",
    1, 3.3, 11, 0.5, font_size=14,
    colour=RGBColor(0xAA,0xCC,0xFF), align=PP_ALIGN.CENTER)
box(s, "Explainability: SHAP  |  Deployment: Streamlit",
    1, 3.8, 11, 0.5, font_size=14,
    colour=RGBColor(0xAA,0xCC,0xFF), align=PP_ALIGN.CENTER)
box(s, "github.com/Sunia05/explainable-ai-student-performance",
    1, 5.5, 11, 0.4, font_size=12,
    colour=RGBColor(0x64,0xB5,0xF6), align=PP_ALIGN.CENTER, italic=True)
box(s, "explainable-ai-student-performance-beqx7zgqjnvd8svnzsnyc3.streamlit.app",
    1, 5.9, 11, 0.4, font_size=11,
    colour=RGBColor(0x64,0xB5,0xF6), align=PP_ALIGN.CENTER, italic=True)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 2 — PROJECT OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Project Overview", "What this project does and why")

box(s, "Problem", 0.5, 1.6, 3.8, 0.4, font_size=16, bold=True,
    colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Student failure is hard to predict early",
    "ML models are 'black boxes'",
    "Teachers can't trust unexplained predictions"
], 0.5, 2.0, 4.0, 2.0, font_size=13)

box(s, "Solution", 4.7, 1.6, 3.8, 0.4, font_size=16, bold=True,
    colour=GREEN)
bullet(s, [
    "Train 3 ML models on student data",
    "Use SHAP to explain every prediction",
    "Build an interactive web app"
], 4.7, 2.0, 4.0, 2.0, font_size=13)

box(s, "Impact", 8.9, 1.6, 3.8, 0.4, font_size=16, bold=True,
    colour=YELLOW)
bullet(s, [
    "Identify at-risk students early",
    "Explain WHY — not just WHAT",
    "Useful for teachers & counsellors"
], 8.9, 2.0, 4.0, 2.0, font_size=13)

rect(s, 0.5, 4.3, 12.3, 0.06, ACCENT)
box(s, "Tools Used:  Python  |  Pandas  |  Scikit-learn  |  SHAP  |  Matplotlib  |  Streamlit",
    0.5, 4.5, 12, 0.4, font_size=13,
    colour=RGBColor(0xAA,0xCC,0xFF), align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 3 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Dataset", "500 students  |  20 features  |  Pass / Fail target")

metric_card(s, "Total Students", "500",   0.4,  1.6)
metric_card(s, "Features",       "20",    3.4,  1.6)
metric_card(s, "Pass Students",  "237",   6.4,  1.6, GREEN)
metric_card(s, "Fail Students",  "263",   9.4,  1.6, RED)

box(s, "Key Academic Features:", 0.5, 3.1, 6, 0.4,
    font_size=15, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "attendance_pct  — Attendance % (40–100%)",
    "avg_marks       — Average of all subjects",
    "math / science / english / hindi / social marks",
    "study_hours_per_day — Daily study hours",
    "homework_completion — Homework done %",
    "failures        — Past class failures"
], 0.5, 3.5, 6.0, 3.5, font_size=12, spacing=0.38)

box(s, "Other Features:", 7.0, 3.1, 5.5, 0.4,
    font_size=15, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "library_visits, health, age, gender",
    "extracurricular, tuition",
    "internet_access, parent_education",
    "school_support, family_support",
    "",
    "Pass if: avg≥40 AND attend≥60% AND failures<2"
], 7.0, 3.5, 5.8, 3.5, font_size=12, spacing=0.38)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 4 — METHODOLOGY
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Methodology", "How the project was built — step by step")

steps = [
    ("1", "Data Generation",   "500 students with realistic patterns created in Python"),
    ("2", "Preprocessing",     "Label encoding + 80/20 stratified train/test split"),
    ("3", "Model Training",    "Logistic Regression, Decision Tree, Random Forest"),
    ("4", "SHAP Explainability","TreeExplainer (RF, DT) + LinearExplainer (LR)"),
    ("5", "Visualisation",     "Confusion matrices, accuracy charts, SHAP plots"),
    ("6", "Deployment",        "Streamlit app with 6 pages deployed on Streamlit Cloud"),
]

for i, (num, title, desc) in enumerate(steps):
    y = 1.5 + i * 0.9
    rect(s, 0.4, y, 0.55, 0.55, ACCENT)
    box(s, num, 0.4, y, 0.55, 0.55,
        font_size=18, bold=True, colour=WHITE, align=PP_ALIGN.CENTER)
    box(s, title, 1.1, y, 3.5, 0.3,
        font_size=14, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
    box(s, desc,  1.1, y+0.28, 11.5, 0.35,
        font_size=12, colour=LIGHT_GREY)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 5 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Model Results", "Accuracy comparison across all three models")

metric_card(s, "Logistic Regression", "80.00%", 0.5,  1.6, YELLOW)
metric_card(s, "Decision Tree",       "83.00%", 3.6,  1.6, YELLOW)
metric_card(s, "Random Forest ★",     "96.00%", 6.7,  1.6, GREEN)
metric_card(s, "Improvement vs LR",   "+16%",   9.8,  1.6, GREEN)

img = os.path.join(OUTPUTS_DIR, 'accuracy_comparison.png')
add_image(s, img, 0.4, 2.9, 6.0, 4.3)

box(s, "Random Forest wins because:", 6.7, 2.9, 6.0, 0.4,
    font_size=15, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Combines 100 decision trees",
    "Each tree trained on random data subset",
    "Reduces overfitting & variance",
    "Handles non-linear relationships",
    "Most robust to noise in data"
], 6.7, 3.3, 6.0, 2.5, font_size=13, spacing=0.4)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 6 — CONFUSION MATRIX
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Confusion Matrices", "How many students were correctly classified?")

img = os.path.join(OUTPUTS_DIR, 'confusion_matrices.png')
add_image(s, img, 0.3, 1.5, 8.5, 5.5)

box(s, "Reading the Matrix:", 9.0, 1.6, 4.0, 0.4,
    font_size=14, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Top-left = Correct FAIL ✓",
    "Bottom-right = Correct PASS ✓",
    "Top-right = Wrong (said Pass) ✗",
    "Bottom-left = Wrong (said Fail) ✗",
], 9.0, 2.1, 4.1, 2.0, font_size=13, spacing=0.42)

box(s, "Random Forest:", 9.0, 4.2, 4.0, 0.4,
    font_size=14, bold=True, colour=GREEN)
bullet(s, [
    "51/53 failing students caught",
    "45/47 passing students correct",
    "Only 4 wrong out of 100!",
], 9.0, 4.65, 4.1, 1.5, font_size=13, spacing=0.42)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 7 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "SHAP Explainability", "Why did the model make this prediction?")

img = os.path.join(OUTPUTS_DIR, 'random_forest_shap_bar.png')
add_image(s, img, 0.3, 1.5, 6.2, 5.6)

box(s, "What is SHAP?", 6.8, 1.6, 6.0, 0.4,
    font_size=15, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Assigns each feature a score",
    "Positive = pushes toward PASS",
    "Negative = pushes toward FAIL",
    "Longer bar = more important",
], 6.8, 2.05, 6.0, 1.9, font_size=13, spacing=0.42)

box(s, "Top Findings:", 6.8, 4.1, 6.0, 0.4,
    font_size=15, bold=True, colour=GREEN)
bullet(s, [
    "avg_marks is #1 predictor",
    "Low attendance → strong fail signal",
    "Past failures compound risk",
    "Homework & study hours matter",
    "Gender/age have minimal impact",
], 6.8, 4.55, 6.0, 2.5, font_size=13, spacing=0.4)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 8 — SHAP WATERFALL
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "SHAP Waterfall — Individual Explanation",
           "Why was Student #0 predicted to Fail?")

img = os.path.join(OUTPUTS_DIR, 'random_forest_shap_student_0.png')
add_image(s, img, 0.3, 1.5, 8.0, 5.5)

box(s, "How to Read:", 8.6, 1.6, 4.4, 0.4,
    font_size=15, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Each bar = one feature",
    "Red bar = pushes toward FAIL",
    "Blue bar = pushes toward PASS",
    "Longer bar = stronger influence",
    "f(x) = final prediction score",
    "E[f(x)] = baseline (average)",
], 8.6, 2.05, 4.4, 2.8, font_size=13, spacing=0.42)

box(s, "Why This Matters:", 8.6, 4.5, 4.4, 0.4,
    font_size=15, bold=True, colour=GREEN)
bullet(s, [
    "Teacher can see exact reason",
    "Not just 'model says Fail'",
    "Actionable: improve attendance",
    "Builds trust in AI system",
], 8.6, 4.95, 4.4, 1.8, font_size=13, spacing=0.42)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 9 — WEB APPLICATION
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Streamlit Web Application", "Live interactive app — 6 pages")

pages = [
    ("🏠", "Home",              "Project overview, features, model summary"),
    ("🔍", "Predict Student",   "Pick any student → prediction + SHAP waterfall"),
    ("🎛️", "What-If Tool",      "Set custom details → instant predictions from all 3 models"),
    ("📊", "Model Comparison",  "Side-by-side accuracy, confusion matrices, reports"),
    ("📈", "Feature Importance","SHAP bar + beeswarm plots for each model"),
    ("📋", "Dataset Explorer",  "Browse, filter, and analyse all 500 students"),
]
for i, (icon, title, desc) in enumerate(pages):
    y = 1.55 + i * 0.87
    rect(s, 0.4, y, 0.7, 0.6, ACCENT)
    box(s, icon, 0.4, y+0.05, 0.7, 0.5,
        font_size=18, align=PP_ALIGN.CENTER, colour=WHITE)
    box(s, title, 1.3, y+0.02, 3.5, 0.3,
        font_size=13, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
    box(s, desc,  1.3, y+0.3,  11.5, 0.35,
        font_size=11, colour=LIGHT_GREY)

rect(s, 0.4, 6.8, 12.5, 0.06, ACCENT)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — WHAT-IF TOOL
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "What-If Tool", "Explore 'what if this student improved attendance?'")

box(s, "How it Works:", 0.5, 1.6, 5.5, 0.4,
    font_size=16, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
bullet(s, [
    "Set any student's attendance, marks, study hours",
    "Adjust sliders for all 20 features",
    "All 3 models predict instantly",
    "SHAP waterfall explains the prediction",
    "Subject marks bar chart shown",
], 0.5, 2.05, 5.8, 2.5, font_size=13, spacing=0.42)

box(s, "Example Scenarios:", 0.5, 4.3, 5.5, 0.4,
    font_size=16, bold=True, colour=GREEN)
bullet(s, [
    "What if attendance goes 50% → 80%?",
    "What if student gets tuition support?",
    "What if study hours increase to 6/day?",
    "What if past failures = 0?",
], 0.5, 4.75, 5.8, 2.0, font_size=13, spacing=0.42)

box(s, "Why Important:", 7.0, 1.6, 5.9, 0.4,
    font_size=16, bold=True, colour=YELLOW)
bullet(s, [
    "Teachers can do scenario planning",
    "Identify which change helps most",
    "No coding required — just sliders",
    "Instant feedback from 3 models",
    "Makes AI accessible to non-technical users",
    "Unique feature for MSc project!",
], 7.0, 2.05, 5.9, 2.8, font_size=13, spacing=0.42)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 11 — KEY FINDINGS
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Key Findings", "What did the project discover?")

findings = [
    (GREEN,  "1",
     "Random Forest is best",
     "96% accuracy — 100 trees working together outperform any single model"),
    (RGBColor(0x64,0xB5,0xF6), "2",
     "Attendance is critical",
     "Students below 60% attendance are almost always predicted to fail"),
    (YELLOW, "3",
     "Past failures compound risk",
     "2+ previous failures significantly increases chance of failing again"),
    (RGBColor(0xE0,0x80,0xFF), "4",
     "Marks matter most",
     "avg_marks is the single strongest predictor identified by SHAP"),
    (GREEN,  "5",
     "SHAP makes AI trustworthy",
     "Every prediction can be explained — teachers can act on specific reasons"),
]

for i, (colour, num, title, desc) in enumerate(findings):
    y = 1.55 + i * 1.0
    rect(s, 0.4, y, 0.6, 0.6, colour)
    box(s, num, 0.4, y+0.05, 0.6, 0.5,
        font_size=20, bold=True, colour=DARK_BLUE, align=PP_ALIGN.CENTER)
    box(s, title, 1.2, y+0.02, 4.0, 0.32,
        font_size=14, bold=True, colour=colour)
    box(s, desc,  1.2, y+0.35, 11.5, 0.35,
        font_size=12, colour=LIGHT_GREY)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 12 — LIMITATIONS & FUTURE WORK
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Limitations & Future Work")

box(s, "⚠️  Current Limitations:", 0.5, 1.6, 5.8, 0.4,
    font_size=16, bold=True, colour=RED)
bullet(s, [
    "Synthetic data — not real school records",
    "Binary outcome only (Pass/Fail)",
    "Static prediction — single point in time",
    "Slight class imbalance (52.6% fail)",
    "500 students — small dataset",
], 0.5, 2.05, 5.8, 2.5, font_size=13, spacing=0.42)

box(s, "🚀  Future Improvements:", 7.0, 1.6, 5.9, 0.4,
    font_size=16, bold=True, colour=GREEN)
bullet(s, [
    "Use real anonymised student data",
    "Predict grade bands (A/B/C/D/F)",
    "Track students across multiple terms",
    "Add fairness/bias analysis",
    "Integrate with school management systems",
    "Mobile app for teachers",
], 7.0, 2.05, 5.9, 2.8, font_size=13, spacing=0.42)

rect(s, 0.4, 5.3, 12.5, 0.06, ACCENT)
box(s,
    "Despite limitations, this project demonstrates XAI is practical and valuable in education.",
    0.5, 5.5, 12.3, 0.5, font_size=14,
    colour=RGBColor(0xAA,0xCC,0xFF), align=PP_ALIGN.CENTER, italic=True)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 13 — CONCLUSION
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
header_bar(s, "Conclusion")

box(s,
    "This project successfully built a complete Explainable AI system\n"
    "for student performance prediction.",
    0.5, 1.6, 12.3, 0.9,
    font_size=18, colour=WHITE, align=PP_ALIGN.CENTER)

achievements = [
    ("96%",       "Random Forest\nAccuracy",   GREEN),
    ("3",         "ML Models\nCompared",        RGBColor(0x64,0xB5,0xF6)),
    ("20",        "Features\nAnalysed",         YELLOW),
    ("6",         "App Pages\nBuilt",           RGBColor(0xE0,0x80,0xFF)),
]
for i, (val, label, colour) in enumerate(achievements):
    x = 0.6 + i * 3.1
    metric_card(s, label, val, x, 2.8, colour)

bullet(s, [
    "SHAP explains every prediction — not just accuracy",
    "What-If Tool allows scenario planning for teachers",
    "Live app deployed on Streamlit Cloud",
    "Code on GitHub — open source & reproducible",
], 0.5, 4.3, 12.3, 2.0, font_size=14, spacing=0.48)

rect(s, 0, 6.6, 13.33, 0.9, MID_BLUE)
box(s, "github.com/Sunia05/explainable-ai-student-performance  |  "
       "Live: explainable-ai-student-performance-beqx7zgqjnvd8svnzsnyc3.streamlit.app",
    0.3, 6.65, 12.7, 0.6, font_size=11,
    colour=RGBColor(0x64,0xB5,0xF6), align=PP_ALIGN.CENTER, italic=True)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 14 — THANK YOU
# ══════════════════════════════════════════════════════════════════════════════
s = add_slide()
bg(s, DARK_BLUE)
rect(s, 0, 2.8, 13.33, 0.06, ACCENT)

box(s, "Thank You", 1, 0.8, 11, 1.2,
    font_size=52, bold=True, colour=WHITE, align=PP_ALIGN.CENTER)
box(s, "Questions?", 1, 1.9, 11, 0.8,
    font_size=28, colour=RGBColor(0x64,0xB5,0xF6), align=PP_ALIGN.CENTER)

box(s, "🌐  Live App:", 2.5, 3.2, 2.5, 0.4,
    font_size=14, bold=True, colour=GREEN)
box(s, "explainable-ai-student-performance-beqx7zgqjnvd8svnzsnyc3.streamlit.app",
    5.0, 3.2, 7.8, 0.4, font_size=12, colour=WHITE)

box(s, "💻  GitHub:", 2.5, 3.8, 2.5, 0.4,
    font_size=14, bold=True, colour=RGBColor(0x64,0xB5,0xF6))
box(s, "github.com/Sunia05/explainable-ai-student-performance",
    5.0, 3.8, 7.8, 0.4, font_size=12, colour=WHITE)

box(s, "🛠️  Built with:", 2.5, 4.4, 2.5, 0.4,
    font_size=14, bold=True, colour=YELLOW)
box(s, "Python  ·  Scikit-learn  ·  SHAP  ·  Matplotlib  ·  Streamlit",
    5.0, 4.4, 7.8, 0.4, font_size=12, colour=WHITE)

rect(s, 0.4, 5.5, 12.5, 0.06, ACCENT)
box(s, "MSc Data Science Minor Project",
    1, 5.7, 11, 0.5,
    font_size=14, colour=LIGHT_GREY,
    align=PP_ALIGN.CENTER, italic=True)

# ── Save ──────────────────────────────────────────────────────────────────────
prs.save(OUTPUT_PATH)
print(f"\nPresentation saved: {OUTPUT_PATH}")
print(f"Total slides: {len(prs.slides)}")
