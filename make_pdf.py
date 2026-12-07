"""
make_pdf.py
-----------
Generates a professional PDF report using ReportLab.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

# ── Output path ───────────────────────────────────────────────────────────────
PDF_PATH = r'd:\EXPLAINABLE_AI\REPORT.pdf'

# ── Colours ───────────────────────────────────────────────────────────────────
DARK_BLUE  = colors.HexColor('#1a1a2e')
MID_BLUE   = colors.HexColor('#16213e')
LIGHT_BLUE = colors.HexColor('#e8f4f8')
GREEN      = colors.HexColor('#27ae60')
RED        = colors.HexColor('#e74c3c')
GREY       = colors.HexColor('#7f8c8d')

# ── Styles ────────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

title_style = ParagraphStyle('Title',
    fontSize=22, fontName='Helvetica-Bold',
    textColor=DARK_BLUE, alignment=TA_CENTER, spaceAfter=6)

subtitle_style = ParagraphStyle('Subtitle',
    fontSize=13, fontName='Helvetica',
    textColor=MID_BLUE, alignment=TA_CENTER, spaceAfter=4)

h1_style = ParagraphStyle('H1',
    fontSize=15, fontName='Helvetica-Bold',
    textColor=DARK_BLUE, spaceBefore=16, spaceAfter=6)

h2_style = ParagraphStyle('H2',
    fontSize=12, fontName='Helvetica-Bold',
    textColor=MID_BLUE, spaceBefore=10, spaceAfter=4)

body_style = ParagraphStyle('Body',
    fontSize=10, fontName='Helvetica',
    textColor=colors.black, spaceAfter=6,
    alignment=TA_JUSTIFY, leading=15)

bullet_style = ParagraphStyle('Bullet',
    fontSize=10, fontName='Helvetica',
    textColor=colors.black, spaceAfter=3,
    leftIndent=20, leading=14)

code_style = ParagraphStyle('Code',
    fontSize=9, fontName='Courier',
    textColor=DARK_BLUE, backColor=LIGHT_BLUE,
    spaceAfter=4, leftIndent=10, rightIndent=10,
    leading=13)

center_style = ParagraphStyle('Center',
    fontSize=10, fontName='Helvetica',
    alignment=TA_CENTER, spaceAfter=6)

# ── Table style helper ────────────────────────────────────────────────────────
def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0),  DARK_BLUE),
        ('TEXTCOLOR',   (0,0), (-1,0),  colors.white),
        ('FONTNAME',    (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,0),  10),
        ('ALIGN',       (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME',    (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE',    (0,1), (-1,-1), 9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white, LIGHT_BLUE]),
        ('GRID',        (0,0), (-1,-1), 0.5, colors.grey),
        ('TOPPADDING',  (0,0), (-1,-1), 5),
        ('BOTTOMPADDING',(0,0),(-1,-1), 5),
        ('LEFTPADDING', (0,0), (-1,-1), 6),
    ]))
    return t

# ── Build PDF ─────────────────────────────────────────────────────────────────
def build():
    doc  = SimpleDocTemplate(PDF_PATH, pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)
    story = []
    W = 17*cm   # usable width

    # ── Cover ──
    story += [
        Spacer(1, 1.5*cm),
        Paragraph("Explainable AI for", title_style),
        Paragraph("Student Performance Prediction", title_style),
        Spacer(1, 0.4*cm),
        HRFlowable(width=W, thickness=2, color=DARK_BLUE),
        Spacer(1, 0.3*cm),
        Paragraph("MSc Data Science — Minor Project Report", subtitle_style),
        Spacer(1, 0.6*cm),
        Paragraph("GitHub: github.com/Sunia05/explainable-ai-student-performance",
                  center_style),
        Paragraph("Live App: explainable-ai-student-performance-beqx7zgqjnvd8svnzsnyc3.streamlit.app",
                  center_style),
        Spacer(1, 0.4*cm),
        HRFlowable(width=W, thickness=1, color=GREY),
        Spacer(1, 0.6*cm),
    ]

    # ── Abstract ──
    story += [
        Paragraph("Abstract", h1_style),
        Paragraph(
            "This project develops a machine learning system to predict student academic "
            "performance (Pass or Fail) and explains the predictions using SHAP "
            "(SHapley Additive exPlanations). Three classification models — Logistic "
            "Regression, Decision Tree, and Random Forest — were trained on a dataset of "
            "500 students containing academic, behavioural, and demographic features. "
            "Random Forest achieved the highest accuracy of 96%. SHAP analysis revealed "
            "that attendance percentage, average marks, and past failures are the most "
            "influential predictors. An interactive Streamlit web application was developed "
            "allowing educators to predict outcomes and understand the reasoning behind "
            "each prediction.", body_style),
    ]

    # ── 1. Introduction ──
    story += [
        Paragraph("1. Introduction", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph("1.1 Background", h2_style),
        Paragraph(
            "Student academic failure is a significant challenge in educational institutions. "
            "Early identification of at-risk students allows educators to intervene before "
            "it is too late. Machine learning models can predict student outcomes with high "
            "accuracy, but their black-box nature makes them difficult to trust in educational "
            "settings where decisions must be explainable.", body_style),
        Paragraph("1.2 Motivation", h2_style),
        Paragraph(
            "Explainable AI (XAI) bridges the gap between predictive accuracy and human "
            "understanding. By using SHAP values, this project not only predicts whether a "
            "student will pass or fail but also explains which factors contributed most to "
            "that prediction — making the system useful for teachers, counsellors, and "
            "education policymakers.", body_style),
        Paragraph("1.3 Objectives", h2_style),
        Paragraph("1. Build a dataset of 500 students with realistic academic features", bullet_style),
        Paragraph("2. Train and compare three classification models", bullet_style),
        Paragraph("3. Apply SHAP to explain predictions at global and individual level", bullet_style),
        Paragraph("4. Deploy an interactive web application for real-world use", bullet_style),
    ]

    # ── 2. Dataset ──
    story += [
        Paragraph("2. Dataset", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph("2.1 Dataset Description", h2_style),
        Paragraph(
            "A synthetic dataset of 500 students was created with realistic patterns. "
            "The dataset contains 20 input features and 1 target variable (Pass/Fail).",
            body_style),
        Paragraph("2.2 Pass/Fail Distribution", h2_style),
        make_table(
            [['Class','Count','Percentage'],
             ['Fail', '263',  '52.6%'],
             ['Pass', '237',  '47.4%'],
             ['Total','500',  '100%']],
            col_widths=[6*cm, 5*cm, 6*cm]
        ),
        Spacer(1, 0.3*cm),
        Paragraph("2.3 Key Features", h2_style),
        make_table(
            [['Feature','Type','Description'],
             ['attendance_pct',      'Numeric',     'Attendance percentage (40–100%)'],
             ['avg_marks',           'Numeric',     'Average of all subject marks'],
             ['math_marks',          'Numeric',     'Mathematics marks (0–100)'],
             ['science_marks',       'Numeric',     'Science marks (0–100)'],
             ['english_marks',       'Numeric',     'English marks (0–100)'],
             ['hindi_marks',         'Numeric',     'Hindi marks (0–100)'],
             ['social_marks',        'Numeric',     'Social Studies marks (0–100)'],
             ['study_hours_per_day', 'Numeric',     'Daily study hours (0.5–8)'],
             ['homework_completion', 'Numeric',     'Homework completion %'],
             ['failures',            'Numeric',     'Number of past class failures'],
             ['parent_education',    'Categorical', 'Low / Medium / High'],
             ['internet_access',     'Categorical', 'Yes / No'],
             ['tuition',             'Categorical', 'Private tuition Yes / No'],
             ['health',              'Numeric',     'Health rating 1–5'],],
            col_widths=[5*cm, 3.5*cm, 8.5*cm]
        ),
        Spacer(1, 0.3*cm),
        Paragraph("2.4 Train/Test Split", h2_style),
        Paragraph("• Training set: 400 students (80%)", bullet_style),
        Paragraph("• Test set: 100 students (20%)", bullet_style),
        Paragraph("• Stratified split used to maintain class balance", bullet_style),
    ]

    # ── 3. Methodology ──
    story += [
        PageBreak(),
        Paragraph("3. Methodology", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph("3.1 Data Preprocessing", h2_style),
        Paragraph("1. Dataset loaded from CSV using Pandas", bullet_style),
        Paragraph("2. Target encoded: Pass = 1, Fail = 0", bullet_style),
        Paragraph("3. Label encoding applied to 7 categorical columns", bullet_style),
        Paragraph("4. 80/20 stratified train/test split using scikit-learn", bullet_style),
        Paragraph("3.2 Models", h2_style),
        Paragraph("Logistic Regression", h2_style),
        Paragraph(
            "A linear model estimating probability of binary outcome. "
            "StandardScaler pipeline used to normalise features. max_iter=2000.",
            body_style),
        Paragraph("Decision Tree", h2_style),
        Paragraph(
            "Makes predictions via if-else rules learned from training data. "
            "Most human-readable model. max_depth=6 to prevent overfitting.",
            body_style),
        Paragraph("Random Forest", h2_style),
        Paragraph(
            "Ensemble of 100 Decision Trees on random data subsets. "
            "Most robust and accurate. n_estimators=100.",
            body_style),
        Paragraph("3.3 SHAP Explainability", h2_style),
        Paragraph(
            "SHAP assigns each feature a value representing its contribution to a prediction. "
            "TreeExplainer used for Random Forest and Decision Tree. "
            "LinearExplainer used for Logistic Regression. "
            "Three visualisation types: Summary Bar, Beeswarm, and Waterfall plots.",
            body_style),
    ]

    # ── 4. Results ──
    story += [
        Paragraph("4. Results", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph("4.1 Model Accuracy", h2_style),
        make_table(
            [['Model',               'Accuracy', 'Precision', 'Recall', 'F1-Score'],
             ['Logistic Regression', '80.00%',   '0.88',      '0.72',   '0.79'],
             ['Decision Tree',       '83.00%',   '0.85',      '0.83',   '0.84'],
             ['Random Forest ✓',     '96.00%',   '0.96',      '0.96',   '0.96']],
            col_widths=[5*cm, 3*cm, 3*cm, 3*cm, 3*cm]
        ),
        Spacer(1, 0.3*cm),
        Paragraph("4.2 Random Forest Confusion Matrix (Best Model)", h2_style),
        make_table(
            [['',             'Predicted FAIL', 'Predicted PASS'],
             ['Actual FAIL',  '51 ✓',           '2 ✗'],
             ['Actual PASS',  '2 ✗',            '45 ✓']],
            col_widths=[5*cm, 6*cm, 6*cm]
        ),
        Spacer(1, 0.2*cm),
        Paragraph(
            "51 out of 53 failing students correctly identified. "
            "Only 2 false negatives — missing just 2 at-risk students.",
            body_style),
        Paragraph("4.3 Top SHAP Features (Random Forest)", h2_style),
        make_table(
            [['Rank','Feature',              'Importance','Interpretation'],
             ['1',   'avg_marks',            'Highest',   'Average marks is strongest predictor'],
             ['2',   'attendance_pct',       'High',      'Low attendance predicts failure'],
             ['3',   'failures',             'High',      'Past failures increase fail risk'],
             ['4',   'study_hours_per_day',  'Medium',    'More study → better outcomes'],
             ['5',   'homework_completion',  'Medium',    'Homework correlates with passing']],
            col_widths=[1.5*cm, 4.5*cm, 3*cm, 8*cm]
        ),
    ]

    # ── 5. Web App ──
    story += [
        PageBreak(),
        Paragraph("5. Web Application", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        make_table(
            [['Page',                    'Description'],
             ['🏠 Home',                  'Project overview, feature list, model summary'],
             ['🔍 Predict a Student',     'Pick test student, see prediction + SHAP waterfall'],
             ['🎛️ What-If Tool',          'Set custom student details, get instant predictions'],
             ['📊 Model Comparison',      'Compare all 3 models with confusion matrices'],
             ['📈 Feature Importance',    'SHAP summary and beeswarm plots'],
             ['📋 Dataset Explorer',      'Browse and filter all 500 students']],
            col_widths=[5*cm, 12*cm]
        ),
        Spacer(1, 0.3*cm),
        Paragraph("Live Application URL:", h2_style),
        Paragraph(
            "https://explainable-ai-student-performance-beqx7zgqjnvd8svnzsnyc3.streamlit.app/",
            code_style),
    ]

    # ── 6. Discussion ──
    story += [
        Paragraph("6. Discussion", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph("6.1 Why Random Forest Performs Best", h2_style),
        Paragraph(
            "Random Forest combines 100 decision trees, each trained on a different "
            "random subset of data. This reduces overfitting and variance, making it "
            "robust to patterns that would mislead a single tree or linear model.",
            body_style),
        Paragraph("6.2 Importance of Explainability", h2_style),
        Paragraph(
            "A 96% accurate model that cannot explain its decisions has limited value "
            "in education. SHAP makes the model trustworthy by showing teachers exactly "
            "why a student was predicted to fail — enabling targeted interventions.",
            body_style),
        Paragraph("6.3 Limitations", h2_style),
        Paragraph("• Synthetic data — real school data would be more reliable", bullet_style),
        Paragraph("• Static prediction — a longitudinal model would be more useful", bullet_style),
        Paragraph("• Binary outcome — grade bands would give more nuanced guidance", bullet_style),
        Paragraph("• Slight class imbalance (52.6% fail) may bias predictions", bullet_style),
        Paragraph("6.4 Future Work", h2_style),
        Paragraph("• Use real anonymised student data from schools/colleges", bullet_style),
        Paragraph("• Extend to multi-class prediction (grade bands A/B/C/D/F)", bullet_style),
        Paragraph("• Add fairness analysis to check gender/background bias", bullet_style),
        Paragraph("• Integrate with school management systems for automated alerts", bullet_style),
    ]

    # ── 7. Conclusion ──
    story += [
        Paragraph("7. Conclusion", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph(
            "This project successfully demonstrates Explainable AI applied to student "
            "performance prediction. Random Forest achieved 96% accuracy. SHAP analysis "
            "identified attendance, average marks, and past failures as key predictors. "
            "The Streamlit web application — including a What-If Tool — makes the system "
            "accessible to non-technical users such as teachers and counsellors. "
            "This project shows that machine learning can be both accurate and explainable "
            "— a critical requirement for AI in education.", body_style),
    ]

    # ── 8. References ──
    story += [
        Paragraph("8. References", h1_style),
        HRFlowable(width=W, thickness=1, color=DARK_BLUE),
        Spacer(1, 0.2*cm),
        Paragraph(
            "1. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting "
            "model predictions. Advances in Neural Information Processing Systems, 30.",
            body_style),
        Paragraph(
            "2. Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
            body_style),
        Paragraph(
            "3. Cortez, P., & Silva, A. (2008). Using data mining to predict secondary "
            "school student performance. EUROSIS.",
            body_style),
        Paragraph(
            "4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. "
            "Journal of Machine Learning Research, 12, 2825–2830.",
            body_style),
        Paragraph(
            "5. Streamlit Inc. (2024). Streamlit — The fastest way to build data apps. "
            "https://streamlit.io", body_style),
        Spacer(1, 0.4*cm),
        HRFlowable(width=W, thickness=1, color=GREY),
        Spacer(1, 0.2*cm),
        Paragraph(
            "GitHub: github.com/Sunia05/explainable-ai-student-performance  |  "
            "Tools: Python · Pandas · NumPy · Scikit-learn · SHAP · Matplotlib · Streamlit",
            center_style),
    ]

    doc.build(story)
    print(f"PDF created: {PDF_PATH}")

if __name__ == '__main__':
    build()
