import pandas as pd
df = pd.read_csv("train_u6lujuX_CVtuZ9i.csv")


df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])

df['Married'] = df['Married'].fillna(df['Married'].mode()[0])

df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])

df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])

df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])

df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

df = df.drop(columns=['Loan_ID'])

df['Dependents'] = df['Dependents'].str.replace('+', '', regex=False)

df['Dependents'] = df['Dependents'].astype(int)   # <-- سطر مضاف: تحويل Dependents لأرقام

mapping = {
    'Loan_Status': {'Y': 1, 'N': 0},
    'Gender': {'Male': 1, 'Female': 0},
    'Married': {'Yes': 1, 'No': 0},
    'Education': {'Graduate': 1, 'Not Graduate': 0},
    'Self_Employed': {'Yes': 1, 'No': 0},
    'Property_Area': {'Semiurban':2,'Urban': 1, 'Rural': 0}
}

for col, values in mapping.items():
    df[col] = df[col].map(values)
    
x = df.drop(columns=['Loan_Status', 'Gender'])   # Gender مستبعد: مش بيأثر على القرار
y = df['Loan_Status']
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
        stratify=y
)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


from sklearn.linear_model import LogisticRegression

log_model = LogisticRegression(random_state=42)

log_model.fit(x_train_scaled, y_train)
y_pred = log_model.predict(x_test_scaled)


# ===== أسطر مضافة: بناء Pipeline وحفظ الموديل في loan_model.pkl =====
# (الـ app بيبعت بيانات خام، فلازم الـ Scaler والموديل يكونوا في Pipeline واحد)
from sklearn.pipeline import Pipeline

model_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42)),
])
model_pipeline.fit(x_train, y_train)

import joblib
joblib.dump(model_pipeline, "loan_model.pkl")
# =====================================================================



# #####################################################################
# ######################  Streamlit App (UI only)  ####################
# #####################################################################

import datetime

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)

st.set_page_config(
    page_title="Bank Loan Approval Prediction",
    page_icon="🏦",
    layout="wide",
)

GREEN = "#1E9E6A"   # موافقة
RED = "#D6453D"     # رفض
ACCENT = "#1F7A8C"  # لون الهوية (teal)
MUTED = "#8A99A6"

# =====================================================================
# ===============  1) اللغة / Translations (EN + AR)  =================
# =====================================================================
LANG = "ar" if st.session_state.get("lang_choice") == "العربية" else "en"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Arabic:wght@400;500;600&display=swap');

/* ---- base ---- */
.stApp { font-family: 'IBM Plex Sans','IBM Plex Sans Arabic','Segoe UI',Tahoma,sans-serif; }
button, input, textarea, select { font-family: inherit; }
header[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton, [data-testid="stDeployButton"] { display: none; }
footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1180px; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-weight: 600; letter-spacing: -0.01em; }
.stApp h3 { font-size: 1.3rem; }
.stApp h4 { font-size: 1.05rem; margin-top: 1.4rem; }
.stApp hr { border-color: rgba(127,127,127,.25); }

/* ---- tabs ---- */
.stTabs [data-baseweb="tab-list"] { gap: .25rem; border-bottom: 1px solid rgba(127,127,127,.28); }
.stTabs [data-baseweb="tab"] { height: 2.9rem; padding: 0 1.05rem; }
.stTabs [data-baseweb="tab"] p { font-size: .95rem; font-weight: 500; }
.stTabs [aria-selected="true"] p { color: #238A9E; font-weight: 600; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #1F7A8C !important; height: 3px !important; }

/* ---- form & inputs ---- */
[data-testid="stForm"] { border: 1px solid rgba(127,127,127,.28); border-radius: 10px;
  padding: 1.4rem 1.5rem 1.2rem; background: rgba(127,127,127,.05); }
[data-baseweb="select"] > div, [data-baseweb="input"] > div { border-radius: 8px; }
.stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"],
.stApp button[data-testid="stBaseButton-primary"], .stApp button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: #1F7A8C; border: 1px solid #1F7A8C; color: #fff; border-radius: 8px;
  font-weight: 600; min-height: 2.9rem; }
.stApp button[kind="primary"]:hover, .stApp button[kind="primaryFormSubmit"]:hover,
.stApp button[data-testid="stBaseButton-primary"]:hover, .stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: #176575; border-color: #176575; color: #fff; }
.stApp button[kind="secondary"], .stApp button[data-testid="stBaseButton-secondary"] { border-radius: 8px; font-weight: 500; }

/* ---- metrics, tables, alerts ---- */
[data-testid="stMetric"] { border-inline-start: 3px solid rgba(31,122,140,.6); padding: .1rem .9rem; }
[data-testid="stMetricLabel"] p { font-size: .85rem; opacity: .75; }
[data-testid="stMetricValue"] { font-weight: 600; font-variant-numeric: tabular-nums; }
[data-testid="stDataFrame"] { border: 1px solid rgba(127,127,127,.28); border-radius: 8px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 8px; }

/* ---- header ---- */
.stApp .lp-hero { display: flex; align-items: center; gap: 1.1rem; padding: .2rem 0 1.1rem;
  margin-bottom: .6rem; border-bottom: 1px solid rgba(127,127,127,.28); }
.stApp .lp-mark { flex: none; }
.stApp .lp-title { font-size: 1.9rem; font-weight: 600; line-height: 1.2; letter-spacing: -.02em; }
.stApp .lp-sub { font-size: .95rem; opacity: .65; margin-top: .25rem; }

/* ---- decision panel + probability meter ---- */
.stApp .lp-decision { display: flex; align-items: center; justify-content: space-between; gap: 1.5rem;
  padding: 1.2rem 1.5rem; margin-top: 1.4rem; border-radius: 10px;
  border: 1px solid rgba(127,127,127,.25); border-inline-start: 6px solid var(--c); }
.stApp .lp-decision.ok { --c: #1E9E6A; background: rgba(30,158,106,.11); }
.stApp .lp-decision.no { --c: #D6453D; background: rgba(214,69,61,.11); }
.stApp .lp-d-main { display: flex; align-items: center; gap: .9rem; }
.stApp .lp-d-status { font-size: 1.5rem; font-weight: 600; line-height: 1.2; }
.stApp .lp-d-sub { font-size: .9rem; opacity: .75; margin-top: .15rem; }
.stApp .lp-d-fig { font-size: 2.6rem; font-weight: 600; color: var(--c); font-variant-numeric: tabular-nums; line-height: 1; }
.stApp .lp-meter { margin: 1.1rem 0 .4rem; }
.stApp .lp-meter-head { display: flex; justify-content: space-between; font-size: .9rem; margin-bottom: .45rem; }
.stApp .lp-meter-head b { font-variant-numeric: tabular-nums; }
.stApp .lp-track { position: relative; direction: ltr; height: 12px; border-radius: 6px; background: rgba(127,127,127,.22); }
.stApp .lp-fill { height: 100%; border-radius: 6px; }
.stApp .lp-fill.ok { background: #1E9E6A; }
.stApp .lp-fill.no { background: #D6453D; }
.stApp .lp-tick { position: absolute; left: 50%; top: -5px; bottom: -5px; width: 2px; background: currentColor; opacity: .75; }
.stApp .lp-scale { position: relative; direction: ltr; height: 1.3rem; margin-top: .45rem; font-size: .78rem; opacity: .7; }
.stApp .lp-scale .s0 { position: absolute; left: 0; }
.stApp .lp-scale .s50 { position: absolute; left: 50%; transform: translateX(-50%); white-space: nowrap; }
.stApp .lp-scale .s100 { position: absolute; right: 0; }
.stApp .lp-figs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1.3rem; }
.stApp .lp-fig { border-inline-start: 3px solid rgba(31,122,140,.6); padding: .1rem .9rem; }
.stApp .lp-fig .k { display: block; font-size: .85rem; opacity: .75; }
.stApp .lp-fig .v { display: block; font-size: 1.55rem; font-weight: 600; font-variant-numeric: tabular-nums; }
@media (max-width: 700px) { .stApp .lp-figs { grid-template-columns: 1fr; } .stApp .lp-d-fig { font-size: 2rem; } }

/* ---- theme toggle (replaces the 3-dots menu) ---- */
[data-testid="stToolbar"], #MainMenu { display: none !important; }
.st-key-theme_toggle { position: fixed; top: .5rem; right: 1rem; z-index: 1000002; width: auto !important; }
.st-key-theme_toggle button { background: transparent !important; border: none !important; box-shadow: none !important;
  opacity: .7; min-height: 2.5rem; padding: .3rem .55rem; border-radius: 50%; }
.st-key-theme_toggle button:hover { opacity: 1; background: rgba(127,127,127,.18) !important; }
.st-key-theme_toggle [data-testid="stIconMaterial"] { font-size: 1.6rem; }
</style>
"""

CSS_RTL = """
<style>
[data-testid="stMain"], section.main { direction: rtl; }
[data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] li,
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
[data-testid="stMain"] h4, [data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stMetric"] { text-align: right; }
[data-testid="stMain"] .vega-embed, [data-testid="stMain"] [data-testid="stDataFrame"] { direction: ltr; }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)
if LANG == "ar":
    st.markdown(CSS_RTL, unsafe_allow_html=True)

TR = {
    "en": {
        "title": "Bank Loan Approval Prediction",
        "caption": "Machine Learning Course Project — Logistic Regression Pipeline",
        "hero_apps": "applications in the data",
        "hero_rate": "historical approval rate",
        "hero_acc": "test accuracy",
        "theme_to_dark": "Switch to dark mode",
        "gender_note": "Not used by the model — it does not affect the decision.",
        "theme_to_light": "Switch to light mode",
        "tab_predict": "Loan Prediction",
        "tab_why": "Why this decision?",
        "tab_whatif": "What-if",
        "tab_history": "History",
        "tab_data": "Data Relationships",
        "tab_about": "About",
        "model_missing": "File 'loan_model.pkl' not found. Run the model-saving code first and put the file next to app.py.",
        # ---- prediction tab
        "enter_info": "Enter Applicant Information",
        "form_term": "Loan Amount Term (Months)",
        "form_income": "Applicant Income ($)",
        "form_co": "Coapplicant Income ($)",
        "form_loan": "Loan Amount (in thousands)",
        "credit_good": "Good Credit History (1)",
        "credit_bad": "No / Bad Credit History (0)",
        "credit_good_short": "Good",
        "credit_bad_short": "Bad / none",
        "months": "months",
        "predict_btn": "Predict Loan Status",
        "invalid": "Please enter valid numbers (income ≥ 0, loan amount ≥ 1).",
        "approved": "Loan Approved",
        "rejected": "Loan Rejected",
        "approval_conf": "Approval Confidence",
        "rejection_conf": "Rejection Confidence",
        "approval_prob": "Approval Probability",
        "see_why": "Open the **Why this decision?** tab to see the reasons behind this result.",
        "total_income": "Total Monthly Income",
        "requested": "Requested Loan",
        "installment": "Est. Monthly Installment",
        "installment_help": "Simple estimate: loan amount ÷ term (no interest).",
        # ---- why tab
        "why_first": "Make a prediction in the **Loan Prediction** tab first, then come back here.",
        "why_title": "Why this decision?",
        "why_summary": "The model **{decision}** this application with an approval probability of **{p}**. The three factors that mattered most:",
        "why_decision_yes": "approved",
        "why_decision_no": "rejected",
        "supported": "supported approval",
        "against": "worked against approval",
        "impact_each": "Impact of each factor",
        "details": "Details",
        "col_factor": "Factor",
        "col_value": "Applicant value",
        "col_effect": "Effect",
        "col_impact": "Impact",
        "eff_for": "▲ Supports",
        "eff_against": "▼ Against",
        "impact_axis": "← against approval        supports approval →",
        "why_caption": "Impact = model coefficient × the applicant's standardized value. Educational model trained on 614 applications — not for real credit decisions.",
        # ---- what-if
        "wi_title": "What-if analysis",
        "wi_intro": "Move a slider and see how the approval probability changes while everything else stays the same.",
        "wi_sample": "No prediction yet — using sample applicant values. Make a prediction in the **Loan Prediction** tab to analyse your own applicant.",
        "wi_field": "Which field do you want to change?",
        "wi_slider": "New value",
        "wi_base_prob": "Original probability",
        "wi_new_prob": "What-if probability",
        "wi_decision": "What-if decision",
        "wi_curve": "Approval probability across the range of this field",
        "wi_y": "Approval probability",
        "wi_base_pt": "Original",
        "wi_new_pt": "What-if",
        "wi_thr": "Decision threshold (50%)",
        "wi_flat": "This field barely moves the probability (less than 5 points across its whole range). In this model other factors — especially credit history — matter far more. See the chart below.",
        "wi_sens_title": "Effect of every field",
        "wi_sens_caption": "Each bar shows how far the approval probability can move when only that field changes (income and loan amount: 10th→90th percentile of the dataset; other fields: all their options). The red line is the original probability.",
        "pts": "pts",
        "wi_sens_x": "Approval probability range",
        # ---- history
        "hist_title": "Predictions history (this session)",
        "hist_empty": "No predictions yet. Make one in the **Loan Prediction** tab and it will appear here.",
        "hist_clear": "Clear history",
        "hist_download": "Download CSV",
        "hist_summary": "{n} predictions in this session · {a} approved · {r} rejected (last {m} kept)",
        "h_no": "#",
        "h_time": "Time",
        "h_decision": "Decision",
        "h_prob": "Approval prob.",
        # ---- data tab
        "ds_overview": "Dataset Overview",
        "ds_total": "Total Applications",
        "ds_approval": "Approval Rate (Y)",
        "ds_rejection": "Rejection Rate (N)",
        "corr_title": "Correlation of each feature with approval",
        "corr_axis": "Correlation with approval (−1 to 1)",
        "corr_col": "Correlation",
        "corr_caption": "Credit history is by far the strongest signal; most other features have a weak relationship.",
        "rel_title": "Relationship of each feature with Loan Status",
        "chart_type": "Chart type",
        "mode_rate": "Approval rate",
        "mode_counts": "Applicant counts",
        "rate_caption": "The dashed line shows the overall approval rate.",
        "counts_caption": "Bars show how many applicants were approved or rejected in each group.",
        "rate_axis": "Approval rate (%)",
        "rate_tip": "Approval rate %",
        "applicants": "Applicants",
        "group": "Group",
        "status": "Status",
        "highest": "Highest",
        "lowest": "Lowest",
        "spec_credit": "Credit history",
        "spec_area": "Property area",
        "spec_edu": "Education",
        "spec_married": "Married",
        "spec_dep": "Dependents",
        "spec_gender": "Gender",
        "spec_self": "Self employed",
        "spec_term": "Loan term (months)",
        "spec_inc": "Applicant income ($)",
        "spec_co": "Coapplicant income ($)",
        "spec_loan": "Loan amount (thousands)",
        # ---- about
        "about_title": "About this project",
        "about_project": """
**What is it?** A course project that predicts whether a bank loan application will be **approved or rejected**
from the applicant's profile, and explains *why* the model decided that way.

**What can you do here?**
- **Loan Prediction** – enter an applicant and get the decision with its probability.
- **Why this decision?** – see which factors pushed the result up or down.
- **History** – every prediction made in this session.
- **Data Relationships** – explore how each feature relates to approval in the data.
""",
        "about_data_h": "The data",
        "about_data": """
- File: `train_u6lujuX_CVtuZ9i.csv` — **{n} loan applications**, {rate} of them approved (target `Loan_Status`: Y/N).
- **10 input features**: Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area. `Loan_ID` is dropped, and **Gender is excluded** so it cannot affect the decision.
- **Cleaning**: missing categorical values and loan term → most frequent value (mode); missing loan amount → median.
- **Encoding**: Male/Yes/Graduate/Approved = 1, otherwise 0; `Dependents` "3+" → 3; Property area Rural=0, Urban=1, Semiurban=2.
- **Split**: 80% training / 20% testing ({nt} test applications), stratified, `random_state=42`.
""",
        "about_model_h": "The model",
        "about_model": "A scikit-learn **Pipeline**: `StandardScaler` → `LogisticRegression`. The approval probability comes from the logistic function and the decision threshold is **50%**. Test-set results:",
        "m_acc": "Accuracy",
        "m_prec": "Precision",
        "m_rec": "Recall (approved)",
        "m_spec": "Recall (rejected)",
        "m_f1": "F1 score",
        "m_base": "Baseline: always predict “approved” = {b}",
        "about_limits_h": "Limitations",
        "about_limits": """
- **Small data**: only {n} applications ({nt} in the test set), so the metrics above can change noticeably with a different split.
- **Leans towards approving**: it finds almost all approved cases but misses more of the rejected ones (see *Recall (rejected)*).
- **Credit history dominates**: the linear model gives income and loan amount almost no influence. It does not capture combinations such as income-to-loan ratio.
- **Property area encoding** (Rural=0, Urban=1, Semiurban=2) imposes an artificial order; one-hot encoding would be more correct.
- **Sensitive attributes**: gender is excluded from the model, but marital status is still an input. Real credit systems must avoid this kind of discrimination.
- **Simplifications**: missing values were filled, the installment ignores interest, and no real bank rules are applied.
- **Educational use only** — never use it for real credit decisions.
""",
    },
    "ar": {
        "title": "نظام توقع الموافقة على القروض البنكية",
        "caption": "مشروع مقرر تعلّم الآلة — Pipeline بنموذج Logistic Regression",
        "hero_apps": "طلب في البيانات",
        "hero_rate": "نسبة الموافقة التاريخية",
        "hero_acc": "دقة الاختبار",
        "theme_to_dark": "التبديل للوضع الليلي",
        "gender_note": "غير مستخدم في الموديل — لا يؤثر على القرار.",
        "theme_to_light": "التبديل للوضع النهاري",
        "tab_predict": "توقع القرض",
        "tab_why": "ليه القرار ده؟",
        "tab_whatif": "ماذا لو",
        "tab_history": "السجل",
        "tab_data": "علاقات البيانات",
        "tab_about": "عن المشروع",
        "model_missing": "ملف 'loan_model.pkl' غير موجود. شغّل كود حفظ الموديل أولًا وضع الملف بجانب app.py.",
        "enter_info": "أدخل بيانات المتقدم",
        "form_term": "مدة القرض (بالشهور)",
        "form_income": "دخل المتقدم ($)",
        "form_co": "دخل المشارك في القرض ($)",
        "form_loan": "مبلغ القرض (بالآلاف)",
        "credit_good": "تاريخ ائتماني جيد (1)",
        "credit_bad": "لا يوجد / تاريخ ائتماني سيئ (0)",
        "credit_good_short": "جيد",
        "credit_bad_short": "سيئ / لا يوجد",
        "months": "شهر",
        "predict_btn": "توقّع حالة القرض",
        "invalid": "من فضلك أدخل أرقامًا صحيحة (الدخل ≥ 0، مبلغ القرض ≥ 1).",
        "approved": "تمت الموافقة على القرض",
        "rejected": "تم رفض القرض",
        "approval_conf": "نسبة الثقة في الموافقة",
        "rejection_conf": "نسبة الثقة في الرفض",
        "approval_prob": "احتمالية الموافقة",
        "see_why": "افتح تبويب **ليه القرار ده؟** لمعرفة أسباب النتيجة.",
        "total_income": "إجمالي الدخل الشهري",
        "requested": "القرض المطلوب",
        "installment": "القسط الشهري التقديري",
        "installment_help": "تقدير بسيط: مبلغ القرض ÷ المدة (بدون فوائد).",
        "why_first": "اعمل توقعًا في تبويب **توقع القرض** أولًا ثم ارجع هنا.",
        "why_title": "ليه القرار ده؟",
        "why_summary": "الموديل **{decision}** هذا الطلب باحتمالية موافقة **{p}**. أهم ثلاثة عوامل أثّرت:",
        "why_decision_yes": "وافق على",
        "why_decision_no": "رفض",
        "supported": "دعم الموافقة",
        "against": "عمل ضد الموافقة",
        "impact_each": "تأثير كل عامل",
        "details": "التفاصيل",
        "col_factor": "العامل",
        "col_value": "قيمة المتقدم",
        "col_effect": "التأثير",
        "col_impact": "القيمة",
        "eff_for": "▲ يدعم",
        "eff_against": "▼ ضد",
        "impact_axis": "← ضد الموافقة        مع الموافقة →",
        "why_caption": "التأثير = معامل الموديل × القيمة المعيارية للمتقدم. موديل تعليمي مدرّب على 614 طلبًا — لا يُستخدم في قرارات ائتمان حقيقية.",
        "wi_title": "تحليل «ماذا لو»",
        "wi_intro": "حرّك السلايدر وشوف احتمالية الموافقة بتتغير ازاي مع ثبات باقي البيانات.",
        "wi_sample": "لسه مفيش توقع — بنستخدم قيم متقدم تجريبية. اعمل توقعًا في تبويب **توقع القرض** لتحليل المتقدم بتاعك.",
        "wi_field": "عايز تغيّر أنهي خانة؟",
        "wi_slider": "القيمة الجديدة",
        "wi_base_prob": "الاحتمالية الأصلية",
        "wi_new_prob": "الاحتمالية بعد التغيير",
        "wi_decision": "القرار بعد التغيير",
        "wi_curve": "احتمالية الموافقة على مدى قيم هذه الخانة",
        "wi_y": "احتمالية الموافقة",
        "wi_base_pt": "الأصلي",
        "wi_new_pt": "بعد التغيير",
        "wi_thr": "حد القرار (50%)",
        "wi_flat": "الخانة دي تكاد لا تغيّر الاحتمالية (أقل من 5 نقاط على مدى قيمها كله). في هذا الموديل عوامل تانية — وأهمها التاريخ الائتماني — أهم بكتير. شوف الرسم تحت.",
        "wi_sens_title": "أثر كل خانة",
        "wi_sens_caption": "كل شريط يوضح قد إيه ممكن تتحرك احتمالية الموافقة لما تتغير الخانة دي لوحدها (الدخل ومبلغ القرض: من الشريحة 10% إلى 90% في البيانات؛ باقي الخانات: كل اختياراتها). الخط الأحمر هو الاحتمالية الأصلية.",
        "pts": "نقطة",
        "wi_sens_x": "نطاق احتمالية الموافقة",
        "hist_title": "سجل التوقعات (في هذه الجلسة)",
        "hist_empty": "لسه مفيش توقعات. اعمل توقعًا في تبويب **توقع القرض** وهيظهر هنا.",
        "hist_clear": "مسح السجل",
        "hist_download": "تحميل CSV",
        "hist_summary": "{n} توقع في هذه الجلسة · {a} موافقة · {r} رفض (آخر {m} محفوظة)",
        "h_no": "#",
        "h_time": "الوقت",
        "h_decision": "القرار",
        "h_prob": "احتمالية الموافقة",
        "ds_overview": "نظرة عامة على البيانات",
        "ds_total": "إجمالي الطلبات",
        "ds_approval": "نسبة الموافقة (Y)",
        "ds_rejection": "نسبة الرفض (N)",
        "corr_title": "ارتباط كل خاصية بالموافقة",
        "corr_axis": "الارتباط مع الموافقة (−1 إلى 1)",
        "corr_col": "الارتباط",
        "corr_caption": "التاريخ الائتماني هو أقوى إشارة بفارق كبير؛ معظم الخصائص الأخرى علاقتها ضعيفة.",
        "rel_title": "علاقة كل خاصية بحالة القرض",
        "chart_type": "نوع الرسم",
        "mode_rate": "نسبة الموافقة",
        "mode_counts": "عدد المتقدمين",
        "rate_caption": "الخط المتقطع يمثل نسبة الموافقة الكلية.",
        "counts_caption": "الأعمدة توضح عدد المقبولين والمرفوضين في كل مجموعة.",
        "rate_axis": "نسبة الموافقة (%)",
        "rate_tip": "نسبة الموافقة %",
        "applicants": "المتقدمون",
        "group": "المجموعة",
        "status": "الحالة",
        "highest": "الأعلى",
        "lowest": "الأقل",
        "spec_credit": "التاريخ الائتماني",
        "spec_area": "منطقة العقار",
        "spec_edu": "التعليم",
        "spec_married": "متزوج",
        "spec_dep": "عدد المعالين",
        "spec_gender": "الجنس",
        "spec_self": "عمل حر",
        "spec_term": "مدة القرض (شهور)",
        "spec_inc": "دخل المتقدم ($)",
        "spec_co": "دخل المشارك ($)",
        "spec_loan": "مبلغ القرض (بالآلاف)",
        "about_title": "عن المشروع",
        "about_project": """
**ما هو؟** مشروع لمقرر تعلّم الآلة يتوقع هل طلب القرض البنكي سيُ**قبل أم يُرفض** اعتمادًا على بيانات المتقدم،
ويشرح *ليه* الموديل أخد القرار ده.

**تقدر تعمل إيه هنا؟**
- **توقع القرض** – أدخل بيانات متقدم واحصل على القرار مع الاحتمالية.
- **ليه القرار ده؟** – شوف العوامل اللي رفعت النتيجة أو خفضتها.
- **السجل** – كل التوقعات اللي اتعملت في الجلسة.
- **علاقات البيانات** – استكشف علاقة كل خاصية بالموافقة في البيانات.
""",
        "about_data_h": "البيانات",
        "about_data": """
- الملف: `train_u6lujuX_CVtuZ9i.csv` — **{n} طلب قرض**، نسبة الموافقة فيها {rate} (المتغير المستهدف `Loan_Status`: Y/N).
- **10 خصائص إدخال**: متزوج، المعالون، التعليم، العمل الحر، دخل المتقدم، دخل المشارك، مبلغ القرض، مدة القرض، التاريخ الائتماني، منطقة العقار. تم حذف `Loan_ID`، و**تم استبعاد الجنس** فلا يؤثر على القرار.
- **التنظيف**: القيم الناقصة في الخصائص الفئوية ومدة القرض → القيمة الأكثر تكرارًا (mode)؛ مبلغ القرض الناقص → الوسيط (median).
- **الترميز**: ذكر/نعم/خريج/موافقة = 1 وغير ذلك 0؛ المعالون "3+" → 3؛ منطقة العقار ريفي=0، حضري=1، شبه حضري=2.
- **التقسيم**: 80% تدريب / 20% اختبار ({nt} طلب اختبار)، مع الحفاظ على نسبة الفئات، `random_state=42`.
""",
        "about_model_h": "الموديل",
        "about_model": "**Pipeline** من scikit-learn: `StandardScaler` ← `LogisticRegression`. احتمالية الموافقة تخرج من الدالة اللوجستية وحد القرار **50%**. نتائج مجموعة الاختبار:",
        "m_acc": "الدقة (Accuracy)",
        "m_prec": "Precision",
        "m_rec": "Recall (الموافقة)",
        "m_spec": "Recall (الرفض)",
        "m_f1": "F1",
        "m_base": "خط الأساس: توقع «موافقة» دائمًا = {b}",
        "about_limits_h": "حدود المشروع",
        "about_limits": """
- **بيانات قليلة**: {n} طلب فقط ({nt} في الاختبار)، فالمقاييس أعلاه ممكن تتغير بشكل ملحوظ مع تقسيم مختلف.
- **يميل للموافقة**: بيلقط تقريبًا كل الحالات المقبولة لكن بيفوّت نسبة أكبر من المرفوضة (شوف *Recall (الرفض)*).
- **التاريخ الائتماني مسيطر**: الموديل الخطي بيدّي الدخل ومبلغ القرض تأثيرًا شبه معدوم، وهو لا يلتقط تركيبات مثل نسبة الدخل إلى القرض.
- **ترميز منطقة العقار** (ريفي=0، حضري=1، شبه حضري=2) بيفرض ترتيبًا مصطنعًا؛ الأدق استخدام one-hot encoding.
- **خصائص حساسة**: الجنس مستبعد من الموديل، لكن حالة الزواج لسه مدخل. أنظمة الائتمان الحقيقية لازم تتجنب هذا النوع من التمييز.
- **تبسيطات**: القيم الناقصة تم تعويضها، والقسط لا يشمل الفوائد، ولا تُطبق قواعد بنك حقيقية.
- **للأغراض التعليمية فقط** — لا تستخدمه في قرارات ائتمان حقيقية.
""",
    },
}

LABELS_T = {
    "en": {
        "Gender": "Gender", "Married": "Married", "Dependents": "Dependents",
        "Education": "Education", "Self_Employed": "Self employed",
        "ApplicantIncome": "Applicant income", "CoapplicantIncome": "Coapplicant income",
        "LoanAmount": "Loan amount", "Loan_Amount_Term": "Loan term",
        "Credit_History": "Credit history", "Property_Area": "Property area",
    },
    "ar": {
        "Gender": "الجنس", "Married": "متزوج", "Dependents": "عدد المعالين",
        "Education": "التعليم", "Self_Employed": "عمل حر",
        "ApplicantIncome": "دخل المتقدم", "CoapplicantIncome": "دخل المشارك",
        "LoanAmount": "مبلغ القرض", "Loan_Amount_Term": "مدة القرض",
        "Credit_History": "التاريخ الائتماني", "Property_Area": "منطقة العقار",
    },
}

OPT_AR = {
    "Male": "ذكر", "Female": "أنثى", "Yes": "نعم", "No": "لا",
    "Graduate": "خريج", "Not Graduate": "غير خريج",
    "Semiurban": "شبه حضري", "Urban": "حضري", "Rural": "ريفي",
    "Good": "جيد", "Bad": "سيئ", "Unknown": "غير معروف", "None": "لا يوجد",
    "Approved": "موافقة", "Rejected": "رفض",
}


def t(key, **kw):
    s = TR[LANG][key]
    return s.format(**kw) if kw else s


def opt(v):
    """ترجمة قيمة اختيار (Male, Urban, ...) للغة الحالية."""
    v = str(v)
    return OPT_AR.get(v, v) if LANG == "ar" else v


def lbl(feature):
    return LABELS_T[LANG][feature]


# =====================================================================
# ===============  الوضع الليلي / النهاري (زرار شمس/هلال)  ============
# =====================================================================
THEMES = {
    False: {"theme.base": "light", "theme.primaryColor": "#1F7A8C", "theme.backgroundColor": "#F6F8FA",
            "theme.secondaryBackgroundColor": "#EAEFF3", "theme.textColor": "#12303F"},
    True: {"theme.base": "dark", "theme.primaryColor": "#2B9AAE", "theme.backgroundColor": "#0F1B24",
           "theme.secondaryBackgroundColor": "#172833", "theme.textColor": "#E6EDF2"},
}
HAS_THEME_API = hasattr(st, "_config")  # API داخلي في Streamlit؛ لو اختفى الزرار بيتخفى بس


def apply_theme(dark: bool):
    for k, v in THEMES[dark].items():
        st._config.set_option(k, v)


def theme_in_sync(dark: bool) -> bool:
    try:
        return all(st._config.get_option(k) == v for k, v in THEMES[dark].items())
    except Exception:
        return True


if HAS_THEME_API:
    dark_mode = st.session_state.setdefault("dark_mode", False)

    # لو الإعداد العام اتغير (أول تشغيل أو مستخدم تاني) نرجّعه لوضع الجلسة دي ونعيد التشغيل
    tries = st.session_state.get("_theme_tries", 0)
    if not theme_in_sync(dark_mode) and tries < 3:
        st.session_state["_theme_tries"] = tries + 1
        apply_theme(dark_mode)
        st.rerun()
    elif theme_in_sync(dark_mode):
        st.session_state["_theme_tries"] = 0

    # شمس شفافة في الوضع النهاري، هلال شفاف في الليلي
    icon = ":material/dark_mode:" if dark_mode else ":material/light_mode:"
    tip = t("theme_to_light") if dark_mode else t("theme_to_dark")
    try:
        toggled = st.button(" ", key="theme_toggle", icon=icon, help=tip, type="tertiary")
    except Exception:  # نسخ Streamlit القديمة
        toggled = st.button(" ", key="theme_toggle", icon=icon, help=tip)
    if toggled:
        st.session_state["dark_mode"] = not dark_mode
        st.session_state["_theme_tries"] = 0
        apply_theme(not dark_mode)
        st.rerun()


# =====================================================================
# ======================  2) تحميل الموديل والبيانات  =================
# =====================================================================
@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

try:
    model = load_model()
except FileNotFoundError:
    st.error(t("model_missing"))
    st.stop()


@st.cache_data
def load_raw():
    return pd.read_csv("train_u6lujuX_CVtuZ9i.csv")

df_raw = load_raw()

FEATURES = list(x.columns)
AREA_MAP = {"Semiurban": 2, "Urban": 1, "Rural": 0}

GENDERS = ["Male", "Female"]
YESNO = ["Yes", "No"]
DEPS = ["0", "1", "2", "3+"]
EDU = ["Graduate", "Not Graduate"]
SELF = ["No", "Yes"]
AREAS = ["Semiurban", "Urban", "Rural"]
CREDIT = [1.0, 0.0]
TERMS = [360.0, 180.0, 240.0, 120.0, 300.0, 480.0, 84.0, 60.0]

# أسماء الحقول في الـ UI -> أسماء الأعمدة في الموديل
FIELD2FEAT = {
    "gender": "Gender", "married": "Married", "dependents": "Dependents",
    "education": "Education", "self_employed": "Self_Employed",
    "applicant_income": "ApplicantIncome", "coapplicant_income": "CoapplicantIncome",
    "loan_amount": "LoanAmount", "loan_term": "Loan_Amount_Term",
    "credit_history": "Credit_History", "property_area": "Property_Area",
}
OPTIONS = {
    "gender": GENDERS, "married": YESNO, "dependents": DEPS, "education": EDU,
    "self_employed": SELF, "property_area": AREAS, "credit_history": CREDIT,
    "loan_term": TERMS,
}
NUM_COL = {"applicant_income": "ApplicantIncome",
           "coapplicant_income": "CoapplicantIncome", "loan_amount": "LoanAmount"}

DEFAULTS = dict(
    gender="Male", married="Yes", dependents="0", education="Graduate",
    self_employed="No", property_area="Semiurban", credit_history=1.0,
    loan_term=360.0, applicant_income=5000.0, coapplicant_income=1500.0,
    loan_amount=130.0,
)
MAX_HISTORY = 50

# أرقام عربي/فارسي -> إنجليزي (علشان الكتابة في الخانات تشتغل بأي كيبورد)
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def parse_number(text, minimum=0.0):
    t_ = str(text).strip().translate(DIGITS)
    t_ = t_.replace(",", "").replace("٬", "").replace("٫", ".")
    try:
        v = float(t_)
    except ValueError:
        return None
    return v if v >= minimum else None


def to_features(r: dict) -> dict:
    """نفس الـ Mapping بتاع الـ Notebook بالظبط."""
    return {
        "Gender": 1 if r["gender"] == "Male" else 0,
        "Married": 1 if r["married"] == "Yes" else 0,
        "Dependents": 3 if r["dependents"] == "3+" else int(r["dependents"]),
        "Education": 1 if r["education"] == "Graduate" else 0,
        "Self_Employed": 1 if r["self_employed"] == "Yes" else 0,
        "ApplicantIncome": r["applicant_income"],
        "CoapplicantIncome": r["coapplicant_income"],
        "LoanAmount": r["loan_amount"],
        "Loan_Amount_Term": r["loan_term"],
        "Credit_History": r["credit_history"],
        "Property_Area": AREA_MAP[r["property_area"]],
    }


def to_frame(rows):
    return pd.DataFrame([to_features(r) for r in rows])[FEATURES]


def display_value(field, r):
    v = r[field]
    if field in ("applicant_income", "coapplicant_income"):
        return f"${v:,.0f}"
    if field == "loan_amount":
        return f"${v * 1000:,.0f}"
    if field == "loan_term":
        return f"{int(v)} {t('months')}"
    if field == "credit_history":
        return t("credit_good_short") if v == 1.0 else t("credit_bad_short")
    return opt(v)


def explain_prediction(input_row: pd.DataFrame) -> pd.Series:
    """مساهمة كل خاصية في القرار (coef × القيمة بعد الـ scaling)."""
    scaled = model.named_steps["scaler"].transform(input_row)[0]
    coefs = model.named_steps["clf"].coef_[0]
    return pd.Series(scaled * coefs, index=input_row.columns)


# --- Header ---
@st.cache_data
def test_metrics():
    pred = model.predict(x_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "acc": accuracy_score(y_test, pred),
        "prec": precision_score(y_test, pred),
        "rec": recall_score(y_test, pred),
        "spec": tn / (tn + fp),
        "f1": f1_score(y_test, pred),
        "base": float(y_test.mean()),
        "n_test": int(len(y_test)),
    }



_logo = (
    '<svg class="lp-mark" width="46" height="46" viewBox="0 0 46 46" fill="none" aria-hidden="true">'
    '<rect width="46" height="46" rx="11" fill="#1F7A8C"/>'
    '<path d="M23 9.5L37 17H9L23 9.5Z" fill="#fff"/>'
    '<rect x="12" y="20.5" width="4.2" height="12" rx="1" fill="#fff" opacity=".9"/>'
    '<rect x="18.9" y="20.5" width="4.2" height="12" rx="1" fill="#fff" opacity=".9"/>'
    '<rect x="25.8" y="20.5" width="4.2" height="12" rx="1" fill="#fff" opacity=".9"/>'
    '<rect x="32.7" y="20.5" width="1.3" height="12" rx=".6" fill="none"/>'
    '<rect x="9" y="35" width="28" height="3" rx="1.2" fill="#fff"/></svg>'
)
st.markdown(
    '<div class="lp-hero">' + _logo +
    f'<div class="lp-title">{t("title")}</div></div>',
    unsafe_allow_html=True,
)

tab_predict, tab_why, tab_data, tab_about, tab_history, tab_lang = st.tabs([
    t("tab_predict"), t("tab_why"),
    t("tab_data"), t("tab_about"), t("tab_history"),
    "Language / اللغة",
])

# ==================== TAB 1: PREDICTION ====================
with tab_predict:
    st.subheader(t("enter_info"))

    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox(lbl("Gender"), GENDERS, format_func=opt, help=t("gender_note"))
            married = st.selectbox(lbl("Married"), YESNO, format_func=opt)
            dependents = st.selectbox(lbl("Dependents"), DEPS)
            education = st.selectbox(lbl("Education"), EDU, format_func=opt)

        with col2:
            self_employed = st.selectbox(lbl("Self_Employed"), SELF, format_func=opt)
            property_area = st.selectbox(lbl("Property_Area"), AREAS, format_func=opt)
            credit_history = st.selectbox(
                lbl("Credit_History"),
                options=CREDIT,
                format_func=lambda v: t("credit_good") if v == 1.0 else t("credit_bad"),
            )
            loan_term = st.selectbox(t("form_term"), TERMS, format_func=lambda v: f"{int(v)}")

        with col3:
            applicant_income_txt = st.text_input(t("form_income"), value="5000")
            coapplicant_income_txt = st.text_input(t("form_co"), value="1500")
            loan_amount_txt = st.text_input(t("form_loan"), value="130")

        submitted = st.form_submit_button(t("predict_btn"), type="primary", use_container_width=True)

    if submitted:
        applicant_income = parse_number(applicant_income_txt, 0)
        coapplicant_income = parse_number(coapplicant_income_txt, 0)
        loan_amount = parse_number(loan_amount_txt, 1)

        if applicant_income is None or coapplicant_income is None or loan_amount is None:
            st.error(t("invalid"))
        else:
            # بنخزّن القيم الخام (مش نصوص مترجمة) علشان تتعرض بأي لغة بعدين
            inputs = dict(
                gender=gender, married=married, dependents=dependents,
                education=education, self_employed=self_employed,
                property_area=property_area, credit_history=credit_history,
                loan_term=loan_term, applicant_income=applicant_income,
                coapplicant_income=coapplicant_income, loan_amount=loan_amount,
            )
            input_df = to_frame([inputs])
            prediction = int(model.predict(input_df)[0])
            approve_prob = float(model.predict_proba(input_df)[0][1])

            st.session_state["result"] = {
                "inputs": inputs,
                "prediction": prediction,
                "approve_prob": approve_prob,
                "contrib": explain_prediction(input_df),
                "total_income": applicant_income + coapplicant_income,
                "requested": loan_amount * 1000,
                "installment": loan_amount * 1000 / loan_term,
            }

            # ---- سجل التوقعات ----
            history = st.session_state.setdefault("history", [])
            history.append({
                "time": datetime.datetime.now().strftime("%H:%M:%S"),
                "inputs": inputs,
                "prediction": prediction,
                "approve_prob": approve_prob,
            })
            del history[:-MAX_HISTORY]

    # ---------- Result (under the form) ----------
    result = st.session_state.get("result")
    if result is not None:
        ok = result["prediction"] == 1
        p = result["approve_prob"]
        cls = "ok" if ok else "no"
        icon = (
            '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#1E9E6A" stroke-width="2.4" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/>'
            '<path d="M7.5 12.5l3 3 6-6.5"/></svg>'
            if ok else
            '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#D6453D" stroke-width="2.4" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/>'
            '<path d="M8.5 8.5l7 7M15.5 8.5l-7 7"/></svg>'
        )
        usd = lambda v: f"&#36;{v:,.0f}"  # $ كـ entity علشان الـ markdown ما يعتبرهوش LaTeX
        st.markdown(
            f'<div class="lp-decision {cls}"><div class="lp-d-main">{icon}<div>'
            f'<div class="lp-d-status">{t("approved" if ok else "rejected")}</div>'
            f'<div class="lp-d-sub">{t("approval_conf" if ok else "rejection_conf")}</div></div></div>'
            f'<div class="lp-d-fig">{(p if ok else 1 - p):.1%}</div></div>'
            f'<div class="lp-meter"><div class="lp-meter-head"><span>{t("approval_prob")}</span><b>{p:.1%}</b></div>'
            f'<div class="lp-track"><div class="lp-fill {cls}" style="width:{p * 100:.1f}%"></div><div class="lp-tick"></div></div>'
            f'<div class="lp-scale"><span class="s0">0%</span><span class="s50">{t("wi_thr")}</span><span class="s100">100%</span></div></div>'
            f'<div class="lp-figs">'
            f'<div class="lp-fig"><span class="k">{t("total_income")}</span><span class="v">{usd(result["total_income"])}</span></div>'
            f'<div class="lp-fig"><span class="k">{t("requested")}</span><span class="v">{usd(result["requested"])}</span></div>'
            f'<div class="lp-fig" title="{t("installment_help")}"><span class="k">{t("installment")}</span><span class="v">{usd(result["installment"])}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"{t('installment_help')}  {t('see_why')}")

# ==================== TAB 2: WHY THIS DECISION ====================
with tab_why:
    result = st.session_state.get("result")

    if result is None:
        st.info(t("why_first"))
    else:
        approved = result["prediction"] == 1
        contrib = result["contrib"]
        r_in = result["inputs"]
        feat2field = {v: k for k, v in FIELD2FEAT.items()}
        order = list(contrib.abs().sort_values(ascending=False).index)

        st.subheader(t("why_title"))
        st.markdown(t(
            "why_summary",
            decision=t("why_decision_yes" if approved else "why_decision_no"),
            p=f"{result['approve_prob']:.1%}",
        ))
        for f in order[:3]:
            effect = t("supported") if contrib[f] > 0 else t("against")
            st.markdown(f"- **{lbl(f)}** ({display_value(feat2field[f], r_in)}) {effect}.")

        c_left, c_right = st.columns([1.25, 1], gap="large")

        with c_left:
            st.write(f"**{t('impact_each')}**")
            imp = pd.DataFrame({
                "Factor": [lbl(f) for f in order],
                "Impact": [float(contrib[f]) for f in order],
            })
            chart = (
                alt.Chart(imp)
                .mark_bar(cornerRadius=4)
                .encode(
                    y=alt.Y("Factor:N", sort=list(imp["Factor"]), title=None),
                    x=alt.X("Impact:Q", title=t("impact_axis")),
                    color=alt.condition(alt.datum.Impact > 0, alt.value(GREEN), alt.value(RED)),
                    tooltip=[alt.Tooltip("Factor:N", title=t("col_factor")),
                             alt.Tooltip("Impact:Q", title=t("col_impact"), format=".2f")],
                )
                .properties(height=360)
            )
            st.altair_chart(chart, use_container_width=True)

        with c_right:
            st.write(f"**{t('details')}**")
            table = pd.DataFrame({
                t("col_factor"): [lbl(f) for f in order],
                t("col_value"): [display_value(feat2field[f], r_in) for f in order],
                t("col_effect"): [t("eff_for") if contrib[f] > 0 else t("eff_against") for f in order],
                t("col_impact"): [round(float(contrib[f]), 2) for f in order],
            })
            st.dataframe(table, hide_index=True, use_container_width=True, height=360)

        st.caption(t("why_caption"))

# ==================== TAB 4: HISTORY ====================
with tab_history:
    st.subheader(t("hist_title"))
    history = st.session_state.get("history", [])

    if not history:
        st.info(t("hist_empty"))
    else:
        n_ok = sum(1 for h in history if h["prediction"] == 1)
        st.caption(t("hist_summary", n=len(history), a=n_ok, r=len(history) - n_ok, m=MAX_HISTORY))

        rows_h = []
        for i, h in reversed(list(enumerate(history, start=1))):  # الأحدث فوق
            r_ = h["inputs"]
            row = {t("h_no"): i, t("h_time"): h["time"]}
            for f in ["applicant_income", "coapplicant_income", "loan_amount", "loan_term",
                      "credit_history", "property_area", "gender", "married",
                      "dependents", "education", "self_employed"]:
                row[lbl(FIELD2FEAT[f])] = display_value(f, r_)
            row[t("h_decision")] = opt("Approved") if h["prediction"] == 1 else opt("Rejected")
            row[t("h_prob")] = f"{h['approve_prob']:.1%}"
            rows_h.append(row)
        hist_df = pd.DataFrame(rows_h)

        st.dataframe(hist_df, hide_index=True, use_container_width=True)

        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                t("hist_download"), hist_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="loan_predictions_history.csv", mime="text/csv",
                use_container_width=True,
            )
        with b2:
            if st.button(t("hist_clear"), use_container_width=True):
                st.session_state["history"] = []
                st.rerun()

# ==================== TAB 5: DATA RELATIONSHIPS ====================
def quantile_bins(s: pd.Series, q: int = 4):
    b = pd.qcut(s, q=q, duplicates="drop")
    labels = [f"{max(i.left, 0):,.0f}–{i.right:,.0f}" for i in b.cat.categories]
    out = b.cat.rename_categories(labels).astype(object)
    out = out.where(out.notna(), "Unknown")
    order = labels + (["Unknown"] if s.isna().any() else [])
    return out, order


@st.cache_data
def build_relationship_data():
    d = df_raw.copy()
    d["Status"] = d["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})

    d["Credit_History"] = d["Credit_History"].map({1.0: "Good", 0.0: "Bad"}).fillna("Unknown")
    d["Loan_Amount_Term"] = d["Loan_Amount_Term"].apply(
        lambda v: "Unknown" if pd.isna(v) else str(int(v))
    )
    for c in ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]:
        d[c] = d[c].fillna("Unknown").astype(str)

    d["ApplicantIncome_bin"], order_app = quantile_bins(d["ApplicantIncome"], 4)
    d["LoanAmount_bin"], order_loan = quantile_bins(d["LoanAmount"], 4)

    co = d["CoapplicantIncome"]
    co_bin = pd.Series("None", index=co.index, dtype=object)
    pos = co[co > 0]
    pos_bin, order_pos = quantile_bins(pos, 3)
    co_bin.loc[pos.index] = pos_bin
    d["CoapplicantIncome_bin"] = co_bin
    order_co = ["None"] + order_pos

    terms = sorted([t_ for t_ in d["Loan_Amount_Term"].unique() if t_ != "Unknown"], key=int)

    # العنصر الأول مفتاح ترجمة (مش عنوان نصي) علشان العنوان يتغير مع اللغة
    specs = [
        ("spec_credit", "Credit_History", ["Bad", "Good", "Unknown"]),
        ("spec_area", "Property_Area", ["Rural", "Semiurban", "Urban"]),
        ("spec_edu", "Education", ["Graduate", "Not Graduate"]),
        ("spec_married", "Married", ["No", "Yes", "Unknown"]),
        ("spec_dep", "Dependents", ["0", "1", "2", "3+", "Unknown"]),
        ("spec_gender", "Gender", ["Female", "Male", "Unknown"]),
        ("spec_self", "Self_Employed", ["No", "Yes", "Unknown"]),
        ("spec_term", "Loan_Amount_Term", terms + ["Unknown"]),
        ("spec_inc", "ApplicantIncome_bin", order_app),
        ("spec_co", "CoapplicantIncome_bin", order_co),
        ("spec_loan", "LoanAmount_bin", order_loan),
    ]
    specs = [(k, c, [o for o in order if o in set(d[c]) and o != "Unknown"]) for k, c, order in specs]
    return d, specs


def relationship_chart(data, col, order, mode, overall):
    order_l = [opt(o) for o in order]

    if mode == "rate":
        g = (
            data.groupby(col)["Status"]
            .agg(n="size", rate=lambda s: (s == "Approved").mean() * 100)
            .reset_index()
            .rename(columns={col: "category"})
        )
        g["category"] = g["category"].map(opt)
        base_c = alt.Chart(g).encode(
            x=alt.X("category:N", sort=order_l, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title=t("rate_axis"), scale=alt.Scale(domain=[0, 112]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100])),
            tooltip=[
                alt.Tooltip("category:N", title=t("group")),
                alt.Tooltip("rate:Q", title=t("rate_tip"), format=".1f"),
                alt.Tooltip("n:Q", title=t("applicants")),
            ],
        )
        bars = base_c.mark_bar(color=ACCENT, cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
        labels = base_c.mark_text(dy=-8, fontSize=12).encode(text=alt.Text("rate:Q", format=".0f"))
        rule = (
            alt.Chart(pd.DataFrame({"y": [overall]}))
            .mark_rule(strokeDash=[5, 4], color=MUTED)
            .encode(y="y:Q")
        )
        return (bars + labels + rule).properties(height=250), g

    g = (
        data.groupby([col, "Status"]).size().reset_index(name="count")
        .rename(columns={col: "category"})
    )
    g["category"] = g["category"].map(opt)
    g["Status"] = g["Status"].map(opt)
    chart = (
        alt.Chart(g)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("category:N", sort=order_l, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title=t("applicants")),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=[opt("Approved"), opt("Rejected")], range=[GREEN, RED]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("category:N", title=t("group")),
                alt.Tooltip("Status:N", title=t("status")),
                alt.Tooltip("count:Q", title=t("applicants")),
            ],
        )
        .properties(height=250)
    )
    return chart, g


with tab_data:
    data, specs = build_relationship_data()
    overall = (data["Status"] == "Approved").mean() * 100

    st.subheader(t("ds_overview"))
    k1, k2, k3 = st.columns(3)
    k1.metric(t("ds_total"), f"{len(data):,}")
    k2.metric(t("ds_approval"), f"{overall:.1f}%")
    k3.metric(t("ds_rejection"), f"{100 - overall:.1f}%")

    st.write(f"**{t('corr_title')}**")
    corr = df.corr()["Loan_Status"].drop(["Loan_Status", "Gender"]).sort_values()
    cdf = pd.DataFrame({"Feature": [lbl(f) for f in corr.index], "Correlation": corr.values})
    corr_chart = (
        alt.Chart(cdf)
        .mark_bar(cornerRadius=4)
        .encode(
            y=alt.Y("Feature:N", sort=list(cdf["Feature"][::-1]), title=None),
            x=alt.X("Correlation:Q", title=t("corr_axis")),
            color=alt.condition(alt.datum.Correlation > 0, alt.value(GREEN), alt.value(RED)),
            tooltip=[alt.Tooltip("Feature:N", title=t("col_factor")),
                     alt.Tooltip("Correlation:Q", title=t("corr_col"), format=".2f")],
        )
        .properties(height=300)
    )
    st.altair_chart(corr_chart, use_container_width=True)
    st.caption(t("corr_caption"))

    st.divider()
    st.subheader(t("rel_title"))
    mode = st.radio(t("chart_type"), ["rate", "counts"], horizontal=True,
                    format_func=lambda m: t("mode_rate") if m == "rate" else t("mode_counts"))
    st.caption(t("rate_caption") if mode == "rate" else t("counts_caption"))

    cols = st.columns(2, gap="large")
    for i, (spec_key, col, order) in enumerate(specs):
        with cols[i % 2]:
            st.write(f"**{t(spec_key)}**")
            chart, g = relationship_chart(data[data[col] != "Unknown"], col, order, mode, overall)  # بدون Unknown
            st.altair_chart(chart, use_container_width=True)
            if mode == "rate":
                known = g[g["category"] != opt("Unknown")]
                if len(known) > 1:
                    hi_row = known.loc[known["rate"].idxmax()]
                    lo_row = known.loc[known["rate"].idxmin()]
                    st.caption(
                        f"{t('highest')}: **{hi_row['category']}** ({hi_row['rate']:.0f}%) · "
                        f"{t('lowest')}: **{lo_row['category']}** ({lo_row['rate']:.0f}%)"
                    )

# ==================== TAB 6: ABOUT ====================
with tab_about:
    mt = test_metrics()
    n_all = len(df_raw)
    rate_all = f"{(df_raw['Loan_Status'] == 'Y').mean():.1%}"

    st.subheader(t("about_title"))
    st.markdown(t("about_project"))

    st.markdown(f"#### {t('about_data_h')}")
    st.markdown(t("about_data", n=n_all, rate=rate_all, nt=mt["n_test"]))

    st.markdown(f"#### {t('about_model_h')}")
    st.markdown(t("about_model"))
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.metric(t("m_acc"), f"{mt['acc']:.1%}")
    a2.metric(t("m_prec"), f"{mt['prec']:.1%}")
    a3.metric(t("m_rec"), f"{mt['rec']:.1%}")
    a4.metric(t("m_spec"), f"{mt['spec']:.1%}")
    a5.metric(t("m_f1"), f"{mt['f1']:.1%}")
    st.caption(t("m_base", b=f"{mt['base']:.1%}"))

    st.markdown(f"#### {t('about_limits_h')}")
    st.markdown(t("about_limits", n=n_all, nt=mt["n_test"]))

# ==================== TAB 7: LANGUAGE ====================
with tab_lang:
    st.subheader("Language / اللغة")
    st.radio(
        "Choose the app language · اختر لغة التطبيق",
        ["English", "العربية"],
        key="lang_choice",  # LANG بتتقرا من نفس المفتاح عند كل تشغيل
    )
    st.caption("The whole app switches immediately · التطبيق كله بيتغير فورًا")
