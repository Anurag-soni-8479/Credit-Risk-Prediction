
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "feature_engineered.csv"

st.set_page_config(
    page_title="Credit Risk AI",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD MODEL AND DATASET
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


try:
    model = load_model()
    dataset = load_dataset()

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.stop()

# ==========================================
# 3. FEATURE CONFIGURATION
# ==========================================

feature_names = [f"Attribute{i}" for i in range(1, 21)]

feature_labels = {
    "Attribute1": "Checking Account Status",
    "Attribute2": "Loan Duration (Months)",
    "Attribute3": "Credit History",
    "Attribute4": "Loan Purpose",
    "Attribute5": "Credit Amount",
    "Attribute6": "Savings Account",
    "Attribute7": "Employment Duration",
    "Attribute8": "Installment Rate",
    "Attribute9": "Personal Status and Sex",
    "Attribute10": "Other Debtors / Guarantors",
    "Attribute11": "Residence Duration",
    "Attribute12": "Property",
    "Attribute13": "Age (Years)",
    "Attribute14": "Other Installment Plans",
    "Attribute15": "Housing",
    "Attribute16": "Existing Credits",
    "Attribute17": "Job",
    "Attribute18": "Dependents",
    "Attribute19": "Telephone",
    "Attribute20": "Foreign Worker"
}

feature_descriptions = {
    "Attribute1": "Applicant's current checking account status.",
    "Attribute2": "Duration of the requested loan in months.",
    "Attribute3": "Applicant's previous credit repayment history.",
    "Attribute4": "Purpose for which the loan is requested.",
    "Attribute5": "Total amount of requested credit.",
    "Attribute6": "Applicant's savings account category.",
    "Attribute7": "Duration of current employment.",
    "Attribute8": "Installment rate as a percentage of disposable income.",
    "Attribute9": "Applicant's personal status and sex category.",
    "Attribute10": "Information about guarantors or other debtors.",
    "Attribute11": "Years spent at the current residence.",
    "Attribute12": "Applicant's property category.",
    "Attribute13": "Applicant's age in years.",
    "Attribute14": "Other installment plans held by the applicant.",
    "Attribute15": "Applicant's housing situation.",
    "Attribute16": "Number of existing credits at this bank.",
    "Attribute17": "Applicant's job category.",
    "Attribute18": "Number of people supported by the applicant.",
    "Attribute19": "Telephone registration status.",
    "Attribute20": "Foreign worker classification."
}

numerical_features = dataset[
    feature_names
].select_dtypes(include=["number"]).columns.tolist()

categorical_features = [
    feature for feature in feature_names
    if feature not in numerical_features
]

# Human-readable meanings of the original German Credit dataset codes.
# The model still receives the original category codes.
CATEGORY_LABELS = {
    "Attribute1": {
        "A11": "Below 0 DM", "A12": "0 to below 200 DM",
        "A13": "200 DM or more", "A14": "No checking account"
    },
    "Attribute3": {
        "A30": "No credits taken / all credits paid back",
        "A31": "All credits at this bank paid back",
        "A32": "Existing credits paid back duly",
        "A33": "Delay in paying off previous credits",
        "A34": "Critical account / other credits elsewhere"
    },
    "Attribute4": {
        "A40": "New car", "A41": "Used car",
        "A42": "Furniture / equipment", "A43": "Radio / television",
        "A44": "Domestic appliances", "A45": "Repairs",
        "A46": "Education", "A47": "Vacation",
        "A48": "Retraining", "A49": "Business", "A410": "Others"
    },
    "Attribute6": {
        "A61": "Below 100 DM", "A62": "100 to below 500 DM",
        "A63": "500 to below 1,000 DM", "A64": "1,000 DM or more",
        "A65": "Unknown / no savings account"
    },
    "Attribute7": {
        "A71": "Unemployed", "A72": "Less than 1 year",
        "A73": "1 to below 4 years", "A74": "4 to below 7 years",
        "A75": "7 years or more"
    },
    "Attribute9": {
        "A91": "Male: divorced / separated",
        "A92": "Female: divorced / separated / married",
        "A93": "Male: single", "A94": "Male: married / widowed",
        "A95": "Female: single"
    },
    "Attribute10": {
        "A101": "None", "A102": "Co-applicant", "A103": "Guarantor"
    },
    "Attribute12": {
        "A121": "Real estate",
        "A122": "Building society savings / life insurance",
        "A123": "Car or other property", "A124": "Unknown / no property"
    },
    "Attribute14": {
        "A141": "Bank", "A142": "Stores", "A143": "None"
    },
    "Attribute15": {
        "A151": "Rent", "A152": "Own", "A153": "Free housing"
    },
    "Attribute17": {
        "A171": "Unemployed / unskilled non-resident",
        "A172": "Unskilled resident",
        "A173": "Skilled employee / official",
        "A174": "Management / self-employed / highly qualified"
    },
    "Attribute19": {
        "A191": "No telephone", "A192": "Telephone registered"
    },
    "Attribute20": {
        "A201": "Yes", "A202": "No"
    }
}

# ==========================================
# 4. CUSTOM CSS
# ==========================================



st.markdown("""
<style>

/* ===== WARM BACKGROUND ===== */

.stApp {
    background:
        radial-gradient(ellipse at top left, #f5d9d4 0%, transparent 45%),
        linear-gradient(135deg, #f8eee9, #ead8d3 55%, #f5e7df);
    color: #38232b;
}

/* MAIN CONTENT */

[data-testid="stAppViewContainer"] .main,
[data-testid="stAppViewContainer"] .main p,
[data-testid="stAppViewContainer"] .main label,
[data-testid="stAppViewContainer"] .main h1,
[data-testid="stAppViewContainer"] .main h2,
[data-testid="stAppViewContainer"] .main h3,
[data-testid="stAppViewContainer"] .main h4,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] {
    color: #241820;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* ===== TRANSPARENT TOP NAVBAR / HEADER ===== */

[data-testid="stHeader"] {
    background: rgba(0, 0, 0, 0) !important;
}

[data-testid="stToolbar"] {
    background: transparent !important;
}

[data-testid="stDecoration"] {
    background: transparent !important;
}

[data-testid="stHeader"] button,
[data-testid="stToolbar"] button {
    color: #432532 !important;
}

/* ===== SIDEBAR ===== */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #432532, #291923);
    border-right: 1px solid rgba(255,255,255,0.12);
}

[data-testid="stSidebar"] * {
    color: #f8e9e8;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
    color: #f3c5c5;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.15);
}

/* SIDEBAR RADIO NAVIGATION */

[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 10px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(255,255,255,0.07);
    padding: 11px 14px;
    border-radius: 12px;
    transition: 0.2s ease;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(255,255,255,0.16);
}

/* ===== HEADINGS ===== */

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #432532;
    letter-spacing: -1px;
}

.subtitle {
    font-size: 15px;
    color: #856b73;
    margin-bottom: 25px;
}

/* ===== HERO CARD ===== */

.hero-card {
    background: linear-gradient(115deg, #F3D8D2, #EBC8C9, #E9D7CE);
    padding: 34px;
    border-radius: 22px;
    color: #241820;
    box-shadow: 0 12px 30px rgba(83, 39, 58, 0.18);
    margin: 15px 0 25px 0;
}

.hero-card h2 {
    color: #241820;
    font-size: 29px;
    margin-bottom: 8px;
}

.hero-card p {
    color: #49343D;
    font-size: 15px;
}

/* ===== METRIC CARDS ===== */

.metric-card {
    background: rgba(255,255,255,0.68);
    backdrop-filter: blur(15px);
    padding: 23px;
    border-radius: 19px;
    border: 1px solid rgba(255,255,255,0.85);
    box-shadow: 0 8px 25px rgba(83,39,58,0.07);
    min-height: 115px;
}

.metric-label {
    color: #856b73;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #71384f;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

/* ===== RESULT CARDS ===== */

.result-card {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin: 15px 0;
    box-shadow: 0 8px 25px rgba(83,39,58,0.07);
}

.good-result {
    background: linear-gradient(135deg, #e0f0e7, #f2f8ef);
    border: 1px solid #b9d9c4;
    color: #286847;
}

.bad-result {
    background: linear-gradient(135deg, #f7dce0, #fbecef);
    border: 1px solid #e9b7c0;
    color: #9e344e;
}

.result-heading {
    font-size: 29px;
    font-weight: 800;
}

/* ===== BUTTONS ===== */

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(110deg, #88465f, #b45e78);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 46px;
    font-weight: 700;
    transition: 0.2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #69354c;
    color: white;
    border: none;
    transform: translateY(-2px);
}

/* ===== INPUT FIELDS ===== */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: rgba(255,255,255,0.85);
    border-radius: 10px;
    border-color: #d8bfc5;
}

.stSelectbox label,
.stNumberInput label {
    color: #573545 !important;
    font-weight: 600;
}

/* INPUT TEXT AND PLACEHOLDERS */

div[data-baseweb="select"] *,
div[data-baseweb="input"] input,
.stNumberInput input,
.stSelectbox [data-testid="stMarkdownContainer"] {
    color: #241820 !important;
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #59434C;
}

/* ===== SECTION CONTAINERS ===== */

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.48);
    border: 1px solid rgba(255,255,255,0.75);
    border-radius: 18px;
}

/* ===== DIVIDERS ===== */

hr {
    border-color: rgba(120,65,85,0.17);
}

/* ===== FOOTER ===== */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
:root {
    color-scheme: light;
    --ink: #172b3a;
    --muted: #647789;
    --navy: #102b3c;
    --teal: #087f82;
    --line: #e2e9ed;
}

.stApp {
    background:
        radial-gradient(ellipse at 92% 0%, rgba(196, 230, 224, 0.28), transparent 34%),
        #f4f7f8;
    color: var(--ink);
}

[data-testid="stAppViewContainer"] .main,
[data-testid="stAppViewContainer"] .main p,
[data-testid="stAppViewContainer"] .main label,
[data-testid="stAppViewContainer"] .main h1,
[data-testid="stAppViewContainer"] .main h2,
[data-testid="stAppViewContainer"] .main h3,
[data-testid="stAppViewContainer"] .main h4,
[data-testid="stAppViewContainer"] .main [data-testid="stMarkdownContainer"] {
    color: var(--ink);
}

.block-container {
    max-width: 1380px;
    padding-top: 2.4rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    background: transparent !important;
}

[data-testid="stHeader"] button,
[data-testid="stToolbar"] button {
    color: var(--ink) !important;
}

[data-testid="stSidebar"] button[aria-label*="sidebar" i],
[data-testid="stHeader"] button[aria-label*="sidebar" i] {
    background: rgba(8,127,130,0.12) !important;
    border: 1px solid rgba(8,127,130,0.28) !important;
    border-radius: 10px;
    color: #087f82 !important;
    min-height: 38px;
    min-width: 38px;
}

[data-testid="stSidebar"] button[aria-label*="sidebar" i]:hover,
[data-testid="stHeader"] button[aria-label*="sidebar" i]:hover {
    background: rgba(8,127,130,0.22) !important;
}

[data-testid="stHeader"] button[aria-label="Expand sidebar"]::after {
    content: "Open";
}

[data-testid="stHeader"] button[aria-label="Expand sidebar"] {
    position: relative;
    justify-content: center;
    padding: 0;
    width: 90px;
}

[data-testid="stHeader"] button[aria-label="Expand sidebar"] > span {
    left: 8px;
    position: absolute;
}

[data-testid="stHeader"] button[aria-label="Expand sidebar"]::after {
    left: 50%;
    margin-left: 0;
    position: absolute;
    transform: translateX(-50%);
}

[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]::after {
    content: "Hide sidebar";
}

[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] {
    position: relative;
    justify-content: center;
    padding: 0;
    width: 130px;
}

[data-testid="stSidebar"] button[aria-label="Collapse sidebar"] > span {
    left: 8px;
    position: absolute;
}

[data-testid="stHeader"] button[aria-label="Expand sidebar"]::after,
[data-testid="stSidebar"] button[aria-label="Collapse sidebar"]::after {
    font-size: 12px;
    font-weight: 650;
    left: 50%;
    margin-left: 0;
    position: absolute;
    transform: translateX(-50%);
    white-space: nowrap;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102b3c 0%, #173c4a 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

[data-testid="stSidebar"] * {
    color: #e8f1f3;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #a9c1c8;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.13);
}

[data-testid="stSidebar"] div[role="radiogroup"] {
    align-items: stretch;
    gap: 7px;
    width: 100%;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    box-sizing: border-box;
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 10px 12px;
    transition: background 160ms ease, border-color 160ms ease;
    width: 100%;
}

[data-testid="stSidebar"] div[role="radiogroup"] label > div {
    box-sizing: border-box;
    width: 100%;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(8,127,130,0.18);
}

[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {
    background: rgba(8,127,130,0.3);
    border-color: rgba(123,212,196,0.5);
}

[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
    background-color: #087f82 !important;
    border-color: #087f82 !important;
}

.main-title {
    color: var(--ink);
    font-size: clamp(30px, 3vw, 38px);
    font-weight: 760;
    letter-spacing: -1.15px;
}

.subtitle {
    color: var(--muted);
    font-size: 15px;
    margin: 4px 0 24px;
}

.hero-card {
    position: relative;
    overflow: hidden;
    background:
        radial-gradient(circle at 90% 15%, rgba(77, 177, 165, 0.3), transparent 30%),
        linear-gradient(118deg, #102b3c 0%, #174253 72%, #1c5960 100%);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 22px;
    box-shadow: 0 16px 38px rgba(16, 43, 60, 0.14);
    color: #ffffff;
    margin: 16px 0 24px;
    padding: 32px 36px;
}

.hero-card h2,
.hero-card p {
    color: #ffffff !important;
}

.hero-card h2 {
    font-size: clamp(24px, 2.4vw, 31px);
    letter-spacing: -0.5px;
    margin: 4px 0 9px;
}

.hero-card p {
    color: #d3e2e6 !important;
    font-size: 15px;
    max-width: 680px;
}

.hero-eyebrow {
    color: #9ce0d4;
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.metric-card {
    background: rgba(255,255,255,0.9);
    border: 1px solid var(--line);
    border-radius: 17px;
    box-shadow: 0 5px 18px rgba(16, 43, 60, 0.045);
    min-height: 120px;
    padding: 21px 23px;
    transition: box-shadow 160ms ease, transform 160ms ease;
}

.workflow-card {
    box-sizing: border-box;
    height: 190px;
    width: 100%;
}

.assessment-card {
    align-items: flex-start;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    height: 380px;
    justify-content: center;
    width: 100%;
}

.assessment-card h3 {
    margin: 0 0 14px;
}

.assessment-card p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
}

.assessment-card .assessment-note {
    border-left: 3px solid #087f82;
    margin-top: 8px;
    padding-left: 12px;
}

.metric-card:hover {
    box-shadow: 0 10px 24px rgba(16, 43, 60, 0.09);
    transform: translateY(-2px);
}

.metric-label {
    color: var(--muted);
    font-size: 11px;
    font-weight: 750;
    letter-spacing: 0.8px;
}

.metric-value {
    color: var(--navy);
    font-size: 31px;
    font-weight: 780;
    letter-spacing: -0.6px;
    margin-top: 9px;
}

.result-card {
    border-radius: 18px;
    box-shadow: 0 8px 22px rgba(16, 43, 60, 0.06);
    margin: 16px 0 20px;
    padding: 27px;
}

.good-result {
    background: linear-gradient(135deg, #e8f5ef, #f4faf7);
    border: 1px solid #c6e4d4;
    color: #176645;
}

.bad-result {
    background: linear-gradient(135deg, #fff0ed, #fff8f6);
    border: 1px solid #f0d0c8;
    color: #a44338;
}

.result-heading {
    font-size: 27px;
    font-weight: 760;
    letter-spacing: -0.4px;
}

.about-card {
    background: rgba(255, 255, 255, 0.94);
    border: 1px solid var(--line);
    border-radius: 18px;
    box-shadow: 0 7px 20px rgba(16, 43, 60, 0.055);
    box-sizing: border-box;
    height: 230px;
    margin-bottom: 18px;
    padding: 24px 26px;
    width: 100%;
}

.about-card h3 {
    color: var(--navy);
    font-size: 18px;
    margin: 0 0 12px;
}

.about-card p,
.about-card li {
    color: var(--ink);
    font-size: 14px;
    line-height: 1.65;
}

.about-card ul {
    margin: 0;
    padding-left: 20px;
}

.about-card a {
    display: inline-block;
    background: rgba(8, 127, 130, 0.1);
    border: 1px solid rgba(8, 127, 130, 0.18);
    border-radius: 9px;
    color: #087f82;
    font-size: 13px;
    font-weight: 700;
    margin-top: 10px;
    padding: 9px 12px;
    text-decoration: none;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(110deg, #087f82, #119a91);
    border: 1px solid transparent;
    border-radius: 11px;
    color: #ffffff;
    font-weight: 700;
    min-height: 45px;
    transition: background 150ms ease, box-shadow 150ms ease, transform 150ms ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #086c70;
    border-color: transparent;
    box-shadow: 0 5px 14px rgba(8, 127, 130, 0.2);
    color: #ffffff;
    transform: translateY(-1px);
}

div.stButton > button:focus-visible,
div.stFormSubmitButton > button:focus-visible {
    box-shadow: 0 0 0 3px rgba(8, 127, 130, 0.25);
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #ffffff;
    border-color: #d6e0e5;
    border-radius: 10px;
}

.stSelectbox label,
.stNumberInput label,
.stTextInput label {
    color: #087f82 !important;
    font-size: 13px;
    font-weight: 650;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input,
.stNumberInput input,
.stTextInput input {
    color: #087f82 !important;
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.72);
    border: 1px solid var(--line);
    border-radius: 17px;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 15px 17px;
}

[data-testid="stMetricLabel"] {
    color: var(--muted);
}

[data-testid="stMetricValue"] {
    color: var(--navy);
}

[data-testid="stProgress"] > div > div > div {
    background: #0e9188;
}

hr {
    border-color: #dfe7ea;
}

@media (max-width: 700px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }

    .about-card {
        height: auto;
        min-height: 190px;
        margin-bottom: 12px;
        padding: 20px;
    }

    .workflow-card,
    .assessment-card {
        height: auto;
        min-height: 190px;
    }

    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        width: 100% !important;
    }

    [data-testid="stHorizontalBlock"] > div {
        width: 100% !important;
        min-width: 100% !important;
    }

    [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 0.9rem !important;
    }

    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        width: 100% !important;
        min-width: 100% !important;
        max-width: 100% !important;
    }

    .main-title {
        font-size: 30px;
        letter-spacing: -0.8px;
    }

    .hero-card {
        border-radius: 17px;
        margin: 12px 0 18px;
        padding: 23px 20px;
    }

    .hero-card h2 {
        font-size: 24px;
    }

    .hero-eyebrow {
        letter-spacing: 1px;
        overflow-wrap: anywhere;
    }

    .metric-card {
        padding: 17px;
        min-height: auto;
    }

    .metric-value {
        font-size: 28px;
    }

    [data-testid="stSidebar"] {
        min-width: min(82vw, 320px);
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        min-height: 48px;
    }
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        scroll-behavior: auto !important;
        transition-duration: 0.01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)


def navigate_to_prediction():
    st.session_state["page_navigation"] = "Predict Risk"



# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 💳 Credit Risk AI")

    st.caption("Machine Learning Prediction System")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        ["Dashboard", "Predict Risk", "About Project"],
        label_visibility="visible",
        key="page_navigation"
    )

    st.divider()

    st.markdown("### 🤖 Model Status")

    st.success("Model Loaded Successfully")

    st.caption("Powered by Python & Scikit-learn")

    st.divider()

    st.caption("Credit Risk Prediction System")
    st.caption("Educational ML Project")


# ==========================================
# 6. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Credit risk overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">A clear view of your dataset and applicant risk assessments.</div>',
        unsafe_allow_html=True
    )

    good_count = (dataset["credit_risk"] == "Good").sum()
    bad_count = (dataset["credit_risk"] == "Bad").sum()

    # HERO SECTION

    st.markdown("""
    <div class="hero-card">
        <div class="hero-eyebrow">Credit Risk Intelligence</div>
        <h2>Understand risk. Make informed decisions.</h2>
        <p>
            Explore historical credit outcomes and assess an applicant with
            a machine learning model trained on credit data.
        </p>
        <div class="hero-eyebrow">Dataset insights &nbsp; · &nbsp; Applicant assessment &nbsp; · &nbsp; Model probabilities</div>
    </div>
    """, unsafe_allow_html=True)

    # METRIC CARDS

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">DATASET RECORDS</div>
            <div class="metric-value">{len(dataset):,}</div>
            <div style="color:#647789;font-size:12px;">Historical applicants</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">GOOD CREDIT RECORDS</div>
            <div class="metric-value">{good_count:,}</div>
            <div style="color:#27805d;font-size:12px;">{good_count / max(len(dataset), 1):.1%} of records</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">BAD CREDIT RECORDS</div>
            <div class="metric-value">{bad_count:,}</div>
            <div style="color:#b45e50;font-size:12px;">{bad_count / max(len(dataset), 1):.1%} of records</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # ANALYTICS SECTION

    left, right = st.columns(2)

    with left:

        st.markdown("### Risk distribution")

        st.markdown(
            '<div style="color:#856b73;font-size:13px;">'
            'Historical outcomes across the dataset'
            '</div>',
            unsafe_allow_html=True
        )

        risk_counts = dataset["credit_risk"].value_counts()
        chart_labels = ["Good", "Bad"]
        chart_values = [risk_counts.get(label, 0) for label in chart_labels]
        chart_colors = ["#087f82", "#d98b73"]

        figure, axis = plt.subplots(figsize=(7, 4))
        wedges, _, _ = axis.pie(
            chart_values,
            colors=chart_colors,
            startangle=90,
            wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 3},
            autopct=lambda value: f"{value:.1f}%",
            pctdistance=0.78
        )
        axis.text(
            0,
            0,
            f"{len(dataset):,}\nRecords",
            ha="center",
            va="center",
            color="#172b3a",
            fontsize=12,
            fontweight="bold"
        )
        axis.legend(
            wedges,
            chart_labels,
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.12)
        )
        axis.set_aspect("equal")
        figure.patch.set_alpha(0)
        axis.patch.set_alpha(0)
        plt.tight_layout()

        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

    with right:

        st.markdown("### New assessment")

        st.markdown("""
        <div class="metric-card assessment-card">
            <h3>Assess an applicant</h3>
            <p>
                Enter an applicant's personal, financial, and loan details to
                receive a predicted Good or Bad credit-risk category and
                estimated class probabilities.
            </p>
            <p class="assessment-note">
                This educational tool helps explore how the model responds to
                applicant information. Its predictions are not lending advice.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        st.button(
            "Start Prediction →",
            use_container_width=True,
            on_click=navigate_to_prediction
        )

    st.divider()

    st.markdown("### From application to assessment")

    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown("""
        <div class="metric-card workflow-card">
            <h3 style="color:#087f82;">01</h3>
            <h4 style="color:#102b3c;">Applicant profile</h4>
            <p style="color:#647789;">
                Add the personal, financial, and loan details.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with step2:
        st.markdown("""
        <div class="metric-card workflow-card">
            <h3 style="color:#087f82;">02</h3>
            <h4 style="color:#102b3c;">Model analysis</h4>
            <p style="color:#647789;">
                The trained model evaluates the supplied information.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with step3:
        st.markdown("""
        <div class="metric-card workflow-card">
            <h3 style="color:#087f82;">03</h3>
            <h4 style="color:#102b3c;">Risk estimate</h4>
            <p style="color:#647789;">
                Review the predicted category and probabilities.
            </p>
        </div>
        """, unsafe_allow_html=True)

# ==========================================
# 7. PREDICTION PAGE
# ==========================================

elif page == "Predict Risk":

    st.markdown(
        '<div class="main-title">Credit Risk Assessment</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter applicant information to generate a prediction.</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Complete the three sections below. The model uses all 20 applicant "
        "attributes to generate its estimate."
    )

    input_values = {}

    with st.form("applicant_form"):

        st.markdown("### 👤 Personal Information")

        personal_fields = [
            "Attribute9",
            "Attribute13",
            "Attribute17",
            "Attribute18",
            "Attribute19",
            "Attribute20"
        ]

        financial_fields = [
            "Attribute1",
            "Attribute3",
            "Attribute6",
            "Attribute7",
            "Attribute8",
            "Attribute11",
            "Attribute12",
            "Attribute14",
            "Attribute15",
            "Attribute16"
        ]

        loan_fields = [
            "Attribute2",
            "Attribute4",
            "Attribute5",
            "Attribute10"
        ]

        def render_fields(fields):

            columns = st.columns(2)

            for index, feature in enumerate(fields):

                with columns[index % 2]:

                    label = feature_labels[feature]

                    if feature in numerical_features:

                        minimum = int(dataset[feature].min())
                        maximum = int(dataset[feature].max())
                        default = int(dataset[feature].median())

                        input_values[feature] = st.number_input(
                            label,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            help=feature_descriptions[feature],
                            key=f"input_{feature}"
                        )

                    else:

                        options = sorted(
                            dataset[feature].dropna().unique().tolist(),
                            key=str
                        )

                        code_labels = CATEGORY_LABELS.get(feature, {})

                        def show_category(value):
                            description = code_labels.get(str(value))
                            if description:
                                return f"{description} ({value})"
                            return str(value)

                        selected_value = st.selectbox(
                            label,
                            options + ["Custom"],
                            format_func=lambda value: (
                                "✏️ Enter a category code..."
                                if value == "Custom"
                                else show_category(value)
                            ),
                            help=(
                                feature_descriptions[feature]
                                + " Choose a known category, or select Custom "
                                  "to enter a valid code manually."
                            ),
                            key=f"input_{feature}"
                        )

                        if selected_value == "Custom":
                            custom_value = st.text_input(
                                f"Enter {label} code",
                                placeholder="Example: A121",
                                help=(
                                    "Enter a category code that exists in "
                                    "this field's training data."
                                ),
                                key=f"custom_{feature}"
                            ).strip().upper()

                            if custom_value and custom_value in options:
                                input_values[feature] = custom_value
                            else:
                                input_values[feature] = None
                                if custom_value:
                                    st.caption(
                                        "This code is not present in the "
                                        "training categories for this field."
                                    )
                        else:
                            input_values[feature] = selected_value

        render_fields(personal_fields)

        st.divider()

        st.markdown("### 💰 Financial Information")

        render_fields(financial_fields)

        st.divider()

        st.markdown("### 🏦 Loan Information")

        render_fields(loan_fields)

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Analyze Credit Risk",
            use_container_width=True
        )

    # ======================================
    # 8. PREDICTION AND FEATURE ENGINEERING
    # ======================================

    if submitted:

        invalid_custom_fields = [
            feature for feature, value in input_values.items()
            if value is None
        ]

        if invalid_custom_fields:
            invalid_labels = [
                feature_labels[feature]
                for feature in invalid_custom_fields
            ]
            st.error(
                "Please enter a valid category code for: "
                + ", ".join(invalid_labels)
                + ". Custom values must match a category present in the "
                  "training dataset."
            )
            st.stop()

        applicant = pd.DataFrame([input_values])

        # Credit Amount Per Month
        applicant["credit_amount_per_month"] = (
            applicant["Attribute5"] / applicant["Attribute2"]
        )

        # Age Group
        applicant["age_group"] = pd.cut(
            applicant["Attribute13"],
            bins=[0, 25, 35, 50, float("inf")],
            labels=["Young", "Adult", "Middle_Aged", "Senior"]
        ).astype(str)

        # Loan Duration Category
        applicant["loan_duration_category"] = pd.cut(
            applicant["Attribute2"],
            bins=[0, 12, 36, float("inf")],
            labels=["Short_Term", "Medium_Term", "Long_Term"]
        ).astype(str)

        # Credit Amount Category
        applicant["credit_amount_category"] = pd.cut(
            applicant["Attribute5"],
            bins=[0, 2000, 5000, float("inf")],
            labels=["Low", "Medium", "High"]
        ).astype(str)

        # Match Training Feature Order
        expected_features = list(model.feature_names_in_)

        applicant = applicant[expected_features]

        # Model Prediction
        prediction = model.predict(applicant)[0]

        probabilities = model.predict_proba(applicant)[0]

        probability_values = dict(
            zip(model.classes_, probabilities)
        )

        good_probability = probability_values.get("Good", 0)
        bad_probability = probability_values.get("Bad", 0)

        # ==================================
        # 9. DISPLAY PREDICTION RESULTS
        # ==================================

        st.divider()

        st.markdown("## 📊 Assessment Results")

        if prediction == "Good":

            st.markdown("""
            <div class="result-card good-result">
                <div style="font-size:40px;">✓</div>
                <div class="result-heading">Good Credit Risk</div>
                <div>Model classified this applicant in the Good category.</div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card bad-result">
                <div style="font-size:40px;">!</div>
                <div class="result-heading">Bad Credit Risk</div>
                <div>Model classified this applicant in the Bad category.</div>
            </div>
            """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Good Risk Probability",
                f"{good_probability * 100:.2f}%"
            )

            st.progress(float(good_probability))

        with col2:

            st.metric(
                "Bad Risk Probability",
                f"{bad_probability * 100:.2f}%"
            )

            st.progress(float(bad_probability))

        st.caption(
            "These are model-estimated class probabilities, not guarantees "
            "of repayment or default."
        )

        with st.expander("👁 View Applicant Information"):

            readable_data = {
                feature_labels[key]: value
                for key, value in input_values.items()
            }

            st.dataframe(
                pd.DataFrame([readable_data]),
                use_container_width=True
            )

        st.warning(
            "This is an educational machine learning prototype. "
            "Do not use its output as the sole basis for actual lending decisions."
        )

# ==========================================
# 10. ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Learn about the technology behind Credit Risk AI.</div>',
        unsafe_allow_html=True
    )

    overview, dataset_card = st.columns(2)

    with overview:
        st.markdown("""
        <div class="about-card">
            <h3>Project overview</h3>
            <p>
                Credit Risk Prediction is a machine learning application that
                classifies applicants into Good or Bad credit risk categories
                using historical credit data.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with dataset_card:
        st.markdown("""
        <div class="about-card">
            <h3>Dataset</h3>
            <p>
                The project uses the German Credit Risk Dataset from the UCI
                Machine Learning Repository.
            </p>
            <a href="https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data"
               target="_blank" rel="noopener noreferrer">
                Explore the UCI dataset
            </a>
        </div>
        """, unsafe_allow_html=True)

    models, technologies = st.columns(2)

    with models:
        st.markdown("""
        <div class="about-card">
            <h3>Model approaches</h3>
            <ul>
                <li>Logistic Regression</li>
                <li>Decision Tree Classifier</li>
                <li>Random Forest Classifier</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with technologies:
        st.markdown("""
        <div class="about-card">
            <h3>Built with</h3>
            <ul>
                <li>Python, Pandas, and NumPy</li>
                <li>Scikit-learn</li>
                <li>Streamlit</li>
                <li>Joblib</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "This is an educational prototype. Its predictions should not be "
        "used as the sole basis for actual lending decisions."
    )

# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#64748b;'>"
    "Credit Risk AI | Built with Python & Streamlit"
    "</center>",
    unsafe_allow_html=True
)
# for cheack 