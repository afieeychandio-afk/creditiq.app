import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CreditIQ — Smart Loan Decision System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── PAGE BACKGROUND ── */
.stApp {
    background: linear-gradient(160deg, #0F172A 0%, #1E1B4B 40%, #0F172A 70%, #1a0a2e 100%);
    min-height: 100vh;
}
.main .block-container {
    padding: 0 1.2rem 2rem 1.2rem !important;
    max-width: 1200px !important;
}

/* ── TOP NAVBAR ── */
.navbar {
    background: rgba(15,23,42,0.95);
    backdrop-filter: blur(12px);
    border-bottom: 2px solid transparent;
    border-image: linear-gradient(90deg, #6366F1, #8B5CF6, #06B6D4, #10B981) 1;
    padding: 0.75rem 1.5rem;
    margin: 0 -1.2rem 1.8rem -1.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
    box-shadow: 0 4px 24px rgba(99,102,241,0.2);
}
.navbar-logo {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.1rem, 2.5vw, 1.5rem);
    font-weight: 800;
    background: linear-gradient(90deg, #818CF8, #34D399, #60A5FA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
    white-space: nowrap;
}
.navbar-center {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.nav-chip {
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.4);
    color: #A5B4FC;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: clamp(0.62rem, 1.2vw, 0.72rem);
    font-weight: 600;
    letter-spacing: 0.04em;
    white-space: nowrap;
}
.nav-chip.green { background:rgba(16,185,129,0.15); border-color:rgba(16,185,129,0.4); color:#6EE7B7; }
.nav-chip.blue  { background:rgba(6,182,212,0.15);  border-color:rgba(6,182,212,0.4);  color:#67E8F9; }
.navbar-tagline {
    font-size: clamp(0.65rem, 1.2vw, 0.78rem);
    color: #64748B;
    white-space: nowrap;
}

/* ── HERO ── */
.hero-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.6rem, 4vw, 2.6rem);
    font-weight: 800;
    background: linear-gradient(135deg, #818CF8 0%, #34D399 55%, #60A5FA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}
.hero-sub {
    color: #64748B;
    font-size: clamp(0.82rem, 1.5vw, 0.95rem);
    margin-bottom: 1.2rem;
    line-height: 1.5;
}

/* ── SIDEBAR ── */
div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 50%, #0F172A 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.3) !important;
}
div[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.5rem !important;
}

/* Sidebar label text */
div[data-testid="stSidebar"] label,
div[data-testid="stSidebar"] .stSelectbox label,
div[data-testid="stSidebar"] .stSlider label,
div[data-testid="stSidebar"] .stNumberInput label {
    color: #CBD5E1 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

/* Selectbox visible text */
div[data-testid="stSidebar"] div[data-baseweb="select"] span,
div[data-testid="stSidebar"] div[data-baseweb="select"] div {
    color: #F1F5F9 !important;
    font-size: 0.85rem !important;
}
div[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background: rgba(30,27,75,0.8) !important;
    border: 1px solid rgba(99,102,241,0.45) !important;
    border-radius: 8px !important;
}
div[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
    border-color: rgba(129,140,248,0.7) !important;
}

/* Dropdown menu options */
div[data-baseweb="popover"] div[role="option"],
div[data-baseweb="popover"] li {
    color: #F1F5F9 !important;
    background: #1E1B4B !important;
    font-size: 0.85rem !important;
}
div[data-baseweb="popover"] div[role="option"]:hover {
    background: rgba(99,102,241,0.3) !important;
}
div[data-baseweb="popover"] { background: #1E1B4B !important; border: 1px solid rgba(99,102,241,0.4) !important; }

/* Number inputs */
div[data-testid="stSidebar"] input[type="number"] {
    color: #F1F5F9 !important;
    background: rgba(30,27,75,0.8) !important;
    border: 1px solid rgba(99,102,241,0.4) !important;
    border-radius: 8px !important;
    font-size: 0.88rem !important;
}

/* Slider track */
div[data-testid="stSidebar"] div[data-testid="stSlider"] div[data-baseweb="slider"] div {
    background: linear-gradient(90deg, #6366F1, #8B5CF6) !important;
}

/* Slider value text */
div[data-testid="stSidebar"] div[data-testid="stSlider"] p {
    color: #A5B4FC !important;
    font-size: 0.8rem !important;
}

.sidebar-section {
    background: rgba(99,102,241,0.07);
    border: 1px solid rgba(99,102,241,0.22);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.9rem;
}
.sidebar-heading {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    padding-bottom: 0.5rem;
    margin-bottom: 0.7rem;
    border-bottom: 1px solid rgba(99,102,241,0.2);
}
.sidebar-heading.purple { color: #A5B4FC; }
.sidebar-heading.teal   { color: #6EE7B7; }
.sidebar-heading.sky    { color: #7DD3FC; }

/* ── TABS ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    gap: 6px !important;
    border-bottom: 2px solid rgba(99,102,241,0.25) !important;
    padding-bottom: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: rgba(30,27,75,0.5) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-bottom: none !important;
    border-radius: 10px 10px 0 0 !important;
    color: #94A3B8 !important;
    font-weight: 600 !important;
    font-size: clamp(0.75rem, 1.4vw, 0.88rem) !important;
    padding: 0.55rem clamp(0.6rem, 1.5vw, 1.2rem) !important;
    transition: all 0.22s cubic-bezier(0.34,1.56,0.64,1) !important;
    white-space: nowrap !important;
}
.stTabs [data-baseweb="tab"]:hover {
    background: rgba(99,102,241,0.2) !important;
    color: #E2E8F0 !important;
    border-color: rgba(129,140,248,0.55) !important;
    transform: translateY(-3px) !important;
    box-shadow: 0 -5px 18px rgba(99,102,241,0.25), 0 2px 8px rgba(99,102,241,0.1) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(160deg, rgba(99,102,241,0.3) 0%, rgba(139,92,246,0.2) 50%, rgba(6,182,212,0.15) 100%) !important;
    border-color: rgba(129,140,248,0.7) !important;
    color: #E2E8F0 !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 -6px 22px rgba(99,102,241,0.35), inset 0 1px 0 rgba(165,180,252,0.25) !important;
}
.stTabs [data-baseweb="tab-panel"] {
    background: rgba(15,23,42,0.6) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-top: none !important;
    border-radius: 0 12px 12px 12px !important;
    padding: clamp(0.8rem, 2vw, 1.5rem) !important;
    margin-top: 0 !important;
}

/* ── METRIC CARDS ── */
.kpi-card {
    border-radius: 14px;
    padding: clamp(0.8rem, 1.5vw, 1.2rem) clamp(0.6rem, 1.2vw, 1rem);
    text-align: center;
    margin-bottom: 0.8rem;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    cursor: default;
}
.kpi-card:hover { transform: translateY(-4px); }
.kpi-card.indigo{ background:rgba(99,102,241,0.1); border:1px solid rgba(99,102,241,0.35); }
.kpi-card.emerald{ background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.35); }
.kpi-card.amber { background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.35); }
.kpi-card.violet{ background:rgba(139,92,246,0.1); border:1px solid rgba(139,92,246,0.35); }
.kpi-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.4rem, 3vw, 2rem);
    font-weight: 800;
    line-height: 1;
}
.kpi-label {
    font-size: clamp(0.65rem, 1.1vw, 0.72rem);
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 0.4rem;
    line-height: 1.3;
}

/* ── RESULT BADGES ── */
.badge-ok  { background:linear-gradient(135deg,#064E3B,#065F46); border:1px solid #34D399; color:#6EE7B7; padding:0.5rem 1.2rem; border-radius:25px; font-weight:700; font-size:clamp(0.85rem,1.6vw,1rem); display:inline-block; box-shadow:0 0 18px rgba(52,211,153,0.3); }
.badge-mid { background:linear-gradient(135deg,#78350F,#92400E); border:1px solid #FBBF24; color:#FDE68A; padding:0.5rem 1.2rem; border-radius:25px; font-weight:700; font-size:clamp(0.85rem,1.6vw,1rem); display:inline-block; box-shadow:0 0 18px rgba(251,191,36,0.3); }
.badge-no  { background:linear-gradient(135deg,#7F1D1D,#991B1B); border:1px solid #F87171; color:#FECACA; padding:0.5rem 1.2rem; border-radius:25px; font-weight:700; font-size:clamp(0.85rem,1.6vw,1rem); display:inline-block; box-shadow:0 0 18px rgba(248,113,113,0.3); }

/* ── RESULT CARD ── */
.result-card {
    background: rgba(15,23,42,0.85);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 16px;
    padding: clamp(1rem, 2vw, 1.6rem);
    box-shadow: 0 4px 30px rgba(99,102,241,0.12), inset 0 1px 0 rgba(165,180,252,0.08);
}
.result-score {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(2.2rem, 5vw, 3.2rem);
    font-weight: 800;
    line-height: 1;
    margin: 0.6rem 0 0.2rem;
}
.result-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.4rem 0;
    border-bottom: 1px solid rgba(99,102,241,0.12);
    font-size: clamp(0.75rem, 1.3vw, 0.82rem);
}
.result-row:last-child { border-bottom: none; }
.result-row-label { color: #64748B; }
.section-hdr {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(0.85rem, 1.5vw, 1rem);
    font-weight: 700;
    color: #C7D2FE;
    margin: 1rem 0 0.7rem;
    padding-left: 0.6rem;
    border-left: 3px solid #6366F1;
}

/* ── MAIN BUTTON ── */
.stButton > button {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #2563EB 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: clamp(0.82rem, 1.5vw, 0.95rem) !important;
    padding: 0.65rem 1.2rem !important;
    width: 100% !important;
    transition: all 0.22s ease !important;
    box-shadow: 0 4px 16px rgba(99,102,241,0.45) !important;
    letter-spacing: 0.03em !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(99,102,241,0.65) !important;
}
.stButton > button:active { transform: scale(0.98) !important; }

/* ── DOWNLOAD BUTTON ── */
.stDownloadButton > button {
    background: rgba(16,185,129,0.12) !important;
    border: 1px solid rgba(16,185,129,0.45) !important;
    color: #6EE7B7 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
}
.stDownloadButton > button:hover {
    background: rgba(16,185,129,0.22) !important;
    box-shadow: 0 4px 14px rgba(16,185,129,0.3) !important;
    transform: translateY(-1px) !important;
}

/* ── DATAFRAME ── */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── RESPONSIVE charts ── */
.plot-container { width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ─── DATASET ──────────────────────────────────────────────────
@st.cache_data
def generate_dataset(n=2000, seed=42):
    np.random.seed(seed)
    income          = np.random.normal(55000, 22000, n).clip(8000, 200000)
    debt_ratio      = np.random.beta(2, 5, n)
    payment_history = np.random.beta(7, 2, n)
    credit_history  = np.random.randint(0, 30, n)
    num_accounts    = np.random.randint(1, 20, n)
    loan_amount     = np.random.normal(15000, 8000, n).clip(1000, 80000)
    employment_yrs  = np.random.exponential(5, n).clip(0, 40)
    score = (
        0.30 * (income / 200000)
      + 0.25 * payment_history
      - 0.20 * debt_ratio
      + 0.10 * (credit_history / 30)
      + 0.10 * (employment_yrs / 40)
      + 0.05 * (num_accounts / 20)
      - 0.10 * (loan_amount / 80000)
      + np.random.normal(0, 0.05, n)
    )
    return pd.DataFrame({
        "Monthly Income ($)":       (income / 12).round(0),
        "Debt Burden (%)":          (debt_ratio * 100).round(1),
        "On-Time Payments (%)":     (payment_history * 100).round(1),
        "Credit Account Age (Yrs)": credit_history,
        "Number of Loans/Cards":    num_accounts,
        "Requested Loan ($)":       loan_amount.round(0),
        "Years at Job":             employment_yrs.round(1),
        "Loan Approved":            (score > 0.42).astype(int),
    })


@st.cache_resource
def train_models(_seed=42):
    df = generate_dataset()
    raw_cols = ["Monthly Income ($)", "Debt Burden (%)", "On-Time Payments (%)",
                "Credit Account Age (Yrs)", "Number of Loans/Cards",
                "Requested Loan ($)", "Years at Job"]
    X = df[raw_cols]
    y = df["Loan Approved"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    Xtr_sc = scaler.fit_transform(X_train)
    Xte_sc = scaler.transform(X_test)

    mdl_map = {
        "Smart AI Scoring (Best Accuracy)":       RandomForestClassifier(n_estimators=200, random_state=42, max_depth=12),
        "Fast Linear Scoring (Quick Decision)":   LogisticRegression(max_iter=1000, random_state=42),
        "Rule-Based Decision Tree (Explainable)": DecisionTreeClassifier(max_depth=7, random_state=42),
    }
    results = {}
    for name, mdl in mdl_map.items():
        lr = "Linear" in name
        mdl.fit(Xtr_sc if lr else X_train, y_train)
        proba = mdl.predict_proba(Xte_sc if lr else X_test)[:, 1]
        pred  = mdl.predict(Xte_sc if lr else X_test)
        fpr, tpr, _ = roc_curve(y_test, proba)
        results[name] = {
            "model": mdl, "scaler": scaler if lr else None,
            "precision": precision_score(y_test, pred),
            "recall":    recall_score(y_test, pred),
            "f1":        f1_score(y_test, pred),
            "roc_auc":   roc_auc_score(y_test, proba),
            "cm":        confusion_matrix(y_test, pred),
            "fpr": fpr, "tpr": tpr,
        }
    return results, scaler


# ─── NAVBAR ───────────────────────────────────────────────────
st.markdown("""
<div class="navbar">
  <div class="navbar-logo">💳 CreditIQ</div>
  <div class="navbar-center">
    <span class="nav-chip">AI LOAN APPROVAL SYSTEM</span>
    <span class="nav-chip green">● Live</span>
    <span class="nav-chip blue">● Risk Engine Ready</span>
  </div>
  <div class="navbar-tagline">Instant credit decisions powered by AI</div>
</div>
""", unsafe_allow_html=True)


# ─── SIDEBAR ──────────────────────────────────────────────────
df = generate_dataset()
results, master_scaler = train_models()

with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:0.5rem 0 1rem;">
      <div style="font-family:'Plus Jakarta Sans',sans-serif;font-size:1.15rem;font-weight:800;
           background:linear-gradient(135deg,#818CF8,#34D399);
           -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
        Loan Application Form
      </div>
      <div style="font-size:0.7rem;color:#475569;margin-top:0.2rem;letter-spacing:0.04em;">
        Fill in the applicant's details below
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Section 1 — Scoring Method
    st.markdown('<div class="sidebar-section"><div class="sidebar-heading purple">🤖 Scoring Method</div>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "How should we score this applicant?",
        [
            "Smart AI Scoring (Best Accuracy)",
            "Fast Linear Scoring (Quick Decision)",
            "Rule-Based Decision Tree (Explainable)",
        ],
        help="Smart AI is most accurate. Fast Linear is quick. Rule-Based shows reasons."
    )
    st.markdown('</div>', unsafe_allow_html=True)

    # Section 2 — Income & Loan
    st.markdown('<div class="sidebar-section"><div class="sidebar-heading teal">💰 Income & Loan Request</div>', unsafe_allow_html=True)
    income      = st.number_input("Annual Income ($)", 10000, 500000, 55000, step=1000,
                                  help="Applicant's total yearly income before tax")
    loan_amount = st.number_input("How much loan is needed? ($)", 1000, 200000, 15000, step=500,
                                  help="Total loan amount the applicant is requesting")
    st.markdown('</div>', unsafe_allow_html=True)

    # Section 3 — Risk Factors
    st.markdown('<div class="sidebar-section"><div class="sidebar-heading sky">📋 Financial Background</div>', unsafe_allow_html=True)
    debt_ratio     = st.slider("What % of income goes to existing debts?", 0.0, 1.0, 0.35, 0.01,
                               help="0 = no debt, 1 = all income used for debt. Lower is safer.")
    pay_history    = st.slider("How reliably did they pay bills before? (0–1)", 0.0, 1.0, 0.80, 0.01,
                               help="1 = always on time. 0 = frequent late payments.")
    credit_hist    = st.slider("How many years of credit history?", 0, 40, 5,
                               help="Longer history = more trusted borrower.")
    num_accounts   = st.slider("How many active credit cards / loans?", 1, 25, 6,
                               help="Too many can be risky; 3–8 is normal.")
    employment_yrs = st.slider("How long have they been employed? (Years)", 0, 45, 4,
                               help="Stable employment reduces default risk.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🔍  Check Loan Eligibility", use_container_width=True)


# ─── MAIN CONTENT ─────────────────────────────────────────────
st.markdown('<div class="hero-title">Smart Loan Decision System</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Enter applicant details on the left → Click "Check Loan Eligibility" → Get instant AI-powered credit decision</div>', unsafe_allow_html=True)

chosen = results[model_choice]

tab1, tab2, tab3 = st.tabs([
    "📊  How Accurate Is Our System?",
    "🔎  Check Loan Eligibility",
    "📁  Past Application Records",
])


# ── TAB 1: System Accuracy ────────────────────────────────────
with tab1:
    st.markdown('<div class="section-hdr">System Performance — How well does the AI approve/reject correctly?</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        ("Correct Approvals",    chosen["precision"], "#818CF8", "indigo",  "Out of everyone approved, how many were truly safe borrowers"),
        ("Caught Risky Cases",   chosen["recall"],    "#34D399", "emerald", "Out of all risky applicants, how many did the system catch"),
        ("Overall Accuracy",     chosen["f1"],        "#FBBF24", "amber",   "Balanced score combining both approval accuracy and risk detection"),
        ("Separation Strength",  chosen["roc_auc"],   "#A78BFA", "violet",  "How well the system separates good borrowers from bad ones"),
    ]
    for col, (label, val, colour, cls, tip) in zip([c1,c2,c3,c4], kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card {cls}" title="{tip}">
                <div class="kpi-val" style="color:{colour};">{val*100:.1f}%</div>
                <div class="kpi-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="section-hdr">Decision Results — Approved vs Flagged</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0F172A")
        cm = chosen["cm"]
        sns.heatmap(cm, annot=True, fmt="d",
                    cmap=sns.light_palette("#6366F1", as_cmap=True),
                    xticklabels=["AI Said: Risky", "AI Said: Safe"],
                    yticklabels=["Actually Risky", "Actually Safe"],
                    ax=ax, linewidths=1, linecolor="#0F172A",
                    annot_kws={"size":13, "weight":"bold", "color":"white"})
        ax.set_xlabel("AI Prediction", color="#64748B", fontsize=9)
        ax.set_ylabel("Real Outcome",  color="#64748B", fontsize=9)
        ax.set_title("How Often Was the AI Right?", color="#C7D2FE", fontsize=11, pad=10, fontweight="bold")
        ax.tick_params(colors="#94A3B8", labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_right:
        st.markdown('<div class="section-hdr">Scoring Method Comparison</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 3.8))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0F172A")
        pal = {
            "Smart AI Scoring (Best Accuracy)":       "#34D399",
            "Fast Linear Scoring (Quick Decision)":   "#60A5FA",
            "Rule-Based Decision Tree (Explainable)": "#FBBF24",
        }
        labels_short = {
            "Smart AI Scoring (Best Accuracy)":       "Smart AI",
            "Fast Linear Scoring (Quick Decision)":   "Fast Linear",
            "Rule-Based Decision Tree (Explainable)": "Rule-Based",
        }
        for name, res in results.items():
            ax.plot(res["fpr"], res["tpr"], lw=2.2,
                    label=f'{labels_short[name]} — {res["roc_auc"]*100:.1f}% accuracy',
                    color=pal[name])
        ax.fill_between(results["Smart AI Scoring (Best Accuracy)"]["fpr"],
                        results["Smart AI Scoring (Best Accuracy)"]["tpr"],
                        alpha=0.07, color="#34D399")
        ax.plot([0,1],[0,1],"--", color="#334155", lw=1)
        ax.set_xlabel("False Alarm Rate (Approving bad applicants)", color="#64748B", fontsize=8)
        ax.set_ylabel("True Detection Rate (Catching real risk)", color="#64748B", fontsize=8)
        ax.set_title("Which Scoring Method Is Most Reliable?", color="#C7D2FE", fontsize=10, pad=10, fontweight="bold")
        ax.tick_params(colors="#94A3B8", labelsize=7)
        ax.legend(fontsize=7.5, facecolor="#1E293B", labelcolor="#E2E8F0", edgecolor="#334155")
        for sp in ax.spines.values(): sp.set_edgecolor("#1F2937")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown('<div class="section-hdr">Side-by-Side Comparison of All Scoring Methods</div>', unsafe_allow_html=True)
    mdf = pd.DataFrame({
        labels_short[name]: {
            "Correct Approvals":  r["precision"]*100,
            "Caught Risky Cases": r["recall"]*100,
            "Overall Accuracy":   r["f1"]*100,
            "Separation Score":   r["roc_auc"]*100,
        }
        for name, r in results.items()
    }).T

    fig, ax = plt.subplots(figsize=(10, 3.2))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    x = np.arange(len(mdf))
    w = 0.19
    bc = ["#818CF8","#34D399","#FBBF24","#A78BFA"]
    for i,(metric,colour) in enumerate(zip(mdf.columns, bc)):
        bars = ax.bar(x+i*w, mdf[metric], w, label=metric,
                      color=colour, alpha=0.88, zorder=3, edgecolor="#0F172A", linewidth=0.5)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+0.4, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7, color="#94A3B8")
    ax.set_xticks(x+w*1.5)
    ax.set_xticklabels(mdf.index, color="#E2E8F0", fontsize=9)
    ax.set_ylim(0,115)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.legend(fontsize=8, facecolor="#1E293B", labelcolor="#E2E8F0", edgecolor="#334155")
    ax.set_title("Performance of Each Scoring Method", color="#C7D2FE", fontsize=11, pad=10, fontweight="bold")
    ax.grid(axis="y", color="#1E293B", linewidth=0.6, zorder=0)
    for sp in ax.spines.values(): sp.set_edgecolor("#1F2937")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    if "Smart AI" in model_choice:
        st.markdown('<div class="section-hdr">What Factors Matter Most in the Loan Decision?</div>', unsafe_allow_html=True)
        feat_labels = ["Annual Income", "How Much Debt They Have",
                       "Past Payment Behaviour", "Years of Credit History",
                       "Number of Active Loans/Cards", "Loan Amount Requested",
                       "Job Stability (Years Employed)"]
        fi = pd.Series(chosen["model"].feature_importances_*100, index=feat_labels).sort_values()
        fig, ax = plt.subplots(figsize=(9, 3.6))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0F172A")
        colors_fi = ["#34D399" if v==fi.max() else "#818CF8" if v>=fi.median() else "#334155"
                     for v in fi.values]
        ax.barh(fi.index, fi.values, color=colors_fi, edgecolor="#0F172A", linewidth=0.5)
        for i,v in enumerate(fi.values):
            ax.text(v+0.2, i, f"{v:.1f}%", va="center", fontsize=8, color="#94A3B8")
        ax.tick_params(colors="#94A3B8", labelsize=8)
        ax.set_xlabel("How much this factor affects the loan decision (%)", color="#64748B", fontsize=9)
        ax.set_title("Top Factors That Influence Loan Approval", color="#C7D2FE", fontsize=11, fontweight="bold", pad=10)
        ax.grid(axis="x", color="#1E293B", linewidth=0.6)
        for sp in ax.spines.values(): sp.set_edgecolor("#1F2937")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()


# ── TAB 2: Loan Eligibility Check ─────────────────────────────
with tab2:
    st.markdown('<div class="section-hdr">Applicant Risk Evaluation Result</div>', unsafe_allow_html=True)

    # Predict
    applicant = np.array([[income/12, debt_ratio*100, pay_history*100,
                           credit_hist, num_accounts, loan_amount, employment_yrs]])
    mdl    = chosen["model"]
    scl    = chosen["scaler"]
    X_in   = scl.transform(applicant) if scl else applicant
    prob   = float(mdl.predict_proba(X_in)[0][1])
    credit_score = int(300 + prob * 550)

    if credit_score >= 700:
        badge_html  = '<div class="badge-ok">✅ Loan Approved</div>'
        status_msg  = "Low risk borrower — meets all approval criteria."
        score_color = "#34D399"
        verdict     = "APPROVED"
    elif credit_score >= 580:
        badge_html  = '<div class="badge-mid">⚠️ Needs Manual Review</div>'
        status_msg  = "Borderline case — a loan officer should review this."
        score_color = "#FBBF24"
        verdict     = "MANUAL REVIEW"
    else:
        badge_html  = '<div class="badge-no">❌ Loan Declined</div>'
        status_msg  = "High risk borrower — does not meet approval criteria."
        score_color = "#F87171"
        verdict     = "DECLINED"

    col_left, col_right = st.columns([1, 2])

    with col_left:
        monthly_income = income / 12
        dti_pct        = debt_ratio * 100
        st.markdown(f"""
        <div class="result-card">
          {badge_html}
          <div class="result-score" style="color:{score_color};">{credit_score}</div>
          <div style="font-size:0.72rem;color:#475569;margin-bottom:0.8rem;">
            Credit Score (300 = Very Poor → 850 = Excellent)
          </div>
          <div style="background:rgba(99,102,241,0.08);border-left:3px solid {score_color};
               border-radius:0 8px 8px 0;padding:0.6rem 0.8rem;margin-bottom:0.9rem;">
            <div style="font-size:0.85rem;color:#CBD5E1;font-weight:600;">{status_msg}</div>
          </div>
          <div class="result-row">
            <span class="result-row-label">Decision</span>
            <span style="color:{score_color};font-weight:700;">{verdict}</span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Loan Repayment Risk</span>
            <span style="color:{"#34D399" if (1-prob)<0.3 else "#FBBF24" if (1-prob)<0.5 else "#F87171"};font-weight:600;">
              {(1-prob)*100:.1f}% chance of default
            </span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Repayment Confidence</span>
            <span style="color:#818CF8;font-weight:600;">{prob*100:.1f}%</span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Monthly Income</span>
            <span style="color:#94A3B8;">${monthly_income:,.0f}</span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Loan Requested</span>
            <span style="color:#94A3B8;">${loan_amount:,.0f}</span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Debt Burden</span>
            <span style="color:{"#34D399" if dti_pct<30 else "#FBBF24" if dti_pct<50 else "#F87171"};">{dti_pct:.0f}% of income</span>
          </div>
          <div class="result-row">
            <span class="result-row-label">Scoring Method Used</span>
            <span style="color:#A78BFA;font-size:0.75rem;">{model_choice.split("(")[0].strip()}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    with col_right:
        # Credit band gauge
        fig, ax = plt.subplots(figsize=(6, 2.8))
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#0F172A")
        zones = [(300,580,"#EF4444"),(580,700,"#F59E0B"),(700,850,"#10B981")]
        for lo,hi,col in zones:
            ax.barh(0, hi-lo, left=lo, height=0.5, color=col, alpha=0.8)
        ax.axvline(credit_score, color="white", linewidth=2.5, zorder=5)
        ax.scatter([credit_score],[0], s=100, color="white", zorder=6)
        offset = -35 if credit_score > 750 else 8
        ax.text(credit_score+offset, 0.32, f"Score: {credit_score}",
                color="white", fontsize=11, fontweight="bold")
        ax.set_xlim(285,865)
        ax.set_ylim(-0.7, 0.85)
        ax.set_xticks([300,580,700,850])
        ax.set_xticklabels(["300\nVery Poor","580\nFair","700\nGood","850\nExcellent"],
                           color="#94A3B8", fontsize=8)
        for lo,hi,col in zones:
            label = {(300,580):"High Risk",(580,700):"Borderline",(700,850):"Low Risk"}[(lo,hi)]
            ax.text((lo+hi)/2, -0.47, label, ha="center", color=col, fontsize=8, fontweight="600")
        ax.set_yticks([])
        ax.set_title("Where Does This Applicant Fall?", color="#C7D2FE", fontsize=11, fontweight="bold", pad=10)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.grid(axis="x", color="#1E293B", linewidth=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        # Strengths & Weaknesses
        st.markdown('<div style="margin-top:0.3rem;font-size:0.82rem;font-weight:600;color:#94A3B8;">📊 Applicant Strengths & Weaknesses</div>', unsafe_allow_html=True)
        strengths = {
            "Income Level":           min(income/100000, 1.0),
            "Payment Track Record":   pay_history,
            "Debt-to-Income Health":  1 - debt_ratio,
            "Credit History Length":  min(credit_hist/20, 1.0),
            "Job Stability":          min(employment_yrs/15, 1.0),
            "Credit Diversity":       min(num_accounts/15, 1.0),
        }
        fig2, ax2 = plt.subplots(figsize=(6, 2.8))
        fig2.patch.set_facecolor("#0F172A")
        ax2.set_facecolor("#0F172A")
        fc = ["#10B981" if v>=0.6 else "#F59E0B" if v>=0.35 else "#EF4444"
              for v in strengths.values()]
        bars2 = ax2.barh(list(strengths.keys()), list(strengths.values()),
                         color=fc, edgecolor="#0F172A", linewidth=0.5, height=0.55)
        for bar,v in zip(bars2, strengths.values()):
            lbl = "Strong ✓" if v>=0.6 else "Average" if v>=0.35 else "Weak ✗"
            ax2.text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2,
                     lbl, va="center", fontsize=7.5,
                     color="#94A3B8")
        ax2.axvline(0.5, color="#334155", linewidth=1, linestyle="--")
        ax2.set_xlim(0, 1.25)
        ax2.tick_params(colors="#94A3B8", labelsize=8)
        ax2.set_title("Applicant Profile Breakdown", color="#C7D2FE", fontsize=10, fontweight="bold", pad=8)
        ax2.grid(axis="x", color="#1E293B", linewidth=0.5)
        for sp in ax2.spines.values(): sp.set_edgecolor("#1F2937")
        plt.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()


# ── TAB 3: Past Records ───────────────────────────────────────
with tab3:
    st.markdown('<div class="section-hdr">Historical Loan Application Records</div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    rate = df["Loan Approved"].mean()*100
    avg_inc = df["Monthly Income ($)"].mean()*12
    avg_loan = df["Requested Loan ($)"].mean()
    for col,(val,label,cls,colour) in zip([c1,c2,c3,c4],[
        ("2,000",        "Total Applications",    "indigo",  "#818CF8"),
        (f"{rate:.1f}%", "Approval Rate",         "emerald", "#34D399"),
        (f"${avg_inc:,.0f}", "Avg. Annual Income","amber",   "#FBBF24"),
        (f"${avg_loan:,.0f}","Avg. Loan Request",  "violet",  "#A78BFA"),
    ]):
        with col:
            st.markdown(f"""
            <div class="kpi-card {cls}">
                <div class="kpi-val" style="color:{colour};">{val}</div>
                <div class="kpi-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    show_df = df.copy()
    show_df["Loan Approved"] = show_df["Loan Approved"].map({1:"✅ Approved", 0:"❌ Declined"})
    st.dataframe(
        show_df.head(60).style
            .format({"Monthly Income ($)": "${:,.0f}", "Requested Loan ($)": "${:,.0f}",
                     "Debt Burden (%)": "{:.1f}%", "On-Time Payments (%)": "{:.1f}%"}),
        use_container_width=True, height=360
    )

    st.markdown('<div class="section-hdr" style="margin-top:1rem;">Income, Debt & Payment History Distribution</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    fig.patch.set_facecolor("#0F172A")
    chart_data = [
        ("Monthly Income ($)",    "#60A5FA", "Monthly Income of Applicants"),
        ("Debt Burden (%)",       "#F87171", "Debt Load Distribution"),
        ("On-Time Payments (%)",  "#34D399", "Payment Reliability Spread"),
    ]
    for ax,(col,colour,title) in zip(axes, chart_data):
        ax.set_facecolor("#0F172A")
        ax.hist(df[col], bins=38, color=colour, alpha=0.82, edgecolor="#0F172A", linewidth=0.3)
        ax.set_title(title, color="#C7D2FE", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#94A3B8", labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor("#1E293B")
        ax.grid(axis="y", color="#1E293B", linewidth=0.5)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

    st.download_button(
        "⬇️  Download All Application Records (CSV)",
        data=df.to_csv(index=False),
        file_name="loan_application_records.csv",
        mime="text/csv"
    )
