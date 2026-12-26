import streamlit as st
import pandas as pd
import joblib
import os
import json
import re
import hashlib
import secrets
from datetime import datetime


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Smart City Traffic Analytics",
    page_icon="🚦",
    layout="wide"
)


# =====================================================
# FILE PATHS
# =====================================================

MODEL_PATH = "data/traffic_congestion_model.pkl"
DATA_PATH = "data/cleaned_master_dataset.csv"
HISTORY_PATH = "data/prediction_history.csv"

TARGET = "congestion_level"


# =====================================================
# USER ACCOUNTS (registration + login)
# =====================================================

USERS_PATH = "data/users.json"


def load_users():
    if os.path.exists(USERS_PATH):
        try:
            with open(USERS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_users(users):
    os.makedirs(os.path.dirname(USERS_PATH), exist_ok=True)
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), 120_000
    ).hex()


def register_user(name, username, password, confirm):
    username = username.strip().lower()
    name = name.strip()

    if not name or not username or not password:
        return False, "All fields are required."
    if not re.fullmatch(r"[a-z0-9_.@-]{3,40}", username):
        return False, "Username must be 3-40 characters (letters, numbers, _ . @ - only)."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if password != confirm:
        return False, "Passwords do not match."

    users = load_users()
    if username in users:
        return False, "This username already exists. Please sign in."

    salt = secrets.token_hex(16)
    users[username] = {
        "name": name,
        "salt": salt,
        "password_hash": hash_password(password, salt),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_users(users)
    return True, "Account created successfully! Please sign in."


def verify_user(username, password):
    users = load_users()
    user = users.get(username.strip().lower())
    if not user:
        return None
    ok = secrets.compare_digest(
        hash_password(password, user["salt"]), user["password_hash"]
    )
    return user if ok else None


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
    <style>

    .stApp {
        background:
            radial-gradient(
                circle at 50% 45%,
                rgba(255, 210, 30, 0.08),
                transparent 30%
            ),
            linear-gradient(
                135deg,
                #061321 0%,
                #0b2238 50%,
                #04101d 100%
            );
        color: white;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stForm"] {
        max-width: 100%;
        margin-left: 0;
        margin-right: auto;
        padding: 42px 45px 38px 45px;
        background:
            linear-gradient(
                145deg,
                rgba(31, 70, 96, 0.96),
                rgba(10, 30, 48, 0.98)
            );
        border: 1px solid rgba(130, 190, 215, 0.38);
        border-radius: 12px;
        box-shadow:
            0 10px 45px rgba(0, 0, 0, 0.45),
            inset 0 0 30px rgba(100, 170, 210, 0.05);
    }

    .login-brand {
        color: #ffd21c;
        font-size: 15px;
        font-weight: 800;
        letter-spacing: 4px;
        margin-bottom: 10px;
        text-align: center;
    }

    .login-heading {
        color: white;
        font-size: 38px;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 8px;
        text-align: center;
    }

    .login-heading span {
        color: #ffd21c;
    }

    .login-subtitle {
        color: #b6c9d6;
        font-size: 14px;
        margin-bottom: 25px;
        text-align: center;
    }

    div[data-testid="stForm"] label {
        color: white !important;
        font-weight: 600 !important;
    }

    div[data-testid="stForm"] input {
        background: rgba(54, 91, 113, 0.65) !important;
        color: white !important;
        border: 1px solid rgba(155, 200, 220, 0.50) !important;
        border-radius: 10px !important;
        height: 52px !important;
        font-size: 15px !important;
    }

    div[data-testid="stForm"] input:focus {
        border-color: #ffd21c !important;
        box-shadow: 0 0 10px rgba(255, 210, 28, 0.45) !important;
    }

    div[data-testid="stForm"] input::placeholder {
        color: #b8c9d4 !important;
    }

    div[data-testid="stForm"] button {
        height: 56px !important;
        background: #fffbdc !important;
        color: #927500 !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 800 !important;
        letter-spacing: 3px !important;
        box-shadow:
            0 0 12px rgba(255, 210, 30, 0.65),
            0 0 30px rgba(255, 210, 30, 0.25) !important;
        transition: 0.25s ease !important;
    }

    div[data-testid="stForm"] button:hover {
        background: #ffd21c !important;
        color: #172536 !important;
        box-shadow:
            0 0 18px rgba(255, 210, 30, 0.9),
            0 0 35px rgba(255, 210, 30, 0.45) !important;
    }

    .login-bottom {
        text-align: center;
        color: #a9bbc7;
        font-size: 13px;
        margin-top: 20px;
    }

    .create-text {
        text-align: center;
        color: white;
        font-size: 14px;
        margin-top: 12px;
    }

    .create-text span {
        color: #ffd21c;
        font-weight: 700;
    }

    .dashboard-title {
        font-size: 38px;
        font-weight: 800;
        color: white;
        margin-bottom: 0;
    }

    .dashboard-subtitle {
        color: #b6c9d6;
        font-size: 16px;
        margin-top: 4px;
    }

    .result-box {
        padding: 25px;
        border-radius: 15px;
        background:
            linear-gradient(
                135deg,
                rgba(20, 55, 78, 0.95),
                rgba(8, 25, 40, 0.95)
            );
        border: 1px solid rgba(130, 190, 215, 0.25);
        margin-top: 15px;
    }

    .footer {
        text-align: center;
        color: #8ea5b4;
        font-size: 13px;
        padding: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# DASHBOARD THEME (dark, consistent colours)
# =====================================================

LEVEL_COLORS = {"Low": "#35e08a", "Medium": "#ffd21c", "High": "#ff5a5a"}

st.markdown(
    """
    <style>
    header[data-testid="stHeader"] { background: transparent; }

    /* ---------- sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0a2236 0%, #061321 100%);
        border-right: 1px solid rgba(130,190,215,.22);
    }
    section[data-testid="stSidebar"] * { color: #e8f1f7; }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: #ffd21c !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(130,190,215,.22); }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {
        background: rgba(255,210,28,.08); border: 1px solid rgba(255,210,28,.35);
    }
    section[data-testid="stSidebar"] button {
        background: rgba(255,90,90,.12) !important; border: 1px solid rgba(255,90,90,.55) !important;
        color: #ffb3b3 !important; font-weight: 700;
    }

    /* ---------- headings / text / labels ---------- */
    h1, h2, h3, h4 { color: #ffffff !important; }
    h2 { border-left: 5px solid #ffd21c; padding-left: 12px !important; }
    [data-testid="stWidgetLabel"] p, label p { color: #dbe8f0 !important; font-weight: 600; }
    [data-testid="stCaptionContainer"], .stCaption { color: #9fb5c4 !important; }
    hr { border-color: rgba(130,190,215,.22) !important; }

    /* ---------- metric cards ---------- */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(31,70,96,.75), rgba(10,30,48,.85));
        border: 1px solid rgba(130,190,215,.28); border-radius: 14px;
        padding: 16px 18px; box-shadow: 0 6px 22px rgba(0,0,0,.35);
    }
    div[data-testid="stMetricLabel"] p { color: #b6c9d6 !important; font-weight: 700; }
    div[data-testid="stMetricValue"] { color: #ffffff !important; font-weight: 800; }

    /* ---------- inputs ---------- */
    div[data-baseweb="input"], div[data-baseweb="base-input"],
    div[data-baseweb="select"] > div {
        background: rgba(54,91,113,.55) !important;
        border: 1px solid rgba(155,200,220,.45) !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="input"] input, div[data-baseweb="select"] * { color: #ffffff !important; }
    div[data-baseweb="input"] button { background: transparent !important; }
    div[data-baseweb="input"] button svg { fill: #ffd21c !important; }

    /* ---------- buttons ---------- */
    .stButton > button {
        background: rgba(255,255,255,.06); color: #ffffff; font-weight: 700;
        border: 1px solid rgba(155,200,220,.5); border-radius: 10px; height: 46px;
        transition: .2s;
    }
    .stButton > button:hover { background: rgba(255,210,28,.15); border-color: #ffd21c; color: #ffd21c; }
    .stButton > button p { color: inherit !important; }
    .st-key-load_Low button    { border-color: #35e08a; color: #35e08a; }
    .st-key-load_Medium button { border-color: #ffd21c; color: #ffd21c; }
    .st-key-load_High button   { border-color: #ff5a5a; color: #ff5a5a; }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #ffd21c, #ffb300); color: #14202e;
        border: none; height: 56px; font-size: 17px; letter-spacing: 1px;
        box-shadow: 0 0 22px rgba(255,210,28,.35);
    }
    .stButton > button[kind="primary"]:hover { color: #14202e; filter: brightness(1.08); }

    /* ---------- expander / alerts ---------- */
    div[data-testid="stExpander"] {
        background: rgba(255,255,255,.04); border: 1px solid rgba(130,190,215,.25); border-radius: 12px;
    }
    div[data-testid="stExpander"] summary p { color: #e8f1f7 !important; font-weight: 700; }
    div[data-testid="stAlert"] { border-radius: 12px; }

    /* ---------- dark alerts + number inputs ---------- */
    div[data-testid="stAlert"] {
        background: rgba(255,255,255,.06) !important;
        border: 1px solid rgba(130,190,215,.35) !important;
    }
    div[data-testid="stAlert"] * { color: #e8f1f7 !important; }
    div[data-testid="stAlertContainer"] { background: rgba(255,255,255,.06) !important; }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { border-color: #35e08a !important; background: rgba(53,224,138,.10) !important; }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { border-color: #ffd21c !important; background: rgba(255,210,28,.10) !important; }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"])   { border-color: #ff5a5a !important; background: rgba(255,90,90,.10) !important; }
    section[data-testid="stSidebar"] div[data-testid="stAlert"] * { color: #e8f1f7 !important; }
    [data-testid="stNumberInputContainer"], [data-testid="stNumberInputContainer"] > div,
    [data-testid="stNumberInput"] div[data-baseweb] {
        background: rgba(54,91,113,.55) !important;
        border-radius: 10px !important;
    }
    [data-testid="stNumberInputContainer"] { border: 1px solid rgba(155,200,220,.45) !important; }
    [data-testid="stNumberInputContainer"] input { color: #ffffff !important; background: transparent !important; }
    [data-testid="stNumberInputContainer"] button { background: transparent !important; color: #ffd21c !important; }
    [data-testid="stNumberInputContainer"] button svg { fill: #ffd21c !important; }

    /* ---------- result level badge ---------- */
    .level-badge {
        display:inline-block; padding: 10px 26px; border-radius: 40px;
        font-size: 28px; font-weight: 800; letter-spacing: 2px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# LOGIN PAGE
# =====================================================

LOGIN_EXTRA_CSS = """
<style>
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem !important; max-width: 640px; position: relative; z-index: 2; }
.stApp::before {
    content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
    background:
        radial-gradient(circle at 15% 20%, rgba(255,210,28,.13), transparent 38%),
        radial-gradient(circle at 85% 75%, rgba(77,184,255,.14), transparent 40%),
        linear-gradient(rgba(130,190,215,.06) 1px, transparent 1px) 0 0/48px 48px,
        linear-gradient(90deg, rgba(130,190,215,.06) 1px, transparent 1px) 0 0/48px 48px;
}
.bg-road { position:fixed; left:0; right:0; bottom:0; height:96px; z-index:1; pointer-events:none; background:#071220; border-top:3px solid #1d3347; }
.bg-road::before { content:""; position:absolute; left:0; right:0; top:46px; height:4px; background: repeating-linear-gradient(90deg,#ffd21c 0 34px,transparent 34px 70px); animation: dash 1.1s linear infinite; }
@keyframes dash { from{background-position:0 0;} to{background-position:-70px 0;} }
.car { position:absolute; width:58px; height:24px; border-radius:9px; top:14px; }
.car::after { content:""; position:absolute; left:13px; top:-10px; width:28px; height:12px; border-radius:7px 7px 0 0; background:inherit; }
.car::before { content:""; position:absolute; right:-3px; top:8px; width:6px; height:8px; border-radius:3px; background:#fff6c8; box-shadow:0 0 12px #ffd21c; }
.car1 { background:#ff6b6b; animation: drive 9s linear infinite; }
.car2 { background:#4db8ff; top:58px; animation: drive 6.5s linear infinite; animation-delay:-3s; }
.car3 { background:#35e08a; animation: drive 12s linear infinite; animation-delay:-6s; }
.car4 { background:#ffd21c; top:58px; animation: drive 8s linear infinite; animation-delay:-1s; }
@keyframes drive { from{left:-90px;} to{left:104%;} }
.st-key-login_card { position: relative; padding: 34px 38px 30px; border-radius: 22px; background: linear-gradient(155deg, rgba(31,70,96,.82), rgba(8,24,40,.94)); border: 1px solid rgba(255,210,28,.35); box-shadow: 0 20px 70px rgba(0,0,0,.55), 0 0 60px rgba(255,210,28,.10); }
.st-key-login_card div[data-testid="stForm"] { background: none !important; border: none !important; box-shadow: none !important; padding: 6px 0 0 !important; max-width: 100% !important; }
.card-head { text-align:center; margin-bottom: 4px; }
.mini-light { display:inline-flex; gap:8px; padding:7px 14px; border-radius:30px; margin-bottom:12px; background:#050d17; border:1px solid rgba(255,255,255,.14); }
.mini-light i { width:13px; height:13px; border-radius:50%; display:block; opacity:.22; }
.mini-light .r { background:#ff4b4b; animation: blinkR 6s infinite; }
.mini-light .y { background:#ffd21c; animation: blinkY 6s infinite; }
.mini-light .g { background:#35e08a; animation: blinkG 6s infinite; }
@keyframes blinkR { 0%,33%{opacity:1; box-shadow:0 0 14px #ff4b4b;} 34%,100%{opacity:.22; box-shadow:none;} }
@keyframes blinkY { 0%,33%{opacity:.22; box-shadow:none;} 34%,50%{opacity:1; box-shadow:0 0 14px #ffd21c;} 51%,100%{opacity:.22; box-shadow:none;} }
@keyframes blinkG { 0%,50%{opacity:.22; box-shadow:none;} 51%,100%{opacity:1; box-shadow:0 0 14px #35e08a;} }
.card-brand { color:#ffd21c; font-size:12px; font-weight:800; letter-spacing:4px; }
.card-title { color:#fff; font-size:34px; font-weight:800; margin:6px 0 4px; line-height:1.15; }
.card-title span { color:#ffd21c; }
.card-sub { color:#b6c9d6; font-size:14px; }
[role="tablist"] { gap: 6px; padding: 5px; margin-top: 18px; border-bottom: none !important; border-radius: 14px; background: rgba(0,0,0,.30); border: 1px solid rgba(130,190,215,.22); }
[role="tab"] { flex: 1; justify-content: center; border-radius: 10px !important; height: 44px; background: transparent; }
[role="tab"], [role="tab"] * { color: #c9d9e4 !important; font-weight: 700 !important; font-size: 15px; }
[role="tab"][aria-selected="true"] { background: linear-gradient(90deg,#ffd21c,#ffb300) !important; }
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] * { color: #14202e !important; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"], .react-aria-SelectionIndicator { display: none !important; }
.foot-chips { display:flex; gap:10px; justify-content:center; flex-wrap:wrap; margin-top:22px; }
.foot-chips span { padding:8px 14px; border-radius:30px; font-size:12.5px; font-weight:700; color:#e8f1f7; background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.14); }
.foot-chips b { color:#ffd21c; }
</style>
"""

BG_HTML = """<div class="bg-road"><div class="car car1"></div><div class="car car2"></div><div class="car car3"></div><div class="car car4"></div></div>"""

FOOT_HTML = """<div class="foot-chips"><span><b>Random Forest</b> model</span><span><b>3</b> levels: Low · Medium · High</span><span><b>Real-time</b> prediction</span></div>"""


def render_login_box():

    st.markdown(
        """
        <div class="card-head">
            <div class="mini-light"><i class="r"></i><i class="y"></i><i class="g"></i></div>
            <div class="card-brand">SMART CITY • AI ANALYTICS</div>
            <div class="card-title">Welcome <span>back</span></div>
            <div class="card-sub">Sign in, or create an account to continue</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.get("account_created"):
        st.success(st.session_state.pop("account_created"))

    tab_login, tab_register = st.tabs(["🔐 Sign In", "📝 Create Account"])

    with tab_login:

        with st.form("login_form"):

            username = st.text_input(
                "Username",
                placeholder="Enter your username"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            submit = st.form_submit_button(
                "SIGN IN",
                use_container_width=True
            )

            if submit:

                user = verify_user(username, password)

                if user:
                    st.session_state["logged_in"] = True
                    st.session_state["username"] = user["name"]
                    st.rerun()
                else:
                    st.error("❌ Invalid username or password")

    with tab_register:

        with st.form("register_form"):

            full_name = st.text_input(
                "Full Name",
                placeholder="Enter your full name"
            )

            new_username = st.text_input(
                "Choose Username",
                placeholder="e.g. ankit_01"
            )

            new_password = st.text_input(
                "Create Password",
                type="password",
                placeholder="At least 6 characters"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password",
                placeholder="Re-enter your password"
            )

            register = st.form_submit_button(
                "CREATE ACCOUNT",
                use_container_width=True
            )

            if register:

                ok, message = register_user(
                    full_name,
                    new_username,
                    new_password,
                    confirm_password
                )

                if ok:
                    st.success("✅ " + message)
                else:
                    st.error("❌ " + message)


def login_page():

    st.markdown(LOGIN_EXTRA_CSS + BG_HTML, unsafe_allow_html=True)

    with st.container(key="login_card"):
        render_login_box()

    st.markdown(FOOT_HTML, unsafe_allow_html=True)


# =====================================================
# LOGIN STATE
# =====================================================

if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False

if not st.session_state["logged_in"]:
    login_page()
    st.stop()


# =====================================================
# LOAD MODEL
# =====================================================

if not os.path.exists(MODEL_PATH):

    st.error("❌ Model file not found.")
    st.info("Please run your model training file first.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error("❌ Unable to load trained model.")
    st.code(str(e))
    st.stop()


# =====================================================
# LOAD DATASET
# =====================================================

if not os.path.exists(DATA_PATH):

    st.error("❌ Dataset not found.")
    st.code(DATA_PATH)
    st.stop()

try:
    df = pd.read_csv(DATA_PATH)
except Exception as e:
    st.error("❌ Unable to load dataset.")
    st.code(str(e))
    st.stop()


# =====================================================
# CHECK TARGET
# =====================================================

if TARGET not in df.columns:

    st.error(f"❌ Target column '{TARGET}' not found.")
    st.write("Available columns:")
    st.write(df.columns.tolist())
    st.stop()


# =====================================================
# GET MODEL FEATURES
# =====================================================

try:
    model_features = list(model.feature_names_in_)
except Exception:
    model_features = [
        column
        for column in df.columns
        if column not in [TARGET, "record_id", "date_time"]
    ]

missing_columns = [
    column for column in model_features if column not in df.columns
]

if missing_columns:

    st.error("❌ Some model features are missing from the dataset.")
    st.write(missing_columns)
    st.stop()


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("🚦 Smart City")

st.sidebar.write(
    f"👤 User: **{st.session_state.get('username', 'Admin')}**"
)

st.sidebar.divider()

st.sidebar.subheader("📊 Model Information")

st.sidebar.write(f"Dataset Records: **{len(df)}**")
st.sidebar.write(f"Model Features: **{len(model_features)}**")
st.sidebar.write(f"Prediction Target: **{TARGET}**")

st.sidebar.divider()

st.sidebar.subheader("📚 Training Data Classes")
for _lvl, _cnt in df[TARGET].astype(str).value_counts().items():
    st.sidebar.markdown(
        f"<div style='display:flex;justify-content:space-between;align-items:center;"
        f"padding:8px 12px;margin-bottom:6px;border-radius:10px;"
        f"background:rgba(255,255,255,.05);"
        f"border-left:5px solid {LEVEL_COLORS.get(_lvl, '#9fb5c4')};'>"
        f"<b>{_lvl}</b><span>{_cnt}</span></div>",
        unsafe_allow_html=True
    )

st.sidebar.divider()

st.sidebar.info(
    "Random Forest based traffic "
    "congestion prediction system."
)

if st.sidebar.button("🚪 Logout", use_container_width=True):

    st.session_state["logged_in"] = False
    st.session_state.pop("username", None)
    st.rerun()


# =====================================================
# DASHBOARD HEADER
# =====================================================

st.markdown(
    """
    <div class="dashboard-title">
        🚦 Smart City Traffic Analytics
    </div>

    <div class="dashboard-subtitle">
        AI-Based Traffic Congestion Prediction
    </div>
    """,
    unsafe_allow_html=True
)

st.write(
    "Enter traffic details and use the trained "
    "machine learning model to predict traffic congestion."
)


# =====================================================
# HISTORY HELPERS
# =====================================================

def load_history():

    if os.path.exists(HISTORY_PATH):
        try:
            return pd.read_csv(HISTORY_PATH)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


def render_summary(hist):

    total_predictions = len(hist)
    high_count = 0
    medium_count = 0
    low_count = 0
    average_confidence = 0.0

    if not hist.empty:

        if "predicted_congestion_level" in hist.columns:

            level_series = (
                hist["predicted_congestion_level"]
                .astype(str)
                .str.lower()
                .str.strip()
            )

            high_count = int((level_series == "high").sum())
            medium_count = int((level_series == "medium").sum())
            low_count = int((level_series == "low").sum())

        if "prediction_confidence" in hist.columns:

            confidence_series = pd.to_numeric(
                hist["prediction_confidence"],
                errors="coerce"
            )

            average_confidence = confidence_series.mean()

            if pd.isna(average_confidence):
                average_confidence = 0.0

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("🔢 Total Predictions", total_predictions)
    col2.metric("🔴 High", high_count)
    col3.metric("🟡 Medium", medium_count)
    col4.metric("🟢 Low", low_count)
    col5.metric("🎯 Avg Confidence", f"{average_confidence:.2f}%")


# =====================================================
# DASHBOARD SUMMARY
# =====================================================

st.divider()

st.header("📊 Dashboard Summary")

summary_box = st.empty()

with summary_box.container():
    render_summary(load_history())


# =====================================================
# TRAFFIC INPUT
# =====================================================

st.divider()

st.header("📝 Traffic Input")

st.write(
    "Enter the values required by the "
    "machine learning model."
)


# =====================================================
# DEFAULT VALUES (first run)
# =====================================================

for column in model_features:

    if column not in st.session_state:

        s = df[column]

        if pd.api.types.is_numeric_dtype(s):
            st.session_state[column] = float(s.median())
        else:
            opts = sorted(s.dropna().astype(str).unique().tolist())
            st.session_state[column] = opts[0] if opts else ""


# =====================================================
# LOAD REAL SAMPLE
# =====================================================

def load_sample(level):

    subset = df[df[TARGET].astype(str) == level]
    row = subset.sample(1).iloc[0]

    for c in model_features:

        if pd.api.types.is_numeric_dtype(df[c]):

            v = row[c]
            st.session_state[c] = (
                float(df[c].median()) if pd.isna(v) else float(v)
            )

        else:

            opts = sorted(df[c].dropna().astype(str).unique().tolist())

            if pd.isna(row[c]):
                st.session_state[c] = opts[0] if opts else ""
            else:
                st.session_state[c] = str(row[c])


st.subheader("⚡ Quick Test")
st.caption("Load a real sample from the dataset, then click Predict.")

levels = sorted(df[TARGET].dropna().astype(str).unique().tolist())
btn_cols = st.columns(len(levels))

for i, lvl in enumerate(levels):

    btn_cols[i].button(
        f"Load {lvl} sample",
        on_click=load_sample,
        args=(lvl,),
        key=f"load_{lvl}",
        use_container_width=True
    )


# =====================================================
# INPUT LAYOUT (2 columns)
# =====================================================

input_data = {}

input_columns = st.columns(2)

for index, column in enumerate(model_features):

    series = df[column]

    with input_columns[index % 2]:

        # ---------- NUMERIC ----------
        if pd.api.types.is_numeric_dtype(series):

            numeric_series = pd.to_numeric(series, errors="coerce")

            min_value = numeric_series.min()
            max_value = numeric_series.max()

            if pd.isna(min_value):
                min_value = 0.0

            if pd.isna(max_value):
                max_value = 100.0

            if min_value > max_value:
                min_value, max_value = max_value, min_value

            if min_value == max_value:

                input_data[column] = st.number_input(
                    column,
                    key=column
                )

            else:

                input_data[column] = st.number_input(
                    column,
                    min_value=float(min_value),
                    max_value=float(max_value),
                    key=column
                )

        # ---------- CATEGORICAL ----------
        else:

            options = sorted(
                series.dropna().astype(str).unique().tolist()
            )

            if len(options) == 0:

                input_data[column] = st.text_input(column, key=column)

            else:

                input_data[column] = st.selectbox(
                    column,
                    options,
                    key=column
                )


# =====================================================
# VIEW INPUT DATA
# =====================================================

with st.expander("🔎 View Input Data"):

    st.dataframe(
        pd.DataFrame([input_data]),
        use_container_width=True
    )


# =====================================================
# PREDICTION BUTTON
# =====================================================

st.divider()

predict_button = st.button(
    "🚦 Predict Traffic Congestion",
    type="primary",
    use_container_width=True
)


# =====================================================
# PREDICTION
# =====================================================

if predict_button:

    try:

        input_df = pd.DataFrame([input_data])[model_features]

        predicted_level = model.predict(input_df)[0]

        probabilities = None
        confidence = 0.0

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]
            confidence = probabilities.max() * 100

        # ---------- SAVE HISTORY ----------
        history_record = {
            "prediction_time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        }

        for column in model_features:
            history_record[column] = input_data[column]

        history_record["predicted_congestion_level"] = str(predicted_level)
        history_record["prediction_confidence"] = round(confidence, 2)

        new_record = pd.DataFrame([history_record])

        old_history = load_history()

        if old_history.empty:
            history = new_record
        else:
            history = pd.concat(
                [old_history, new_record],
                ignore_index=True
            )

        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

        history.to_csv(HISTORY_PATH, index=False)

        # ---------- REFRESH SUMMARY ----------
        with summary_box.container():
            render_summary(history)

        # ---------- RESULT ----------
        st.success("✅ Prediction completed successfully!")

        st.header("🎯 Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            _c = LEVEL_COLORS.get(str(predicted_level), "#ffffff")
            st.markdown(
                f"<div style='color:#b6c9d6;font-weight:700;margin-bottom:6px;'>"
                f"Traffic Congestion Level</div>"
                f"<span class='level-badge' style='color:{_c};"
                f"border:2px solid {_c};background:{_c}22;"
                f"box-shadow:0 0 24px {_c}55;'>{str(predicted_level).upper()}</span>",
                unsafe_allow_html=True
            )

        with result_col2:
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

        # ---------- PROBABILITY TABLE ----------
        if probabilities is not None:

            classes = list(getattr(model, "classes_", []))

            if len(classes) == len(probabilities):

                st.subheader("📈 Prediction Probability")

                _order = {"Low": 0, "Medium": 1, "High": 2}
                _pairs = sorted(
                    zip(classes, probabilities),
                    key=lambda x: _order.get(str(x[0]), 9)
                )

                _html = ""
                for _name, _p in _pairs:
                    _pct = round(float(_p) * 100, 2)
                    _col = LEVEL_COLORS.get(str(_name), "#9fb5c4")
                    _html += (
                        f"<div style='margin:14px 0;'>"
                        f"<div style='display:flex;justify-content:space-between;"
                        f"font-weight:700;margin-bottom:6px;'>"
                        f"<span style='color:{_col};'>{_name}</span>"
                        f"<span style='color:#fff;'>{_pct}%</span></div>"
                        f"<div style='height:16px;border-radius:10px;"
                        f"background:rgba(255,255,255,.08);overflow:hidden;'>"
                        f"<div style='width:{max(_pct, 1.5)}%;height:100%;"
                        f"border-radius:10px;background:linear-gradient(90deg,{_col}99,{_col});"
                        f"box-shadow:0 0 14px {_col}88;'></div></div></div>"
                    )

                st.markdown(
                    "<div style='padding:18px 24px;border-radius:14px;"
                    "background:linear-gradient(145deg,rgba(31,70,96,.75),rgba(10,30,48,.85));"
                    "border:1px solid rgba(130,190,215,.28);'>" + _html + "</div>",
                    unsafe_allow_html=True
                )

        # ---------- INTERPRETATION ----------
        st.subheader("💡 Prediction Interpretation")

        level = str(predicted_level).lower().strip()

        if "high" in level:

            st.error(
                "⚠️ High traffic congestion detected. "
                "Traffic management action may be required."
            )

        elif "medium" in level:

            st.warning(
                "⚠️ Medium traffic congestion detected. "
                "Traffic conditions should be monitored."
            )

        elif "low" in level:

            st.success(
                "✅ Low traffic congestion detected. "
                "Traffic flow is relatively normal."
            )

        else:

            st.info(f"Predicted congestion level: {predicted_level}")

        st.info(
            "Prediction saved successfully. "
            "Dashboard statistics are updated."
        )

    except Exception as e:

        st.error("❌ Prediction failed.")
        st.code(str(e))


# =================================================st.divider()

st.header("📜 Prediction History")

history_df = load_history()

if not history_df.empty:

    st.write(f"Total Predictions: **{len(history_df)}**")

    st.subheader("📋 Prediction Records")

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    # ---------- DISTRIBUTION ----------
    st.subheader("📊 Congestion Level Distribution")

    if "predicted_congestion_level" in history_df.columns:

        congestion_counts = (
            history_df["predicted_congestion_level"]
            .astype(str)
            .value_counts()
        )

        if not congestion_counts.empty:
            _levels = [l for l in ["Low", "Medium", "High"] if l in congestion_counts.index]
            _wide = pd.DataFrame(
                {l: [int(congestion_counts[l]) if l == r else 0 for r in _levels]
                 for l in _levels},
                index=_levels
            )
            st.bar_chart(_wide, color=[LEVEL_COLORS[l] for l in _levels])

    # ---------- CONFIDENCE GRAPH ----------
    st.subheader("📈 Prediction Confidence History")

    if "prediction_confidence" in history_df.columns:

        confidence_data = pd.DataFrame(
            {
                "Confidence (%)": pd.to_numeric(
                    history_df["prediction_confidence"],
                    errors="coerce"
                )
            }
        ).dropna()

        if not confidence_data.empty:
            st.line_chart(confidence_data, color="#ffd21c")

    # ---------- CLEAR HISTORY ----------
    st.divider()

    st.subheader("🗑️ History Management")

    if st.button("🗑️ Clear Prediction History"):

        try:

            os.remove(HISTORY_PATH)
            st.success("✅ Prediction history cleared successfully.")
            st.rerun()

        except Exception as e:

            st.error("❌ Unable to clear prediction history.")
            st.code(str(e))

else:

    st.info("ℹ️ No prediction history available yet.")

    st.write(
        "Make your first prediction using "
        "the Predict button above."
    )


# =====================================================
# PROJECT INFORMATION
# =====================================================

st.divider()

st.header("ℹ️ About This Project")

st.write(
    """
    **Smart City Traffic Analytics** is a machine
    learning based system for predicting traffic
    congestion levels.

    The system uses traffic-related features such as
    vehicle count, average speed, heavy vehicle
    percentage, time, road information and other
    available traffic parameters.

    A **Random Forest classification model** is used
    to predict the congestion level.
    """
)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        Smart City Traffic Analytics |
        AI-Based Traffic Congestion Prediction
    </div>
    """,
    unsafe_allow_html=True
)