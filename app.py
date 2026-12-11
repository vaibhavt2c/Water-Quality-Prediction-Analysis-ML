from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# AquaScreen — responsive water-quality screening dashboard.
# Keeps the supplied trained model, dataset schema, benchmark values and
# feature-importance values. Prediction output is a screening estimate only.

st.set_page_config(
    page_title="AquaScreen | Water Quality Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_water_potability_model.joblib"
DATA_PATH = BASE_DIR / "water_potability.csv"
# Exact column names expected by the supplied trained pipeline (case-sensitive).
# The UI labels remain human-readable, but prediction DataFrames use these names.
FEATURE_COLS = [
    "ph", "hardness", "solids", "chloramines", "sulfate",
    "conductivity", "organic_carbon", "trihalomethanes", "turbidity",
]

BENCHMARK_DF = pd.DataFrame([
    {"Model": "SVM (RBF)", "CV ROC-AUC (%)": 70.36, "Test Acc (%)": 62.20, "Test F1 (%)": 51.18, "Precision (%)": 51.59, "Recall (%)": 50.78, "False Positives": "122 / 400"},
    {"Model": "Extra Trees", "CV ROC-AUC (%)": 70.14, "Test Acc (%)": 66.77, "Test F1 (%)": 45.50, "Precision (%)": 63.19, "Recall (%)": 35.55, "False Positives": "53 / 400"},
    {"Model": "Random Forest", "CV ROC-AUC (%)": 69.28, "Test Acc (%)": 63.87, "Test F1 (%)": 48.59, "Precision (%)": 54.63, "Recall (%)": 43.75, "False Positives": "93 / 400"},
    {"Model": "HistGradientBoosting", "CV ROC-AUC (%)": 66.90, "Test Acc (%)": 63.87, "Test F1 (%)": 50.73, "Precision (%)": 54.22, "Recall (%)": 47.66, "False Positives": "103 / 400"},
    {"Model": "KNN (k=15)", "CV ROC-AUC (%)": 66.10, "Test Acc (%)": 62.04, "Test F1 (%)": 33.24, "Precision (%)": 52.99, "Recall (%)": 24.22, "False Positives": "55 / 400"},
    {"Model": "Logistic Regression", "CV ROC-AUC (%)": 47.68, "Test Acc (%)": 52.44, "Test F1 (%)": 46.58, "Precision (%)": 41.46, "Recall (%)": 53.12, "False Positives": "192 / 400"},
])

RF_IMPORTANCE_DF = pd.DataFrame({
    "Feature": ["ph", "Sulfate", "Hardness", "Chloramines", "Solids", "Conductivity", "Turbidity", "Organic_carbon", "Trihalomethanes"],
    "Importance (%)": [13.26, 12.85, 12.28, 11.58, 11.20, 10.01, 9.76, 9.55, 9.53],
}).set_index("Feature")

# ---------- Premium responsive theme ----------
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#102b50;--blue:#2563eb;--blue2:#3b82f6;--pale:#eff6ff;--ink:#14243a;--muted:#66758b;--line:#e4ebf4;--bg:#f7faff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:linear-gradient(180deg,#f8fbff 0%,#fff 55%)}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:rgba(248,251,255,.85)}
.block-container{max-width:1440px;padding:1.2rem clamp(1rem,3.5vw,3.4rem) 3rem!important}
[data-testid="stSidebar"],[data-testid="collapsedControl"]{display:none}
.brand{display:flex;align-items:center;gap:12px;padding:5px 0 15px}
.brandmark{width:42px;height:42px;border-radius:14px;background:linear-gradient(145deg,#1749a5,#4b91ff);display:grid;place-items:center;color:white;box-shadow:0 8px 20px #2563eb35}
.brandname{font:800 20px Manrope,sans-serif;color:#102b50;letter-spacing:-.7px}
.brandtag{font-size:11px;color:#718198;margin-top:-2px;letter-spacing:.3px}
.topline{height:1px;background:linear-gradient(90deg,#dceaff,#e8eef7,transparent);margin-bottom:25px}
.hero{position:relative;overflow:hidden;border:1px solid #cfe0fb;border-radius:26px;padding:clamp(25px,4vw,58px);background:radial-gradient(circle at 90% 15%,#d8eaff 0,transparent 32%),linear-gradient(120deg,#fff 0%,#f1f7ff 60%,#e7f1ff 100%);box-shadow:0 18px 55px #193d6b0c}
.eyebrow{display:inline-flex;align-items:center;gap:8px;border:1px solid #cfe0fb;background:#fff;color:#2458b4;padding:7px 12px;border-radius:999px;font-size:11px;font-weight:800;letter-spacing:1.1px;text-transform:uppercase}
.hero h1{font:800 clamp(32px,4.5vw,58px)/1.08 Manrope,sans-serif;letter-spacing:-2px;color:#102b50;max-width:720px;margin:20px 0 14px}
.hero h1 span{color:#2867d9}
.hero p{font-size:clamp(14px,1.4vw,17px);line-height:1.75;color:#5b6c82;max-width:650px;margin:0}
.hero-note{margin-top:22px;color:#56708f;font-size:12px;display:flex;align-items:center;gap:8px}
.hero-art{position:absolute;right:5%;top:12%;width:clamp(150px,23vw,280px);height:clamp(150px,23vw,280px);border-radius:50%;background:linear-gradient(145deg,#ffffffb8,#c7e0ff88);border:1px solid #ffffff;box-shadow:inset 0 0 45px #fff,0 22px 60px #5d9cf329;display:grid;place-items:center}
.hero-art:before,.hero-art:after{content:"";position:absolute;border:1px solid #9fc5fa88;border-radius:50%;inset:12%;transform:rotate(35deg)}
.hero-art:after{inset:25%;transform:rotate(-35deg)}
.drop{font-size:clamp(60px,9vw,112px);filter:drop-shadow(0 12px 14px #347ee044)}
.section-kicker{font-size:11px;font-weight:800;letter-spacing:1.5px;color:#3672d5;text-transform:uppercase;margin:32px 0 5px}
.section-title{font:800 25px Manrope,sans-serif;color:#102b50;letter-spacing:-.7px;margin:0 0 16px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:18px;padding:19px 20px;min-height:125px;box-shadow:0 5px 18px #173b6508;transition:all .25s ease}
.kpi:hover,.feature:hover{transform:translateY(-4px);border-color:#a9c9fa;box-shadow:0 15px 35px #2563eb15}
.kpi-icon{width:36px;height:36px;border-radius:11px;background:#edf4ff;color:#2563eb;display:grid;place-items:center;font-size:18px;margin-bottom:12px}
.kpi-value{font:800 25px Manrope,sans-serif;color:#102b50}
.kpi-label{font-weight:700;font-size:13px;color:#31445d;margin-top:2px}
.kpi-sub{font-size:11px;color:#8190a4;margin-top:3px}
.feature{background:#f7faff;border:1px solid #e0ebfb;border-radius:18px;padding:22px;height:100%;transition:all .25s ease}
.feature-icon{width:42px;height:42px;border-radius:13px;background:#e9f2ff;color:#2464d4;display:grid;place-items:center;font-size:20px;margin-bottom:16px}
.feature h3{font:700 16px Manrope,sans-serif;color:#102b50;margin:0 0 7px}
.feature p{font-size:13px;line-height:1.65;color:#687991;margin:0}
.step{background:#fff;border:1px solid var(--line);border-radius:16px;padding:18px;height:100%}
.stepno{font-size:11px;font-weight:800;color:#2563eb;background:#edf4ff;border-radius:20px;padding:5px 9px;display:inline-block;margin-bottom:12px}
.step h4{font:700 14px Manrope;color:#102b50;margin:0 0 6px}
.step p{font-size:12px;line-height:1.6;color:#718198;margin:0}
.notice{border:1px solid #cfe0fb;border-left:4px solid #2867d9;background:#f3f8ff;border-radius:14px;padding:16px 18px;color:#536985;font-size:12px;line-height:1.65;margin:22px 0}
div.stButton>button{border-radius:11px!important;font-weight:700!important;min-height:44px!important;transition:all .2s ease!important}
div.stButton>button[kind="primary"]{background:linear-gradient(135deg,#1d4ed8,#3b82f6)!important;border:0!important;box-shadow:0 8px 20px #2563eb35!important}
div.stButton>button:hover{transform:translateY(-2px)!important}
div[data-testid="stMetric"]{background:white;border:1px solid var(--line);padding:15px;border-radius:14px}
div[data-testid="stTabs"] button{font-weight:700}
div[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
div[data-testid="stNumberInput"] input{border-radius:10px}
.footer{border-top:1px solid var(--line);margin-top:40px;padding:18px 0;color:#8a98aa;font-size:11px;display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}
@media(max-width:850px){.hero-art{opacity:.22;right:-4%;top:22%}.hero h1{max-width:620px}.block-container{padding-left:1rem!important;padding-right:1rem!important}}
@media(max-width:560px){.hero{border-radius:19px;padding:25px 21px}.hero-art{width:130px;height:130px;right:-28px;top:35%;opacity:.17}.hero h1{font-size:34px;letter-spacing:-1.3px}.section-title{font-size:22px}.kpi{padding:15px;min-height:112px}.brandname{font-size:18px}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{transition:none!important;scroll-behavior:auto!important}}
</style>
""", unsafe_allow_html=True)

def section(kicker, title):
    st.markdown(f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>', unsafe_allow_html=True)


def go_to_analysis():
    # Streamlit executes button callbacks before rerunning the script, so this
    # safely updates the radio widget's state before it is instantiated again.
    st.session_state["nav_page"] = "Water Analysis"

def load_assets():
    model = None
    data = None
    model_error = None
    if MODEL_PATH.exists():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(MODEL_PATH)
        except Exception as exc:
            model_error = str(exc)
    if DATA_PATH.exists():
        try:
            data = pd.read_csv(DATA_PATH)
        except Exception:
            data = None
    return model, data, model_error

@st.cache_resource
def cached_assets():
    return load_assets()

model, data, model_error = cached_assets()
model_name = "Model unavailable"
if model is not None:
    final_estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    model_name = type(final_estimator).__name__.replace("Classifier", "")
dataset_rows = len(data) if data is not None else 0
dataset_features = len(FEATURE_COLS)

# ---------- Header and navigation ----------
h1, h2 = st.columns([1.2, 2.8], vertical_alignment="center")
with h1:
    st.markdown('<div class="brand"><div class="brandmark">◈</div><div><div class="brandname">AquaScreen</div><div class="brandtag">WATER QUALITY INTELLIGENCE</div></div></div>', unsafe_allow_html=True)
with h2:
    page = st.radio("Main navigation", ["Overview", "Water Analysis", "Model Performance", "About"], horizontal=True, label_visibility="collapsed", key="nav_page")
st.markdown('<div class="topline"></div>', unsafe_allow_html=True)

# ---------- Overview ----------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="hero-art"><div class="drop">💧</div></div>
      <div class="eyebrow">● &nbsp; DATA-DRIVEN WATER SCREENING</div>
      <h1>Understand your water.<br><span>Make informed decisions.</span></h1>
      <p>Explore water-quality parameters and screen a sample for predicted potability using a machine-learning model. Clear insights, transparent model information, and a simple analysis workflow.</p>
      <div class="hero-note">◈ &nbsp; Nine water-quality indicators &nbsp; · &nbsp; Instant model-based screening</div>
    </div>
    """, unsafe_allow_html=True)
    section("AT A GLANCE", "A clear view of the analysis")
    c1,c2,c3,c4 = st.columns(4)
    metrics = [
        (c1,"▦",f"{dataset_rows:,}" if dataset_rows else "—","Dataset records","Rows available in the supplied dataset"),
        (c2,"⌁",str(dataset_features),"Water indicators","Input parameters used by the model"),
        (c3,"◉",model_name,"Loaded estimator","Detected from the supplied model file"),
        (c4,"↗","6","Benchmarked models","Comparison results supplied with the project"),
    ]
    for col,ico,val,label,sub in metrics:
        with col:
            st.markdown(f'<div class="kpi"><div class="kpi-icon">{ico}</div><div class="kpi-value">{val}</div><div class="kpi-label">{label}</div><div class="kpi-sub">{sub}</div></div>',unsafe_allow_html=True)
    section("BUILT FOR CLARITY", "Everything you need to screen a sample")
    f1,f2,f3 = st.columns(3)
    features = [
        (f1,"⌁","Interactive screening","Enter nine water-quality measurements and receive the trained model’s potability estimate."),
        (f2,"▥","Model benchmarking","Review the supplied benchmark table across accuracy, F1, precision, recall and ROC-AUC."),
        (f3,"◫","Parameter insights","Explore the project’s supplied feature-importance profile and dataset characteristics."),
    ]
    for col,ico,title,desc in features:
        with col: st.markdown(f'<div class="feature"><div class="feature-icon">{ico}</div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    section("THE WORKFLOW", "From measurements to an interpretable result")
    s1,s2,s3,s4 = st.columns(4)
    steps=[(s1,"01","Enter values","Provide measurements for the nine model input parameters."),(s2,"02","Prepare data","The saved pipeline applies its bundled preprocessing steps."),(s3,"03","Run prediction","The trained estimator evaluates the supplied sample."),(s4,"04","Review result","Read the screening estimate and its probability, when available.")]
    for col,no,title,desc in steps:
        with col: st.markdown(f'<div class="step"><span class="stepno">{no}</span><h4>{title}</h4><p>{desc}</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="notice"><b>Important:</b> AquaScreen is an educational and preliminary screening tool. A model prediction cannot establish that water is safe to drink or replace accredited laboratory testing and applicable public-health guidance.</div>',unsafe_allow_html=True)
    st.button("Start water analysis →", type="primary", on_click=go_to_analysis)

# ---------- Water analysis ----------
elif page == "Water Analysis":
    section("INTERACTIVE SCREENING", "Enter water-quality measurements")
    st.caption("Enter measured values in the units used by the source dataset. Missing values can be left blank; the saved model pipeline may impute them if its preprocessing supports that.")
    if model is None:
        st.error("The trained model could not be loaded. Check that best_water_potability_model.joblib is in the same folder as app.py.")
        if model_error: st.code(model_error)
    else:
        defaults = {
            "ph": 7.0, "hardness": 196.0, "solids": 22000.0,
            "chloramines": 7.0, "sulfate": 333.0, "conductivity": 425.0,
            "organic_carbon": 14.0, "trihalomethanes": 66.0, "turbidity": 4.0,
        }
        labels = {
            "ph":"pH", "hardness":"Hardness", "solids":"Total dissolved solids",
            "chloramines":"Chloramines", "sulfate":"Sulfate", "conductivity":"Conductivity",
            "organic_carbon":"Organic carbon", "trihalomethanes":"Trihalomethanes", "turbidity":"Turbidity",
        }
        units = {"ph":"", "hardness":"mg/L", "solids":"ppm", "chloramines":"mg/L", "sulfate":"mg/L", "conductivity":"μS/cm", "organic_carbon":"mg/L", "trihalomethanes":"μg/L", "turbidity":"NTU"}
        values={}
        left,right=st.columns(2)
        for i,feature in enumerate(FEATURE_COLS):
            with (left if i%2==0 else right):
                values[feature]=st.number_input(
                    f"{labels[feature]}"+(f" ({units[feature]})" if units[feature] else ""),
                    min_value=0.0, value=float(defaults[feature]), step=0.1,
                    format="%.3f", key=f"input_{feature}"
                )
        if st.button("Analyze water sample",type="primary",use_container_width=True):
            try:
                sample=pd.DataFrame([[values[c] for c in FEATURE_COLS]],columns=FEATURE_COLS)
                prediction=int(model.predict(sample)[0])
                probability=None
                if hasattr(model,"predict_proba"):
                    probs=model.predict_proba(sample)[0]
                    classes=list(getattr(model,"classes_",[]))
                    if len(classes)==len(probs) and 1 in classes:
                        probability=float(probs[classes.index(1)])
                    elif len(probs)>1:
                        probability=float(probs[-1])
                st.session_state["last_prediction"]={"prediction":prediction,"probability":probability,"values":values}
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
        result=st.session_state.get("last_prediction")
        if result:
            st.divider()
            if result["prediction"]==1:
                st.success("Model result: Predicted potable")
                st.markdown("The model classified this sample as **potable (class 1)**.")
            else:
                st.warning("Model result: Predicted non-potable")
                st.markdown("The model classified this sample as **non-potable (class 0)**.")
            if result["probability"] is not None:
                st.metric("Model-estimated probability of potable class",f"{result['probability']:.1%}")
            st.caption("This is a model estimate, not a measured probability of safety. Confirm with laboratory testing before drinking.")
            st.dataframe(pd.DataFrame([result["values"]]),use_container_width=True,hide_index=True)

# ---------- Model performance ----------
elif page == "Model Performance":
    section("MODEL EVALUATION", "Benchmark comparison")
    st.caption("The figures below are the benchmark values supplied in the original project. They are displayed as provided and are not recalculated by this app.")
    st.dataframe(BENCHMARK_DF,use_container_width=True,hide_index=True)
    st.subheader("Test accuracy by model")
    st.bar_chart(BENCHMARK_DF.set_index("Model")[["Test Acc (%)"]],horizontal=True)
    st.subheader("Supplied Random Forest feature importance")
    st.bar_chart(RF_IMPORTANCE_DF.sort_values("Importance (%)",ascending=True))
    st.caption("Feature-importance percentages are retained from the supplied project code; they are not extracted from the uploaded model file.")

# ---------- About ----------
else:
    section("PROJECT DETAILS", "About AquaScreen")
    st.markdown("AquaScreen is a machine-learning-based water-quality screening interface. It uses nine numeric water-quality indicators and a supplied serialized model pipeline to return a binary potability estimate.")
    a,b=st.columns(2)
    with a:
        st.markdown("**Model artifact**")
        st.code("best_water_potability_model.joblib")
        st.markdown("**Dataset artifact**")
        st.code("water_potability.csv")
    with b:
        st.markdown("**Input features**")
        st.write(", ".join(FEATURE_COLS))
        st.markdown("**Dataset size detected**")
        st.write(f"{dataset_rows:,} rows" if dataset_rows else "Dataset not found")
    st.markdown('<div class="notice"><b>Use limitation:</b> Potability is a complex public-health determination. This application does not test contaminants directly, verify regulatory compliance, or certify drinking-water safety.</div>',unsafe_allow_html=True)

st.markdown('<div class="footer"><span>© AquaScreen · Water Quality Intelligence</span><span>Machine-learning screening · Not a laboratory certification</span></div>',unsafe_allow_html=True)
