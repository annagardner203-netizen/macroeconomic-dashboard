import streamlit as st
from empirical_data import show_empirical_data
from solow_growth import show_solow_growth
from dynamic_models import show_dynamic_models
from dsge_policy import show_dsge_policy

st.set_page_config(
    layout="wide"
)

st.markdown("""
<style>

/* Light professional base */
.stApp {
    background-color: #F8FAFC;
}

/* Garamond headings only */
h1, h2, h3 {
    font-family: Garamond, Georgia, serif !important;
    color: #0A1F33 !important;
    font-weight: 700 !important;
}

/* Normal readable body/widgets */
p, label, span, div {
    color: #1F2937;
}

/* Sidebar navy */
section[data-testid="stSidebar"] {
    background-color: #071A2D;
    border-right: 1px solid #0F2A44;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Buttons */
.stButton > button {
    background-color: #0A1F33 !important;
    color: #FFFFFF !important;
    border-radius: 8px;
    border: none;
    font-weight: 600;
}

.stButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #163A5C !important;
    color: #FFFFFF !important;
}

/* Download buttons */
.stDownloadButton > button {
    background-color: white;
    color: #0A1F33;
    border: 1px solid #0A1F33;
    border-radius: 8px;
    font-weight: 600;
}

/* Metrics */
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #E5E7EB;
}

/* Chart boxes */
[data-testid="stPlotlyChart"] {
    background-color: white;
    border-radius: 12px;
    padding: 8px;
}

/* Alerts */
.stAlert {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

st.sidebar.markdown("### Navigation")

tab = st.sidebar.radio(
    "Choose Module",
    [
        "Empirical Data Suite",
        "Growth & Development",
        "Intertemporal Optimization",
        "DSGE Policy Lab"
    ]
)
st.sidebar.markdown("---")
st.sidebar.caption("ECO 317 Capstone Project")

if tab == "Empirical Data Suite":
    show_empirical_data()

elif tab == "Growth & Development":
    show_solow_growth()

elif tab == "Intertemporal Optimization":
    show_dynamic_models()

elif tab == "DSGE Policy Lab":
    show_dsge_policy()