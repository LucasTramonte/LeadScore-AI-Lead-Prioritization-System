"""Streamlit dashboard: score a single lead or a CSV batch through the LeadScore API."""
import os

import pandas as pd
import requests
import streamlit as st

from src.core import constants as C

API_URL = os.getenv("LEADSCORE_API_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("LEADSCORE_API_KEY", "")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

st.set_page_config(page_title="LeadScore AI", page_icon="🎯", layout="wide")
st.title("LeadScore AI")
st.caption("Lead prioritization: probability of conversion and High / Medium / Low priority.")

try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    st.sidebar.success(f"API: {health.get('status')} · models: {health.get('models_available', '?')}")
except requests.RequestException:
    st.sidebar.error("API unreachable")
    st.stop()


def score(leads):
    r = requests.post(f"{API_URL}/score/batch", json={"leads": leads}, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


tab_single, tab_batch = st.tabs(["Single lead", "CSV batch"])

with tab_single:
    st.info("Enter the lead's features; the API validates ranges and categories.")
    with st.form("lead"):
        cols = st.columns(3)
        lead = {}
        for i, f in enumerate(C.NUMERIC_FEATURES):
            lo, hi = C.NUMERIC_RANGES[f]["min"], C.NUMERIC_RANGES[f]["max"]
            lead[f] = cols[i % 3].number_input(f, min_value=float(lo), max_value=float(hi), value=float(lo))
        for i, f in enumerate(C.BINARY_FEATURES):
            lead[f] = int(cols[i % 3].checkbox(f))
        for i, f in enumerate(C.CATEGORICAL_FEATURES):
            lead[f] = cols[i % 3].selectbox(f, C.CATEGORICAL_VALUES[f])
        go = st.form_submit_button("Score lead")
    if go:
        try:
            st.json(score([lead]))
        except requests.RequestException as exc:
            st.error(f"Scoring failed: {exc}")

with tab_batch:
    up = st.file_uploader("CSV with the feature columns", type="csv")
    if up:
        df = pd.read_csv(up)
        st.dataframe(df.head())
        if st.button("Score batch"):
            try:
                st.json(score(df.head(1000).to_dict("records")))
            except requests.RequestException as exc:
                st.error(f"Scoring failed: {exc}")
