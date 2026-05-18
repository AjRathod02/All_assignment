"""
Titanic survival predictor — Streamlit deployment for the logistic regression pipeline.

Run locally:
    pip install -r requirements.txt
    streamlit run streamlit_app.py

Deploy on Streamlit Community Cloud with main file: streamlit_app.py
(include titanic_logreg_model.joblib from the notebook deployment cell).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Register custom transformer when unpickling the saved pipeline
import titanic_preprocessing  # noqa: F401

MODEL_PATH = Path(__file__).resolve().parent / "titanic_logreg_model.joblib"


@st.cache_resource
def load_artifact() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run the deployment cell in Logistic_Regression.ipynb first."
        )
    artifact = joblib.load(MODEL_PATH)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        return artifact
    return {
        "pipeline": artifact,
        "feature_cols": ["Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"],
        "outlier_cols": [],
        "dropped_for_multicollinearity": [],
    }


st.set_page_config(
    page_title="Titanic Survival (Logistic Regression)",
    page_icon="🚢",
    layout="centered",
)

st.title("Titanic survival prediction")
st.caption("Logistic regression trained on Titanic_train.csv (with outlier capping).")

try:
    artifact = load_artifact()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

pipeline = artifact["pipeline"]
feature_cols: list[str] = artifact["feature_cols"]
outlier_cols: list[str] = artifact.get("outlier_cols", [])
dropped: list[str] = artifact.get("dropped_for_multicollinearity", [])

with st.expander("Model preprocessing summary"):
    st.write("**Input features:**", ", ".join(feature_cols))
    if outlier_cols:
        st.write("**IQR winsorization applied to:**", ", ".join(outlier_cols))
    if dropped:
        st.write("**Dropped for multicollinearity:**", ", ".join(dropped))

st.markdown(
    "Enter passenger details. The app returns a **survival prediction** and "
    "**P(survived)** using the same pipeline saved in `titanic_logreg_model.joblib`."
)

col1, col2 = st.columns(2)
values: dict = {}

with col1:
    if "Pclass" in feature_cols:
        values["Pclass"] = st.selectbox("Passenger class (Pclass)", [1, 2, 3], index=2)
    if "Sex" in feature_cols:
        values["Sex"] = st.selectbox("Sex", ["female", "male"])
    if "Age" in feature_cols:
        values["Age"] = st.slider("Age", 0.0, 80.0, 30.0, 0.5)
    if "SibSp" in feature_cols:
        values["SibSp"] = st.number_input("Siblings / spouses aboard (SibSp)", 0, 8, 0)

with col2:
    if "Parch" in feature_cols:
        values["Parch"] = st.number_input("Parents / children aboard (Parch)", 0, 9, 0)
    if "Fare" in feature_cols:
        values["Fare"] = st.slider("Fare", 0.0, 300.0, 32.0, 0.5)
    if "Embarked" in feature_cols:
        values["Embarked"] = st.selectbox("Embarked", ["C", "Q", "S"], index=2)

if st.button("Predict", type="primary"):
    X = pd.DataFrame([values])[feature_cols]
    pred = int(pipeline.predict(X)[0])
    proba = float(pipeline.predict_proba(X)[0, 1])

    st.subheader("Result")
    st.write(f"**Predicted survived:** {'Yes' if pred == 1 else 'No'} (`{pred}`)")
    st.write(f"**P(survived):** {proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))

st.divider()
st.markdown(
    "**Deployment files:** `streamlit_app.py` + `titanic_logreg_model.joblib` + "
    "`titanic_preprocessing.py`"
)
