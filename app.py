"""
Titanic survival predictor — Streamlit front-end for the trained logistic regression pipeline.
Run locally: streamlit run app.py
"""

from __future__ import annotations

import joblib
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "titanic_logreg_model.joblib"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run the notebook cell that saves the pipeline (joblib.dump) first."
        )
    return joblib.load(MODEL_PATH)


st.set_page_config(
    page_title="Titanic Survival (Logistic Regression)",
    page_icon="🚢",
    layout="centered",
)

st.title("Titanic survival prediction")
st.caption("Logistic regression model trained on `Titanic_train.csv`.")

try:
    model = load_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

st.markdown(
    "Enter passenger features. The model returns a **binary prediction** "
    "and the **estimated probability of survival** (class 1)."
)

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger class (Pclass)", [1, 2, 3], index=2)
    sex = st.selectbox("Sex", ["female", "male"])
    age = st.slider("Age", 0.0, 100.0, 30.0, 0.5)
    sibsp = st.number_input("Siblings / spouses aboard (SibSp)", 0, 8, 0)
with col2:
    parch = st.number_input("Parents / children aboard (Parch)", 0, 9, 0)
    fare = st.slider("Fare", 0.0, 520.0, 32.0, 0.5)
    embarked = st.selectbox("Embarked", ["C", "Q", "S"], index=2)

if st.button("Predict", type="primary"):
    X = pd.DataFrame(
        [
            {
                "Pclass": pclass,
                "Sex": sex,
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
                "Embarked": embarked,
            }
        ]
    )
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])

    st.subheader("Result")
    survived = pred == 1
    st.write(f"**Predicted survived:** {'Yes' if survived else 'No'} (`{pred}`)")
    st.write(f"**P(survived):** {proba:.1%}")
    st.progress(min(max(proba, 0.0), 1.0))

st.divider()
st.markdown(
    "**Note:** The Kaggle-style file `Titanic_test.csv` has no `Survived` labels. "
    "Metrics in the assignment notebook use a **stratified hold-out split** from the training file."
)
