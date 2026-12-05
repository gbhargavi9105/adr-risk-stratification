import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="ADR Severity Risk (educational)", layout="centered")
st.title("Adverse Drug Reaction: severe-outcome risk")
st.warning("Research / educational tool only. It is NOT a medical diagnosis or prescribing system.")

@st.cache_resource
def load():
    pipe = joblib.load("models/xgb_pipeline.joblib")
    return pipe, shap.TreeExplainer(pipe.named_steps["clf"])

pipe, explainer = load()
pre = pipe.named_steps["pre"]
CAT = list(pre.transformers_[1][2])          # categorical columns the model was trained with
oh = pre.named_transformers_["cat"].named_steps["oh"]
cats = {c: list(v) for c, v in zip(CAT, oh.categories_)}

c1, c2 = st.columns(2)
age = c1.number_input("Age (years)", 0.0, 110.0, 60.0)
wt = c2.number_input("Weight (kg)", 2.0, 300.0, 70.0)
sex = c1.selectbox("Sex", cats["sex"])
n_drugs = c2.number_input("Number of drugs taken", 1, 50, 3)
n_reac = c1.number_input("Number of reported reactions", 1, 30, 1)
drug = c2.selectbox("Primary suspect drug", cats["ps_drug"])
route = c1.selectbox("Route", cats["route"])
country = c2.selectbox("Country", cats["country"]) if "country" in cats else None
occp = c1.selectbox("Reporter type", cats["occp_cod"])

if st.button("Estimate risk"):
    row = pd.DataFrame([{"age_years": age, "wt_kg": wt, "n_drugs": n_drugs, "n_reactions": n_reac,
                         "sex": sex, "country": country, "occp_cod": occp, "ps_drug": drug, "route": route}])
    row = row[list(pipe.feature_names_in_)]
    p = pipe.predict_proba(row)[0, 1]
    st.metric("Relative risk score (not a calibrated probability)", f"{p:.1%}")
    Xt = pd.DataFrame(pre.transform(row), columns=pre.get_feature_names_out())
    sv = explainer(Xt)
    shap.plots.waterfall(sv[0], max_display=10, show=False)
    st.pyplot(plt.gcf(), clear_figure=True)
    st.caption("Bars show how each feature pushed the risk up (red) or down (blue) from the average.")
