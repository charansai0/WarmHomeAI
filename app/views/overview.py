import altair as alt
import pandas as pd
import streamlit as st

from common import EPC_COLOURS, load_homes, load_lsoa, load_report

homes = load_homes()
lsoa = load_lsoa()
m1 = load_report("model1_comparison.csv")
m2 = load_report("model2_results.csv")

st.title("WarmHome AI")
st.markdown("Finding errors in home **Energy Performance Certificates (EPCs)** and predicting **fuel poverty** "
            "by neighbourhood, using machine learning on a public Kaggle dataset.")

c = st.columns(4)
c[0].metric("Homes (Middlesbrough and Redcar & Cleveland)", f"{len(homes):,}")
c[1].metric("Rated D or worse", f"{homes.rating.isin(list('DEFG')).mean():.0%}")
c[2].metric("Certificates flagged by Model 1", f"{homes.flagged.sum():,}")
c[3].metric("Neighbourhoods in England (Model 2)", f"{len(lsoa):,}")

left, right = st.columns(2)
with left:
    st.subheader("EPC ratings of the homes")
    counts = homes.rating.value_counts().reindex(list("ABCDEFG"), fill_value=0).rename_axis("rating").reset_index(name="homes")
    chart = alt.Chart(counts).mark_bar().encode(
        x=alt.X("rating:N", sort=list("ABCDEFG"), title="EPC rating", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("homes:Q", title="homes"),
        color=alt.Color("rating:N", scale=alt.Scale(domain=list(EPC_COLOURS), range=list(EPC_COLOURS.values())), legend=None),
        tooltip=["rating", alt.Tooltip("homes:Q", format=",")])
    st.altair_chart(chart, width="stretch")
with right:
    st.subheader("Results at a glance")
    st.markdown(f"""
**Model 1, error detection** (20,000 test certificates)
- Rule checks: F1 **{m1.loc['A. Rule checks', 'F1']:.2f}**
- SAP score model: F1 **{m1.loc['B. SAP score model', 'F1']:.2f}**
- Error classifier: F1 **{m1.loc['C. Error classifier', 'F1']:.2f}** (precision {m1.loc['C. Error classifier', 'precision']:.2f}, recall {m1.loc['C. Error classifier', 'recall']:.2f})

**Model 2, fuel poverty** (each region predicted without seeing it)
- Deprivation only: average error **{m2.loc['Deprivation only', 'MAE']:.2f}** percentage points
- LightGBM, all features: average error **{m2.loc['LightGBM (all features)', 'MAE']:.2f}** points, R² {m2.loc['LightGBM (all features)', 'R²']:.2f}
""")

st.subheader("How to use this app")
st.markdown("""
- **Homes map**: every home coloured by its EPC rating. Click a home to see its certificate, what the model predicts and why it was flagged.
- **Error detection (Model 1)**: how the rule checks and the machine-learning models compare, and a list of flagged certificates.
- **Fuel poverty (Model 2)**: a map of actual and predicted fuel poverty for any region of England.
""")
st.caption("The homes are synthetic: no real person or property is shown. Neighbourhood figures are official modelled estimates. "
           "Explanations come from SHAP values of the models; no language model is used.")
