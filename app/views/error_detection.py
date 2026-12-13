import streamlit as st

from common import FIG, load_homes, load_report

homes = load_homes()
comparison = load_report("model1_comparison.csv")
by_type = load_report("model1_recall_by_error_type.csv")

st.title("Error detection (Model 1)")
st.markdown("Can a machine-learning model detect incorrect EPC records more effectively than simple rule-based checks? "
            "Three approaches were scored on 20,000 test certificates that the models never saw.")

st.dataframe(comparison.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "F1": "{:.2f}", "flagged": "{:,.0f}"}),
             width="stretch")

tab1, tab2, tab3, tab4 = st.tabs(["Comparison", "By error type", "What the model looks at", "Flagged certificates"])
with tab1:
    c = st.columns(2)
    c[0].image(str(FIG / "24_model_comparison.png"))
    c[1].image(str(FIG / "25_precision_recall_curve.png"))
    st.image(str(FIG / "27_confusion_matrices.png"))
with tab2:
    st.markdown("Share of certificates flagged for each kind of error. The `none` row is false alarms on correct certificates.")
    st.dataframe(by_type.style.format("{:.0%}", subset=by_type.columns[:3]).format("{:,.0f}", subset=["test homes"]),
                 width="stretch")
    st.image(str(FIG / "26_recall_by_error_type.png"))
with tab3:
    c = st.columns(2)
    c[0].image(str(FIG / "28_shap_importance.png"))
    c[1].image(str(FIG / "29_shap_beeswarm.png"))
    st.image(str(FIG / "30_shap_one_home.png"))
with tab4:
    c = st.columns(3)
    min_p = c[0].slider("Minimum error probability", 0.0, 1.0, 0.5, 0.05)
    la = c[1].selectbox("Local authority", ["All"] + sorted(homes.local_authority.unique()))
    only_test = c[2].checkbox("Test homes only", value=False)
    t = homes[homes.error_probability >= min_p]
    if la != "All":
        t = t[t.local_authority == la]
    if only_test:
        t = t[t.split == "test"]
    t = t.sort_values("error_probability", ascending=False)
    st.caption(f"{len(t):,} certificates, {t.is_error.mean():.0%} of them really wrong" if len(t) else "No certificates")
    cols = ["home_id", "local_authority", "rating", "sap_score", "predicted_sap", "error_probability", "reasons",
            "rules_broken", "error_type"]
    st.dataframe(t[cols], width="stretch", hide_index=True,
                 column_config={"error_probability": st.column_config.ProgressColumn("error probability", min_value=0, max_value=1, format="%.2f"),
                                "error_type": "label: error type"})
    st.download_button("Download as CSV", t[cols].to_csv(index=False), "flagged_certificates.csv", "text/csv")
    st.caption("Look a home up on the **Homes map** page by typing its ID.")
