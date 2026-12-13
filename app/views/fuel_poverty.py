import json

import matplotlib
import numpy as np
import pydeck as pdk
import streamlit as st

from common import FIG, load_boundaries, load_lsoa, load_report

lsoa = load_lsoa()
bounds = load_boundaries()
results = load_report("model2_results.csv")
by_region = load_report("model2_by_region.csv")

st.title("Fuel poverty (Model 2)")
st.markdown("How accurately can the share of households in fuel poverty in each neighbourhood be predicted from housing, "
            "deprivation and census features? Each region is predicted by a model trained on the **other eight** regions.")

c = st.columns(3)
c[0].metric("Average error, LightGBM", f"{results.loc['LightGBM (all features)', 'MAE']:.2f} points")
c[1].metric("Average error, deprivation only", f"{results.loc['Deprivation only', 'MAE']:.2f} points")
c[2].metric("R², LightGBM", f"{results.loc['LightGBM (all features)', 'R²']:.2f}")

# ---- map ----
regions = sorted(lsoa.region.unique())
c = st.columns([2, 2, 3])
region = c[0].selectbox("Region", regions, index=regions.index("North East"))
las = sorted(lsoa[lsoa.region == region].local_authority.unique())
la = c[1].selectbox("Local authority", ["Whole region"] + las,
                    index=(las.index("Middlesbrough") + 1) if "Middlesbrough" in las else 0)
measure = c[2].radio("Colour by", ["Actual % fuel poor", "Predicted % fuel poor", "Prediction error"], horizontal=True)

sel = lsoa[lsoa.region == region] if la == "Whole region" else lsoa[lsoa.local_authority == la]
gdf = bounds.merge(sel, on="lsoa21cd")
col = {"Actual % fuel poor": "pct_fuel_poor", "Predicted % fuel poor": "predicted_pct_fuel_poor", "Prediction error": "error"}[measure]
if col == "error":
    lim = max(gdf.error.abs().quantile(0.98), 0.5)
    norm, cmap = matplotlib.colors.Normalize(-lim, lim), matplotlib.colormaps["RdBu_r"]
else:
    norm, cmap = matplotlib.colors.Normalize(0, 25), matplotlib.colormaps["YlOrRd"]
gdf["fill"] = [[int(255 * v) for v in cmap(norm(x))[:3]] + [190] for x in gdf[col]]
gdf["actual"] = gdf.pct_fuel_poor.round(1)
gdf["predicted"] = gdf.predicted_pct_fuel_poor.round(1)

centre = gdf.geometry.union_all().centroid
span = max(np.ptp(gdf.total_bounds[[0, 2]]), np.ptp(gdf.total_bounds[[1, 3]]))
zoom = float(np.clip(9.5 - np.log2(max(span, 0.01) / 0.25), 5.5, 12))
layer = pdk.Layer("GeoJsonLayer", id="lsoa", data=json.loads(gdf[["lsoa_name", "actual", "predicted", "fill", "geometry"]].to_json()),
                  get_fill_color="properties.fill", get_line_color=[255, 255, 255, 120], line_width_min_pixels=0.4,
                  pickable=True, auto_highlight=True)
deck = pdk.Deck(layers=[layer], map_style="light",
                initial_view_state=pdk.ViewState(latitude=centre.y, longitude=centre.x, zoom=zoom),
                tooltip={"text": "{lsoa_name}\nactual {actual}% · predicted {predicted}%"})
st.pydeck_chart(deck, height=520, key=f"lsoa_map_{region}_{la}")
if col == "error":
    st.caption(f"Red = predicted too high, blue = too low (scale ±{lim:.1f} points).")
else:
    st.caption("Light yellow = little fuel poverty, dark red = 25% of households or more.")

c = st.columns(3)
c[0].metric("Neighbourhoods shown", f"{len(sel):,}")
c[1].metric("Actual fuel poverty (average)", f"{sel.pct_fuel_poor.mean():.1f}%")
c[2].metric("Average prediction error", f"{sel.error.abs().mean():.2f} points", delta=f"{sel.error.mean():+.2f} bias", delta_color="off")

tab1, tab2, tab3 = st.tabs(["By region", "What drives fuel poverty", "Neighbourhood table"])
with tab1:
    st.dataframe(by_region.style.format("{:.2f}").format("{:,.0f}", subset=["neighbourhoods"]), width="stretch")
    c = st.columns(2)
    c[0].image(str(FIG / "33_model2_by_region.png"))
    c[1].image(str(FIG / "32_model2_cv_comparison.png"))
    st.image(str(FIG / "34_model2_pred_vs_actual.png"))
with tab2:
    c = st.columns(2)
    c[0].image(str(FIG / "35_model2_shap_importance.png"))
    c[1].image(str(FIG / "36_model2_shap_beeswarm.png"))
with tab3:
    st.dataframe(sel[["lsoa21cd", "lsoa_name", "local_authority", "pct_fuel_poor", "predicted_pct_fuel_poor",
                      "deprivation_only_prediction", "error"]].sort_values("pct_fuel_poor", ascending=False).round(2),
                 width="stretch", hide_index=True)
st.caption("Fuel poverty figures are official modelled estimates. Results describe neighbourhoods, not individual households.")
