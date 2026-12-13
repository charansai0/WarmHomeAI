import pydeck as pdk
import streamlit as st

from common import EPC_COLOURS, TEESSIDE_VIEW, load_homes, rating_badge

homes = load_homes()
st.title("Homes map")

# ---- filters ----
with st.sidebar:
    st.header("Filters")
    las = st.multiselect("Local authority", sorted(homes.local_authority.unique()), default=sorted(homes.local_authority.unique()))
    ratings = st.multiselect("EPC rating", list("ABCDEFG"), default=list("ABCDEFG"))
    types = st.multiselect("Property type", sorted(homes.property_type.unique()), default=sorted(homes.property_type.unique()))
    show = st.radio("Show", ["All homes", "Flagged by the model", "Broken a rule check", "Labelled errors (the answers)"])
    point_size = st.slider("Dot size", 1, 6, 2)

view = homes[homes.local_authority.isin(las) & homes.rating.isin(ratings) & homes.property_type.isin(types)]
if show == "Flagged by the model":
    view = view[view.flagged == 1]
elif show == "Broken a rule check":
    view = view[view.rules_broken != ""]
elif show == "Labelled errors (the answers)":
    view = view[view.is_error == 1]

c = st.columns(4)
c[0].metric("Homes shown", f"{len(view):,}")
c[1].metric("Rated D or worse", f"{view.rating.isin(list('DEFG')).mean():.0%}" if len(view) else "-")
c[2].metric("Flagged by the model", f"{view.flagged.sum():,}")
c[3].metric("Average SAP score", f"{view.sap_score.mean():.0f}" if len(view) else "-")

st.markdown(" ".join(rating_badge(r) for r in EPC_COLOURS) + "&nbsp; Dots are coloured by the EPC rating on the certificate. "
            "**Click a dot** to see that home.", unsafe_allow_html=True)

# ---- map ----
layer = pdk.Layer("ScatterplotLayer", id="homes", data=view[["home_id", "longitude", "latitude", "rating", "r", "g", "b"]],
                  get_position="[longitude, latitude]", get_fill_color="[r, g, b, 200]", get_radius=12,
                  radius_min_pixels=point_size, radius_max_pixels=12, pickable=True, auto_highlight=True)
deck = pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(**TEESSIDE_VIEW), map_style="light",
                tooltip={"text": "{home_id}  ·  rating {rating}"})
event = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key="homes_map", height=560)

# ---- selected home ----
picked = event.selection.get("objects", {}).get("homes", []) if event else []
typed = st.text_input("...or type a home ID", placeholder="e.g. S000027").strip().upper()
home_id = typed or (picked[0]["home_id"] if picked else None)

if home_id is None:
    st.info("Click a home on the map or type its ID to see its certificate.")
    st.stop()
if home_id not in set(homes.home_id):
    st.error(f"No home with ID {home_id}.")
    st.stop()

h = homes.set_index("home_id").loc[home_id]
st.divider()
top = st.columns([1, 2, 2])
with top[0]:
    st.markdown(f"### {home_id}")
    st.markdown(rating_badge(h.rating, big=True), unsafe_allow_html=True)
    st.caption(f"{h.local_authority} · {h.lsoa21cd}")
with top[1]:
    st.metric("SAP score on the certificate", int(h.sap_score))
    st.metric("SAP score the model predicts from the features", f"{h.predicted_sap:.0f}",
              delta=f"{h.sap_residual:+.0f} recorded vs predicted", delta_color="off")
with top[2]:
    st.metric("Chance the certificate is wrong (Model 1)", f"{h.error_probability:.0%}")
    if h.flagged:
        st.error("**Flagged for checking**")
    else:
        st.success("**Not flagged**")

left, right = st.columns(2)
with left:
    st.subheader("Certificate")
    fields = {"Property": f"{h.property_type}, {h.built_form}", "Built": h.age_band, "Floor area": f"{h.floor_area_m2} m²",
              "Habitable rooms": h.habitable_rooms, "Walls": f"{h.wall_type}, {h.wall_insulation}",
              "Roof": f"{h.roof_type}, {h.roof_insulation}", "Floor": h.floor_type, "Glazing": h.glazing,
              "Heating": f"{h.heating_system} ({h.main_fuel})", "Heating controls": h.heating_controls,
              "Hot water": h.hot_water, "Open fireplaces": h.open_fireplaces,
              "Low-energy lighting": f"{h.low_energy_lighting_pct}%", "Tenure": h.tenure, "Lodged": h.lodgement_date}
    st.table({"": list(fields), "value": [str(v) for v in fields.values()]})
with right:
    st.subheader("Why the model thinks this")
    if h.reasons:
        st.markdown("Features that pushed the error probability up most (from SHAP values):")
        for r in h.reasons.split("; "):
            st.markdown(f"- `{r}`")
    else:
        st.markdown("The model found nothing unusual in this certificate.")
    st.subheader("Rule checks")
    if h.rules_broken:
        for r in h.rules_broken.split("; "):
            st.markdown(f"- ❗ {r}")
    else:
        st.markdown("No rule check is broken.")
    st.subheader("The answer (dataset label)")
    if h.is_error:
        st.warning(f"**This certificate contains an error** ({h.error_type}): {h.what_is_wrong}")
    else:
        st.markdown("This certificate is correct.")
    if h.split == "test":
        st.caption("This home is in the test set: the models never saw it during training.")
    else:
        st.caption("This home is in the training set; its prediction comes from a model trained without it (out-of-fold).")
