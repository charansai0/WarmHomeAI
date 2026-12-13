r"""WarmHome AI web app. Run from the project folder with:
    Windows:      .venv\Scripts\python -m streamlit run app\app.py
    macOS/Linux:  .venv/bin/python -m streamlit run app/app.py
"""
import streamlit as st

from common import DATA, PRED

st.set_page_config(page_title="WarmHome AI", page_icon="🏠", layout="wide")

NEEDED = [DATA / "raw" / "epc_homes_synthetic.csv", PRED / "home_predictions.csv",
          PRED / "lsoa_predictions.csv", PRED / "lsoa_boundaries_light.geojson"]
if not all(f.exists() for f in NEEDED):
    st.error("The data has not been built yet. From the project folder run `run_all.bat` (Windows) "
             "or `./run_all.sh` (macOS/Linux), or notebooks 01 to 04 in order, then refresh this page.")
    st.stop()

pages = [
    st.Page("views/overview.py", title="Overview", icon="🏠", default=True),
    st.Page("views/homes_map.py", title="Homes map", icon="🗺️"),
    st.Page("views/error_detection.py", title="Error detection (Model 1)", icon="🔍"),
    st.Page("views/fuel_poverty.py", title="Fuel poverty (Model 2)", icon="🔥"),
]
st.navigation(pages).run()
