"""Shared data loading and colours for the WarmHome AI web app."""
from pathlib import Path

import geopandas as gpd
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PRED = DATA / "predictions"
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

# official EPC band colours
EPC_COLOURS = {"A": "#008054", "B": "#19b459", "C": "#8dce46", "D": "#ffd500",
               "E": "#fcaa65", "F": "#ef8023", "G": "#e9153b"}
EPC_RGB = {k: [int(v[i:i + 2], 16) for i in (1, 3, 5)] for k, v in EPC_COLOURS.items()}
TEESSIDE_VIEW = dict(latitude=54.56, longitude=-1.13, zoom=10.3)


@st.cache_data(show_spinner="Loading 100,000 homes...")
def load_homes():
    homes = pd.read_csv(DATA / "raw" / "epc_homes_synthetic.csv")
    preds = pd.read_csv(PRED / "home_predictions.csv").fillna({"rules_broken": "", "reasons": ""})
    homes = homes.merge(preds, on="home_id", how="left")
    homes[["r", "g", "b"]] = pd.DataFrame(homes.rating.map(EPC_RGB).tolist(), index=homes.index)
    return homes


@st.cache_data
def load_lsoa():
    return pd.read_csv(PRED / "lsoa_predictions.csv")


@st.cache_resource(show_spinner="Loading neighbourhood boundaries...")
def load_boundaries():
    return gpd.read_file(PRED / "lsoa_boundaries_light.geojson")


@st.cache_data
def load_report(name):
    return pd.read_csv(REPORTS / name, index_col=0)


def rating_badge(rating, big=False):
    size = "2.2rem" if big else "1rem"
    text = "#0b0b0b" if rating in "CDE" else "white"
    return (f"<span style='background:{EPC_COLOURS[rating]};color:{text};font-weight:700;font-size:{size};"
            f"padding:0.1em 0.55em;border-radius:6px'>{rating}</span>")
