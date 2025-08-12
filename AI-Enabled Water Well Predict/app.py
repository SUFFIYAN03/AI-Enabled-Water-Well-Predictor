import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import folium_static
import joblib

# Load your model
model = joblib.load('model.pkl')

# Feature preparation
def prepare(lat, lng):
    # Extend with geology, hydrology, etc.
    return np.array([lat, lng, lat*lng]).reshape(1, -1)

# Prediction labeling
def interpret(pred):
    return {
        "Suitability": "High" if pred[0]>0.7 else "Low",
        "Depth (m)": round(pred[1],1),
        "Yield (L/hr)": round(pred[2],1),
        "Drilling": "Rotary" if pred[3]==1 else "Percussion"
    }

st.title("🌊 AI-Enabled Water Well Predictor")

# Map interface
m = folium.Map(location=[20,78], zoom_start=5)
marker = None
coord = st.empty()

m.add_child(folium.LatLngPopup())  # click to get lat/lng
folium_static(m)

if (pt := st.experimental_get_query_params()).get("ll"):
    lat, lng = map(float, pt["ll"][0].split(","))
    coord.write(f"Selected: {lat:.4f}, {lng:.4f}")
    if st.button("Predict Here"):
        feats = prepare(lat, lng)
        p = model.predict(feats)[0]
        results = interpret(p)
        st.json(results)
