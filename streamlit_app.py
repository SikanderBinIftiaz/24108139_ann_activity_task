import json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import joblib
import pandas as pd
import streamlit as st
from tensorflow import keras

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

st.set_page_config(page_title="Activity Predictor", page_icon="🏃")

FIELDS = [
    ("duration", "Duration of the activity (seconds)", 1.0, 7200.0, 120.0),
    ("start_offset", "Start offset (seconds)", 0.0, 86400.0, 300.0),
    ("gap_before", "Gap before the activity (seconds)", 0.0, 86400.0, 0.0),
    ("gap_after", "Gap after the activity (seconds)", 0.0, 86400.0, 30.0),
]


@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(os.path.join(MODEL_DIR, "ann_model.keras"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    classes = json.load(open(os.path.join(MODEL_DIR, "classes.json")))
    meta = json.load(open(os.path.join(MODEL_DIR, "meta.json")))
    return model, scaler, classes, meta


model, scaler, classes, meta = load_artifacts()
assert [f[0] for f in FIELDS] == meta["features"], "Feature order differs from training"

st.title("Which activity is this?")
st.write(
    "Enter the timing of one recorded activity. A neural network trained on "
    "annotated activity data predicts what the person was doing."
)
if meta.get("test_accuracy") is not None:
    st.caption(f"Test accuracy: {meta['test_accuracy'] * 100:.1f}%")

with st.expander("Activities it recognizes"):
    st.write(", ".join(classes))

with st.form("predict_form"):
    values = []
    for name, label, lo, hi, default in FIELDS:
        values.append(
            st.number_input(label, min_value=lo, max_value=hi, value=default, step=1.0)
        )
    submitted = st.form_submit_button("Predict activity")

if submitted:
    x = np.array([values], dtype="float32")
    x_scaled = scaler.transform(x)
    probs = model.predict(x_scaled, verbose=0)[0]
    order = np.argsort(probs)[::-1]

    st.success(f"Predicted activity: **{classes[order[0]]}**")
    st.write(f"Confidence: **{probs[order[0]] * 100:.2f}%**")

    top = pd.DataFrame(
        {
            "Activity": [classes[i] for i in order[:5]],
            "Probability (%)": [round(float(probs[i]) * 100, 2) for i in order[:5]],
        }
    ).set_index("Activity")
    st.subheader("Most likely activities")
    st.bar_chart(top)