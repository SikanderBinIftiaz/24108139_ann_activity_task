import json, math, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, joblib
from flask import Flask, render_template, request
from tensorflow import keras

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

app = Flask(__name__)

# ---- Load the saved model and preprocessing objects once, at start-up ----
model = keras.models.load_model(os.path.join(MODEL_DIR, "ann_model.keras"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
classes = json.load(open(os.path.join(MODEL_DIR, "classes.json")))
meta = json.load(open(os.path.join(MODEL_DIR, "meta.json")))

# Feature order MUST match training
FIELDS = [
    {"name": "duration",     "label": "Duration of the activity (seconds)",
     "help": "How long the activity lasted, e.g. 120", "min": 1,   "max": 7200},
    {"name": "start_offset", "label": "Start offset (seconds)",
     "help": "Seconds from the start of the recording session to the start of this activity, e.g. 300", "min": 0, "max": 86400},
    {"name": "gap_before",   "label": "Gap before the activity (seconds)",
     "help": "Idle seconds between the previous activity and this one, e.g. 0", "min": 0, "max": 86400},
    {"name": "gap_after",    "label": "Gap after the activity (seconds)",
     "help": "Idle seconds between this activity and the next one, e.g. 30", "min": 0, "max": 86400},
]
assert [f["name"] for f in FIELDS] == meta["features"], "Feature order differs from training"

# Real architecture, read from the loaded model (drawn in the 3D scene)
LAYER_SIZES = [len(meta["features"])] + [l.units for l in model.layers if hasattr(l, "units")]


@app.context_processor
def inject_globals():
    return {"layer_sizes": LAYER_SIZES, "n_classes": len(classes)}


def validate(form):
    """Return (values_as_float_list, errors, raw_values)."""
    values, errors, raw = [], [], {}
    for f in FIELDS:
        text = (form.get(f["name"]) or "").strip()
        raw[f["name"]] = text
        if text == "":
            errors.append(f"'{f['label']}' is required.")
            continue
        try:
            v = float(text)
        except ValueError:
            errors.append(f"'{f['label']}' must be a number (you entered '{text}').")
            continue
        if not math.isfinite(v):
            errors.append(f"'{f['label']}' must be a finite number.")
        elif v < f["min"] or v > f["max"]:
            errors.append(f"'{f['label']}' must be between {f['min']} and {f['max']}.")
        else:
            values.append(v)
    return values, errors, raw


@app.route("/")
def home():
    return render_template("index.html", classes=classes, accuracy=meta.get("test_accuracy"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", fields=FIELDS, errors=[], values={})
    values, errors, raw = validate(request.form)
    if errors:
        return render_template("predict.html", fields=FIELDS, errors=errors, values=raw), 400

    x = np.array([values], dtype="float32")        # same order as training
    x_scaled = scaler.transform(x)                 # same scaling as training
    probs = model.predict(x_scaled, verbose=0)[0]  # ANN forward pass
    order = np.argsort(probs)[::-1]
    top = [{"label": classes[i], "prob": round(float(probs[i]) * 100, 2)} for i in order[:5]]
    return render_template("result.html", prediction=classes[order[0]],
                           confidence=top[0]["prob"], top=top,
                           probs_all=[round(float(p), 4) for p in probs],
                           pred_index=int(order[0]),
                           inputs=[(f["label"], raw[f["name"]]) for f in FIELDS])


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)
