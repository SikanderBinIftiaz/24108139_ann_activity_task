---
title: Activity Predictor ANN
emoji: 🏃
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Activity Predictor – ANN deployed with Flask

AI Lab Task 5. A Flask web app that serves the ANN trained in Lab Task 4.
Given the timing details of one recorded activity, it predicts the activity type (multi-class classification, 10 classes).

- **Student:** YOUR NAME | **Reg. No:** YOUR REG NO | **Class/Section:** YOUR SECTION
- **Dataset:** Activity annotation data (paah.313) – source: *PASTE PLATFORM AND LINK HERE*
- **Problem type:** multi-class classification | **Target:** `activity`
- **Features (in this order):** `duration`, `start_offset`, `gap_before`, `gap_after` (all in seconds)
- **Model:** Dense(32, ReLU) → Dense(16, ReLU) → Dense(10, softmax), Adam, sparse categorical cross-entropy

## Project structure
```
app.py                Flask application (routes, validation, prediction)
train_and_save.py     Retrains the ANN and saves model + preprocessing objects
model/                ann_model.keras, scaler.joblib, classes.json, meta.json
templates/            index.html, predict.html, result.html, base.html
static/style.css      Styling (glass panels, 3D tilt, pressable buttons)
static/scene.js       3D neural-network view (Three.js), built from the real model layers
static/ui.js          Panel tilt effect
static/form.js        Lights input neurons as fields are filled; example values
static/vendor/        Three.js r128 (MIT licence), bundled so the app works offline
requirements.txt      Python dependencies
Dockerfile            Container config for Hugging Face Docker Space
```

## Run locally
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Open http://localhost:7860

## (Optional) Retrain the model
Place the dataset CSV in `data/` and run:
```bash
python train_and_save.py --csv "data/Activity annotation data_paah.313.csv"
```

## The 3D interface
The scene on the right is drawn from the loaded model: 4 inputs, 32 and 16 hidden neurons, and one output neuron per activity.
Filling a field lights its input neuron. After a prediction, each output neuron grows with its probability and the predicted one glows amber.
Fonts load from Google Fonts when online and fall back to system fonts when offline.

## How to use the app
1. Open the **Predict** page.
2. Enter the four values (seconds). Empty or non-numeric values show an error message.
3. Click **Predict activity** to see the predicted activity, confidence and top probabilities.

## How prediction works
The form values are validated, placed in the training feature order, scaled with the saved `StandardScaler`, and passed to the saved Keras model. The class with the highest softmax probability is displayed.

## Deployment
Deployed as a Docker Space on Hugging Face (port 7860, gunicorn).

- Live app: *PASTE URL*
- GitHub: *PASTE URL*

## Acknowledgements
Dataset: *credit the original authors/source and licence here.*
