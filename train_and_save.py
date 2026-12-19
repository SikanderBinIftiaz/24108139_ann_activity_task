"""
Retrains the Lab Task 4 ANN and saves everything the Flask app needs:
  model/ann_model.keras   - trained network
  model/scaler.joblib     - StandardScaler fitted on the training data
  model/classes.json      - activity names in label order
  model/meta.json         - feature order + test accuracy
Run:  python train_and_save.py --csv "data/Activity annotation data_paah.313.csv"
"""
import argparse, json, os
import numpy as np, pandas as pd, joblib, sklearn
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler, LabelEncoder

SEED = 42
FEATURES = ["duration", "start_offset", "gap_before", "gap_after"]

def to_sec(t):
    h, m, s = map(int, str(t).split(":"))
    return h * 3600 + m * 60 + s

def build_table(raw):
    raw = raw.copy()
    raw.columns = raw.columns.str.strip()
    if "ID" in raw.columns and (raw["ID"] == 1020).any():       # typo fix from Lab 4
        raw.loc[raw["ID"] == 1020, "Sitting: end"] = "13:24:40"
    activities = sorted({c.split(":")[0] for c in raw.columns if c != "ID"})
    rows = []
    for _, r in raw.iterrows():
        segs = sorted([(a, to_sec(r[f"{a}: start"]), to_sec(r[f"{a}: end"])) for a in activities],
                      key=lambda x: x[1])
        t0 = segs[0][1]
        for i, (a, s, e) in enumerate(segs):
            prev_end = segs[i - 1][2] if i > 0 else s
            next_start = segs[i + 1][1] if i < len(segs) - 1 else e
            rows.append({"ID": r["ID"], "group": (int(r["ID"]) - 1000) // 2,
                         "duration": e - s, "start_offset": s - t0,
                         "gap_before": s - prev_end, "gap_after": next_start - e,
                         "activity": a})
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()

    np.random.seed(SEED); tf.random.set_seed(SEED)
    df = build_table(pd.read_csv(args.csv))
    X = df[FEATURES].values
    le = LabelEncoder(); y = le.fit_transform(df["activity"])

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                  .split(X, y, groups=df["group"]))
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[tr]); X_test = scaler.transform(X[te])

    model = keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(le.classes_), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()
    model.fit(X_train, y[tr], epochs=args.epochs, batch_size=16, validation_split=0.2, verbose=1)
    loss, acc = model.evaluate(X_test, y[te], verbose=0)
    print(f"\nTest loss: {loss:.4f} | Test accuracy: {acc:.4f}")

    os.makedirs("model", exist_ok=True)
    model.save("model/ann_model.keras")
    joblib.dump(scaler, "model/scaler.joblib")
    json.dump(list(le.classes_), open("model/classes.json", "w"), indent=2)
    json.dump({"features": FEATURES, "test_accuracy": round(float(acc), 4)},
              open("model/meta.json", "w"), indent=2)

    print("\nSaved files in ./model")
    print("\nPaste these pinned versions into requirements.txt:")
    print(f"tensorflow-cpu=={tf.__version__}")
    print(f"scikit-learn=={sklearn.__version__}")
    print(f"numpy=={np.__version__}")
    print(f"joblib=={joblib.__version__}")

if __name__ == "__main__":
    main()
