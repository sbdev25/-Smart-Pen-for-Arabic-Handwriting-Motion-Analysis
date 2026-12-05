"""Good/bad handwriting from motion. No writer names used.
Train:    python writing_model.py train dataset
Predict:  python writing_model.py predict path/to/file.csv
Needs:    pip install pandas numpy scikit-learn joblib
"""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

SENSORS = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z"]

def features(d):
    s = d[SENSORS].dropna().copy()
    s["Accel_Mag"] = np.linalg.norm(s[SENSORS[:3]], axis=1)
    s["Gyro_Mag"] = np.linalg.norm(s[SENSORS[3:]], axis=1)
    f = {"n_rows": len(s),
         "is_phrase": int(str(d["Writing_Type"].iloc[0]).strip().lower() == "phrase")}
    for c in s.columns:
        x = s[c].to_numpy()
        dx = np.diff(x)
        f.update({f"{c}_mean": x.mean(), f"{c}_std": x.std(), f"{c}_min": x.min(),
                  f"{c}_max": x.max(), f"{c}_energy": np.mean(x ** 2),
                  f"{c}_jerk": np.abs(dx).mean(), f"{c}_jerk_std": dx.std()})
    return f

def train(folder):
    files = sorted(Path(folder).rglob("*.csv"))
    X, y = [], []
    for p in files:
        d = pd.read_csv(p)
        label = str(d["Quality"].iloc[0]).strip().lower()
        if label not in ("perfect", "bad"):
            raise ValueError(f"Unknown label {label!r} in {p.name}")
        X.append(features(d))
        y.append(label)
    X = pd.DataFrame(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print(f"{len(y)} files | train {len(ytr)} | test {len(yte)}")
    print(f"Train accuracy: {accuracy_score(ytr, model.predict(Xtr)):.3f}")
    print(f"Test accuracy:  {accuracy_score(yte, pred):.3f}")
    print("Confusion matrix (rows=true, cols=predicted) [bad, perfect]:")
    print(confusion_matrix(yte, pred, labels=["bad", "perfect"]))
    print(classification_report(yte, pred, digits=3))
    model.fit(X, y)  # final model uses all files
    joblib.dump(model, "writing_model.joblib")
    print("Saved writing_model.joblib")

def predict(path):
    model = joblib.load("writing_model.joblib")
    X = pd.DataFrame([features(pd.read_csv(path))])
    prob = dict(zip(model.classes_, model.predict_proba(X)[0]))
    best = max(prob, key=prob.get)
    print(f"Prediction: {best} (model score {prob[best]:.0%})")

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("train", "predict"):
        sys.exit(__doc__)
    (train if sys.argv[1] == "train" else predict)(sys.argv[2])