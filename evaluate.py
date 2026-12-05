"""Create the result figures in results/.
Usage: python evaluate.py dataset      (keep next to train_model.py)
Needs: pip install pandas numpy scikit-learn matplotlib joblib
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     learning_curve, train_test_split)
from train_model import features

def new_model():
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=160)
    plt.close()

folder = sys.argv[1] if len(sys.argv) > 1 else "dataset"
OUT = Path("results"); OUT.mkdir(exist_ok=True)
files = sorted(Path(folder).rglob("*.csv"))
data = [pd.read_csv(p) for p in files]
X = pd.DataFrame([features(d) for d in data])
y = np.array([str(d["Quality"].iloc[0]).strip().lower() for d in data])
y01 = (y == "perfect").astype(int)

# Same split as train_model.py
Xtr, Xte, ytr, yte = train_test_split(X, y01, test_size=0.2, stratify=y, random_state=42)
model = new_model().fit(Xtr, ytr)
pred = model.predict(Xte)
prob = model.predict_proba(Xte)[:, 1]
print(f"Test accuracy {accuracy_score(yte, pred):.3f} | AUC {roc_auc_score(yte, prob):.3f}")

ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["bad", "perfect"], cmap="Blues")
plt.title("Confusion matrix (test set)"); save("confusion_matrix.png")
RocCurveDisplay.from_predictions(yte, prob, name="Random Forest")
plt.plot([0, 1], [0, 1], "--", color="gray"); plt.title("ROC curve (test set)"); save("roc_curve.png")
PrecisionRecallDisplay.from_predictions(yte, prob, name="Random Forest")
plt.title("Precision-recall, class 'perfect' (test set)"); save("precision_recall.png")

cv = StratifiedKFold(5, shuffle=True, random_state=42)
sizes, tr, va = learning_curve(new_model(), X, y01, cv=cv, train_sizes=np.linspace(0.1, 1, 8),
                               shuffle=True, random_state=42)
plt.plot(sizes, tr.mean(1), "o-", label="Training")
plt.plot(sizes, va.mean(1), "s-", label="Validation (5-fold)")
plt.xlabel("Training files"); plt.ylabel("Accuracy"); plt.title("Learning curve"); plt.legend()
save("learning_curve.png")

pd.Series(model.feature_importances_, index=X.columns).nlargest(15).sort_values().plot.barh()
plt.title("Top 15 features"); save("feature_importance.png")

print("Figures saved in", OUT.resolve())