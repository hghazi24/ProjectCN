"""
STEP 3: Isolation Forest baseline (second detector, for comparison).

Isolation Forest is a simple detector with no neural network. It is trained on the
same NORMAL-only training data, and the threshold is chosen the same way
(percentile of normal validation scores), so the comparison with the autoencoder is fair.

Run:
    python 03_isolation_forest.py
"""
import argparse, json, os, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/processed/dataset.npz")
parser.add_argument("--out_dir", default="results")
parser.add_argument("--n_estimators", type=int, default=200)
parser.add_argument("--percentile", type=float, default=95.0)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

d = np.load(args.data, allow_pickle=True)
X_train, X_val, X_test, y_test, test_type = d["X_train"], d["X_val"], d["X_test"], d["y_test"], d["test_type"]

t0 = time.time()
clf = IsolationForest(n_estimators=args.n_estimators, random_state=args.seed, n_jobs=-1).fit(X_train)
print(f"Trained Isolation Forest in {time.time() - t0:.1f}s")

score = lambda X: -clf.score_samples(X)       # higher = more anomalous
threshold = np.percentile(score(X_val), args.percentile)
s_test = score(X_test)
pred = (s_test > threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "threshold": float(threshold),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "f1": float(f1_score(y_test, pred)),
    "false_positive_rate": float(fp / (fp + tn)),
    "roc_auc": float(roc_auc_score(y_test, s_test)),
    "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    "fraction_flagged_per_type": {t: float(pred[test_type == t].mean()) for t in np.unique(test_type)},
}
print(json.dumps(metrics, indent=2))
json.dump(metrics, open(os.path.join(args.out_dir, "isolation_forest_metrics.json"), "w"), indent=2)

# ---------------- comparison table with the autoencoder (if its results exist)
ae_path = os.path.join(args.out_dir, "autoencoder_metrics.json")
if os.path.exists(ae_path):
    ae = json.load(open(ae_path))
    keys = ["precision", "recall", "f1", "false_positive_rate", "roc_auc"]
    table = pd.DataFrame({"Autoencoder": [ae[k] for k in keys],
                          "Isolation Forest": [metrics[k] for k in keys]}, index=keys).round(4)
    print("\nDetection comparison:\n", table)
    table.to_csv(os.path.join(args.out_dir, "detection_comparison.csv"))

    types = [t for t in ae["fraction_flagged_per_type"]]
    x = np.arange(len(types)); w = 0.38
    plt.figure(figsize=(8, 4))
    plt.bar(x - w / 2, [ae["fraction_flagged_per_type"][t] for t in types], w, label="Autoencoder")
    plt.bar(x + w / 2, [metrics["fraction_flagged_per_type"].get(t, 0) for t in types], w, label="Isolation Forest")
    plt.xticks(x, types, rotation=30, ha="right"); plt.ylabel("Fraction flagged")
    plt.title("Fraction of each traffic type flagged (BENIGN = false-positive rate)")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "fig_detection_comparison.png"), dpi=200); plt.close()
else:
    print("\n(Run 02_train_autoencoder.py first to get the comparison table.)")
