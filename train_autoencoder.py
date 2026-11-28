"""
STEP 2: Train the autoencoder on NORMAL traffic only, then test it.

What this script does (in plain words):
  1. Loads the prepared data.
  2. Builds a small neural network that squeezes each connection into a tiny summary and rebuilds it.
  3. Trains it ONLY on normal traffic, so it learns to rebuild normal traffic well.
  4. Computes a "rebuild error" for every connection. High error = looks unusual.
  5. Picks a threshold from the normal VALIDATION data (e.g. 95% of normal rows fall below it).
  6. Applies the threshold to the test set (normal + attacks) and reports precision, recall, F1, etc.

Run:
    python 02_train_autoencoder.py
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
import tensorflow as tf
from tensorflow import keras

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/processed/dataset.npz")
parser.add_argument("--out_dir", default="results")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch_size", type=int, default=256)
parser.add_argument("--percentile", type=float, default=95.0,
                    help="threshold = this percentile of validation (normal) errors")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

tf.keras.utils.set_random_seed(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

d = np.load(args.data, allow_pickle=True)
X_train, X_val, X_test, y_test, test_type = d["X_train"], d["X_val"], d["X_test"], d["y_test"], d["test_type"]
n_features = X_train.shape[1]
print(f"Features: {n_features}, train rows: {len(X_train):,}")

# ------------------------------------------------------------ build the autoencoder
# n_features -> 64 -> 32 -> 16 (the tiny "summary") -> 32 -> 64 -> n_features
inp = keras.Input(shape=(n_features,))
x = keras.layers.Dense(64, activation="relu")(inp)
x = keras.layers.Dense(32, activation="relu")(x)
x = keras.layers.Dense(16, activation="relu")(x)
x = keras.layers.Dense(32, activation="relu")(x)
x = keras.layers.Dense(64, activation="relu")(x)
out = keras.layers.Dense(n_features, activation="linear")(x)
model = keras.Model(inp, out, name="autoencoder")
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
model.summary()

# ------------------------------------------------------------ train (input = target: "rebuild yourself")
early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
hist = model.fit(X_train, X_train, validation_data=(X_val, X_val),
                 epochs=args.epochs, batch_size=args.batch_size, callbacks=[early], verbose=2)
model.save(os.path.join(args.out_dir, "autoencoder.keras"))

# ------------------------------------------------------------ rebuild errors
def rebuild_error(X):
    """Mean squared difference between the real connection and the rebuilt one."""
    recon = model.predict(X, batch_size=2048, verbose=0)
    return np.mean((X - recon) ** 2, axis=1)

err_val = rebuild_error(X_val)
err_test = rebuild_error(X_test)
threshold = np.percentile(err_val, args.percentile)
print(f"\nThreshold ({args.percentile}th percentile of normal validation error): {threshold:.6f}")

# ------------------------------------------------------------ evaluate
pred = (err_test > threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
metrics = {
    "threshold": float(threshold),
    "precision": float(precision_score(y_test, pred)),
    "recall": float(recall_score(y_test, pred)),
    "f1": float(f1_score(y_test, pred)),
    "false_positive_rate": float(fp / (fp + tn)),
    "roc_auc": float(roc_auc_score(y_test, err_test)),
    "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
}
per_type = {t: float(pred[test_type == t].mean()) for t in np.unique(test_type)}
metrics["fraction_flagged_per_type"] = per_type   # for attacks this is the recall; for BENIGN it is the FPR
print(json.dumps(metrics, indent=2))
json.dump(metrics, open(os.path.join(args.out_dir, "autoencoder_metrics.json"), "w"), indent=2)

# ------------------------------------------------------------ plots
plt.figure(figsize=(6, 4))
plt.plot(hist.history["loss"], label="train"); plt.plot(hist.history["val_loss"], label="validation")
plt.xlabel("Epoch"); plt.ylabel("MSE loss"); plt.title("Autoencoder training curve"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, "fig_training_curve.png"), dpi=200); plt.close()

plt.figure(figsize=(6, 4))
bins = np.logspace(np.log10(max(err_test.min(), 1e-8)), np.log10(err_test.max()), 60)
plt.hist(err_test[y_test == 0], bins=bins, alpha=0.6, label="normal")
plt.hist(err_test[y_test == 1], bins=bins, alpha=0.6, label="attack")
plt.axvline(threshold, color="k", ls="--", label="threshold")
plt.xscale("log"); plt.xlabel("Rebuild error"); plt.ylabel("Count")
plt.title("Rebuild error: normal vs attack"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, "fig_error_histogram.png"), dpi=200); plt.close()

fpr, tpr, _ = roc_curve(y_test, err_test)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}"); plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.title("ROC curve (autoencoder)")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, "fig_roc.png"), dpi=200); plt.close()

print("\nSaved model, metrics and figures to", args.out_dir)
