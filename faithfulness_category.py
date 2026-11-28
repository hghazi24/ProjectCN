"""
STEP 5: Category-level faithfulness test (replaces the failed feature-level test in step 4).

Why: resetting 5 scattered features to "normal" values can create impossible feature combinations
(network features are strongly correlated), which makes the anomaly score go UP. Instead we reset a
WHOLE category (e.g. all timing features) to normal values, which stays self-consistent.

Question: if the explainer blames category X, does making category X look normal lower the
anomaly score more than making something else look normal?

For every flagged attack connection we reset to normal values:
   (A) the category blamed by the FAST explainer
   (B) a randomly chosen OTHER category
   (C) a random set of features of the same size as (A)
   (D) the category blamed by SHAP (on a small sample)
and report the mean fractional drop in anomaly score (higher = that choice mattered more),
plus how often (A) beats (B), and how often SHAP and the fast explainer blame the same category.

Run:
    python 05_faithfulness_category.py            (add --n_shap 0 to skip SHAP)
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/processed/dataset.npz")
parser.add_argument("--model", default="results/autoencoder.keras")
parser.add_argument("--features", default="data/processed/feature_names.csv")
parser.add_argument("--metrics", default="results/autoencoder_metrics.json")
parser.add_argument("--out_dir", default="results")
parser.add_argument("--n", type=int, default=1000, help="flagged attack connections to test")
parser.add_argument("--n_shap", type=int, default=30, help="connections also explained with SHAP (0 = skip)")
parser.add_argument("--shap_background", type=int, default=50)
parser.add_argument("--shap_nsamples", type=int, default=200)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
rng = np.random.RandomState(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

CATEGORY_RULES = [
    ("TCP flags",      ["flag"]),
    ("timing",         ["iat", "duration", "active", "idle"]),
    ("traffic volume", ["total fwd packets", "total backward packets", "total length", "bytes/s",
                        "packets/s", "subflow", "bulk", "down/up", "act_data_pkt"]),
    ("packet size",    ["length", "size", "header", "segment", "min_seg", "win_bytes"]),
]
def categorize(name):
    n = name.lower()
    for cat, keys in CATEGORY_RULES:
        if any(k in n for k in keys):
            return cat
    return "other"

d = np.load(args.data, allow_pickle=True)
X_train, X_test, y_test, test_type = d["X_train"], d["X_test"], d["y_test"], d["test_type"]
names = pd.read_csv(args.features, header=None)[0].astype(str).tolist()
model = keras.models.load_model(args.model)
threshold = json.load(open(args.metrics))["threshold"]
cats = np.array([categorize(n) for n in names])
cat_names = [c for c in ["packet size", "timing", "TCP flags", "traffic volume", "other"] if c in cats]
members = {c: np.where(cats == c)[0] for c in cat_names}
print("Features per category:", {c: len(v) for c, v in members.items()})

recon = lambda X: model(np.asarray(X, dtype="float32"), training=False).numpy()
def score(X):
    return np.concatenate([np.mean((X[i:i+20000] - recon(X[i:i+20000])) ** 2, axis=1) for i in range(0, len(X), 20000)])

err_all = score(X_test)
flagged = np.where((y_test == 1) & (err_all > threshold))[0]
types = np.unique(test_type[flagged])
per_type = max(1, args.n // len(types))
sel = np.concatenate([rng.choice(flagged[test_type[flagged] == t],
                      min(per_type, int((test_type[flagged] == t).sum())), replace=False) for t in types])
X_sel, type_sel = X_test[sel].astype("float32"), test_type[sel]
print(f"Testing {len(sel):,} flagged attack connections\n")

normal_ref = np.median(X_train, axis=0).astype("float32")
E = (X_sel - recon(X_sel)) ** 2
cat_err = np.stack([E[:, members[c]].sum(1) for c in cat_names], axis=1)
top_fast = cat_err.argmax(1)

def reset(X, feat_lists):
    X2 = X.copy()
    for r, fs in enumerate(feat_lists):
        X2[r, fs] = normal_ref[fs]
    return X2
s0 = score(X_sel)
drop = lambda X2: (s0[:len(X2)] - score(X2)) / s0[:len(X2)]

d_fast = drop(reset(X_sel, [members[cat_names[t]] for t in top_fast]))
other = [rng.choice([i for i in range(len(cat_names)) if i != t]) for t in top_fast]
d_other = drop(reset(X_sel, [members[cat_names[o]] for o in other]))
d_rand = drop(reset(X_sel, [rng.choice(len(names), len(members[cat_names[t]]), replace=False) for t in top_fast]))
win_rate = float(np.mean(d_fast > d_other))

res = {"n": int(len(sel)),
       "mean_drop_fast_blamed_category": float(d_fast.mean()),
       "mean_drop_random_other_category": float(d_other.mean()),
       "mean_drop_random_same_size_features": float(d_rand.mean()),
       "fast_beats_other_category_rate": win_rate}
per_type_tbl = pd.DataFrame({"type": type_sel, "fast": d_fast, "other_category": d_other, "random_same_size": d_rand}) \
                 .groupby("type").mean().round(3)
print("Mean fractional drop in anomaly score per attack type:\n", per_type_tbl, "\n")
per_type_tbl.to_csv(os.path.join(args.out_dir, "faithfulness_category_by_type.csv"))

# ---------------------------------------------------------------- SHAP at category level
if args.n_shap > 0:
    import shap
    bg = X_train[rng.choice(len(X_train), args.shap_background, replace=False)].astype("float32")
    f = lambda Z: np.mean((Z - recon(Z)) ** 2, axis=1)
    ex = shap.KernelExplainer(f, bg)
    idx = rng.choice(len(sel), min(args.n_shap, len(sel)), replace=False)
    top_shap = []
    for i in idx:
        sv = np.asarray(ex.shap_values(X_sel[i][None], nsamples=args.shap_nsamples, silent=True)).reshape(-1)
        top_shap.append(int(np.argmax([sv[members[c]].sum() for c in cat_names])))
    Xs = X_sel[idx]
    s0s = s0[idx]
    ds = (s0s - score(reset(Xs, [members[cat_names[t]] for t in top_shap]))) / s0s
    res.update({"shap_subset_n": int(len(idx)),
                "subset_mean_drop_shap_category": float(ds.mean()),
                "subset_mean_drop_fast_category": float(d_fast[idx].mean()),
                "subset_mean_drop_random_other_category": float(d_other[idx].mean()),
                "shap_and_fast_blame_same_category_rate": float(np.mean(np.array(top_shap) == top_fast[idx]))})

json.dump(res, open(os.path.join(args.out_dir, "faithfulness_category.json"), "w"), indent=2)
print(json.dumps(res, indent=2))

labels = ["Fast: blamed\ncategory", "Random other\ncategory", "Random features\n(same size)"]
vals = [d_fast.mean(), d_other.mean(), d_rand.mean()]
plt.figure(figsize=(5.5, 4))
plt.bar(labels, vals, color=["#4f81bd", "#999999", "#bbbbbb"])
plt.axhline(0, color="k", lw=0.8)
plt.ylabel("Mean fractional drop in anomaly score")
plt.title("Resetting the blamed category to normal values")
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "fig_faithfulness_category.png"), dpi=200); plt.close()
print("\nSaved to", args.out_dir)
