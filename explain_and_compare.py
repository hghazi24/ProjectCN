"""
STEP 4: The explanation part of the project.

Compares two ways of explaining WHY the autoencoder flagged a connection:

  (A) SHAP (existing approach): slow, gives ~70 numbers per connection.
  (B) FAST explainer (our proposal): reuse the autoencoder's own per-feature rebuild error,
      group the features into 4 categories, and print a short readable sentence.

It measures:
  1. Time per explanation (SHAP vs fast)
  2. Explanation quality ("faithfulness"): if we reset the top-ranked features to normal values,
     does the anomaly score really drop?  Compared with resetting random features.
  3. Which category is blamed for each attack type (does it make sense?)
  4. A table of sample readable alerts

Run:
    python 04_explain_and_compare.py
Useful options:
    --n_shap 20   (fewer SHAP explanations = faster; SHAP is slow)
"""
import argparse, json, os, time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from tensorflow import keras

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/processed/dataset.npz")
parser.add_argument("--model", default="results/autoencoder.keras")
parser.add_argument("--features", default="data/processed/feature_names.csv")
parser.add_argument("--metrics", default="results/autoencoder_metrics.json")
parser.add_argument("--out_dir", default="results")
parser.add_argument("--n_fast", type=int, default=1000, help="flagged attack connections to explain with the fast method")
parser.add_argument("--n_shap", type=int, default=30, help="connections to explain with SHAP (slow!)")
parser.add_argument("--shap_background", type=int, default=50)
parser.add_argument("--shap_nsamples", type=int, default=200)
parser.add_argument("--k", type=int, default=5, help="number of top features reset in the faithfulness test")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()
rng = np.random.RandomState(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

# --------------------------------------------------------------------- feature categories
# First matching rule wins. Names are matched in lower case.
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

# --------------------------------------------------------------------- load
d = np.load(args.data, allow_pickle=True)
X_train, X_test, y_test, test_type = d["X_train"], d["X_test"], d["y_test"], d["test_type"]
names = pd.read_csv(args.features, header=None)[0].astype(str).tolist()
model = keras.models.load_model(args.model)
threshold = json.load(open(args.metrics))["threshold"]

cats = [categorize(n) for n in names]
cat_names = [c for c in ["packet size", "timing", "TCP flags", "traffic volume", "other"] if c in cats]
cat_matrix = np.array([[1.0 if c == cn else 0.0 for c in cats] for cn in cat_names]).T   # features x categories
print("Features per category:", {cn: int(cat_matrix[:, i].sum()) for i, cn in enumerate(cat_names)})
if "other" in cat_names:
    print("  Uncategorised features:", [n for n, c in zip(names, cats) if c == "other"])

def recon(X):
    return model(np.asarray(X, dtype="float32"), training=False).numpy()

def score(X):                       # anomaly score = mean squared rebuild error
    return np.mean((X - recon(X)) ** 2, axis=1)

# --------------------------------------------------------------------- pick flagged attack connections
err_all = np.concatenate([score(X_test[i:i + 20000]) for i in range(0, len(X_test), 20000)])
flagged = np.where((y_test == 1) & (err_all > threshold))[0]
print(f"Flagged attack connections available: {len(flagged):,}")
types = np.unique(test_type[flagged])
per_type = max(1, args.n_fast // len(types))
sel = np.concatenate([rng.choice(flagged[test_type[flagged] == t],
                                 min(per_type, int((test_type[flagged] == t).sum())), replace=False) for t in types])
X_sel, type_sel = X_test[sel].astype("float32"), test_type[sel]
print(f"Explaining {len(sel):,} flagged connections with the fast method\n")

# --------------------------------------------------------------------- (B) fast explainer
def fast_explain(x):
    """Explain ONE connection: per-feature rebuild error -> category totals -> sentence."""
    e = (x - recon(x[None])[0]) ** 2
    totals = e @ cat_matrix
    share = totals / totals.sum()
    order = np.argsort(-share)
    text = f"Flagged mainly because of unusual {cat_names[order[0]]}"
    if len(order) > 1 and share[order[1]] >= 0.6 * share[order[0]] and share[order[1]] >= 0.15:
        text += f" and {cat_names[order[1]]}"
    return e, share, text

n_time = min(300, len(X_sel))
t0 = time.perf_counter()
for x in X_sel[:n_time]:
    fast_explain(x)
fast_time_one = (time.perf_counter() - t0) / n_time          # seconds per alert, one at a time

t0 = time.perf_counter()                                      # all at once (batch)
E_all = (X_sel - recon(X_sel)) ** 2
S_all = (E_all @ cat_matrix); S_all = S_all / S_all.sum(1, keepdims=True)
fast_time_batch = (time.perf_counter() - t0) / len(X_sel)

# --------------------------------------------------------------------- (A) SHAP baseline
background = X_train[rng.choice(len(X_train), args.shap_background, replace=False)].astype("float32")
f = lambda Z: np.mean((Z - recon(Z)) ** 2, axis=1)            # SHAP explains the anomaly score
explainer = shap.KernelExplainer(f, background)
shap_idx = rng.choice(len(sel), min(args.n_shap, len(sel)), replace=False)
shap_vals, shap_times = [], []
print(f"Running SHAP on {len(shap_idx)} connections (this is the slow part)...")
for j, i in enumerate(shap_idx):
    t0 = time.perf_counter()
    sv = explainer.shap_values(X_sel[i][None], nsamples=args.shap_nsamples, silent=True)
    shap_times.append(time.perf_counter() - t0)
    shap_vals.append(np.asarray(sv).reshape(-1))
    if (j + 1) % 5 == 0:
        print(f"  {j + 1}/{len(shap_idx)} done, mean {np.mean(shap_times):.2f}s each")
shap_vals = np.array(shap_vals)
shap_time = float(np.mean(shap_times))

# --------------------------------------------------------------------- faithfulness test
normal_ref = np.median(X_train, axis=0).astype("float32")     # a typical normal connection
def drop_after_reset(X, feature_sets):
    """Reset the chosen features to normal values; return fraction by which the anomaly score falls."""
    X2 = X.copy()
    for r, fs in enumerate(feature_sets):
        X2[r, fs] = normal_ref[fs]
    s0, s1 = score(X), score(X2)
    return (s0 - s1) / s0

k = args.k
topk_fast_all = np.argsort(-E_all, axis=1)[:, :k]
drop_fast_all = drop_after_reset(X_sel, topk_fast_all)
drop_rand_all = np.mean([drop_after_reset(X_sel, [rng.choice(len(names), k, replace=False) for _ in range(len(X_sel))])
                         for _ in range(5)], axis=0)
# same subset as SHAP, for a like-for-like comparison
Xs = X_sel[shap_idx]
drop_fast_sub = drop_after_reset(Xs, np.argsort(-E_all[shap_idx], axis=1)[:, :k])
drop_shap_sub = drop_after_reset(Xs, np.argsort(-shap_vals, axis=1)[:, :k])
drop_rand_sub = drop_rand_all[shap_idx]

# --------------------------------------------------------------------- category vs attack type
top_cat = np.array(cat_names)[S_all.argmax(1)]
xt = pd.crosstab(type_sel, top_cat, normalize="index").round(3)
print("\nWhich category is blamed most, per traffic type (rows sum to 1):\n", xt)
xt.to_csv(os.path.join(args.out_dir, "category_by_attack_type.csv"))

# --------------------------------------------------------------------- sample alerts
rows = []
for i in rng.choice(len(X_sel), min(15, len(X_sel)), replace=False):
    _, share, text = fast_explain(X_sel[i])
    top3 = [names[j] for j in np.argsort(-E_all[i])[:3]]
    rows.append({"true_type": type_sel[i], "alert": text, "top_3_features": "; ".join(top3),
                 **{f"share_{cn}": round(float(share[c]), 2) for c, cn in enumerate(cat_names)}})
alerts = pd.DataFrame(rows).sort_values("true_type")
alerts.to_csv(os.path.join(args.out_dir, "sample_alerts.csv"), index=False)
print("\nSample alerts:\n", alerts[["true_type", "alert"]].to_string(index=False))

# --------------------------------------------------------------------- summary
res = {
    "seconds_per_explanation": {"SHAP (KernelExplainer)": shap_time,
                                "Fast, one at a time": fast_time_one,
                                "Fast, batched": fast_time_batch},
    "speedup_vs_shap_one_at_a_time": shap_time / fast_time_one,
    "faithfulness_mean_score_drop_after_resetting_top_k": {
        "k": k,
        "fast_top_k_all_connections": float(np.mean(drop_fast_all)),
        "random_k_all_connections": float(np.mean(drop_rand_all)),
        "same_subset_n": int(len(shap_idx)),
        "fast_top_k_subset": float(np.mean(drop_fast_sub)),
        "shap_top_k_subset": float(np.mean(drop_shap_sub)),
        "random_k_subset": float(np.mean(drop_rand_sub)),
    },
    "n_fast_explained": int(len(X_sel)), "n_shap_explained": int(len(shap_idx)),
    "shap_settings": {"background": args.shap_background, "nsamples": args.shap_nsamples},
}
json.dump(res, open(os.path.join(args.out_dir, "explanation_comparison.json"), "w"), indent=2)
print("\n" + json.dumps(res, indent=2))

# --------------------------------------------------------------------- figures
plt.figure(figsize=(5, 4))
labels = ["SHAP", "Fast (ours)"]; vals = [shap_time, fast_time_one]
b = plt.bar(labels, vals, color=["#c0504d", "#4f81bd"]); plt.yscale("log")
for r, v in zip(b, vals):
    plt.text(r.get_x() + r.get_width() / 2, v, f"{v:.4f}s", ha="center", va="bottom")
plt.ylabel("Seconds per explanation (log scale)"); plt.title("Time to explain one alert")
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "fig_explanation_time.png"), dpi=200); plt.close()

plt.figure(figsize=(6, 4))
labels = [f"Fast top-{k}", f"SHAP top-{k}", f"Random {k}"]
vals = [np.mean(drop_fast_sub), np.mean(drop_shap_sub), np.mean(drop_rand_sub)]
plt.bar(labels, vals, color=["#4f81bd", "#c0504d", "#999999"])
plt.ylabel("Mean fractional drop in anomaly score"); plt.title(f"Faithfulness: reset {k} features to normal")
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "fig_faithfulness.png"), dpi=200); plt.close()

xt.plot(kind="bar", stacked=True, figsize=(7, 4)); plt.ylabel("Fraction of alerts")
plt.title("Most-blamed feature category per traffic type"); plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "fig_category_by_type.png"), dpi=200); plt.close()
print("\nSaved results and figures to", args.out_dir)
