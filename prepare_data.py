"""
STEP 1: Prepare the CICIDS2017 data.

What this script does (in plain words):
  1. Reads the CSV files you extracted.
  2. Keeps only the traffic types we need: BENIGN (normal), DoS attacks, PortScan.
  3. Cleans the data (removes broken values and duplicate rows).
  4. Splits it:  normal traffic -> train / validation / test
                 attack traffic -> test only  (the autoencoder never trains on attacks)
  5. Scales every feature to a similar range (needed for neural networks).
  6. Saves everything to data/processed/ so we don't have to repeat this.

Run:
    python 01_prepare_data.py --data_dir data/raw
"""
import argparse
import glob
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", default="data/raw", help="folder containing the CICIDS2017 CSV files")
parser.add_argument("--out_dir", default="data/processed")
parser.add_argument("--max_benign", type=int, default=300_000,
                    help="max number of normal rows to keep (keeps memory low)")
parser.add_argument("--max_per_attack", type=int, default=20_000,
                    help="max rows kept for each attack type")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

rng = np.random.RandomState(args.seed)
os.makedirs(args.out_dir, exist_ok=True)

# Which labels do we keep? Anything starting with "DoS" or equal to "PortScan", plus BENIGN.
def keep_label(label: str) -> bool:
    l = label.strip().lower()
    return l == "benign" or l.startswith("dos") or l == "portscan"

# ---------------------------------------------------------------- 1. load
files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.csv"), recursive=True))
if not files:
    raise SystemExit(f"No CSV files found in {args.data_dir}")

parts = []
for f in files:
    print(f"Reading {os.path.basename(f)} ...")
    df = pd.read_csv(f, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.strip()          # CICIDS2017 column names have stray spaces
    if "Label" not in df.columns:
        print("   (no 'Label' column, skipping)")
        continue
    df = df[df["Label"].astype(str).map(keep_label)]   # keep only the rows we need, right away
    df = df.loc[:, ~df.columns.duplicated()]            # some versions repeat a column
    parts.append(df)

data = pd.concat(parts, ignore_index=True)
del parts
print("\nRows per label BEFORE cleaning:\n", data["Label"].value_counts(), "\n")

# ---------------------------------------------------------------- 2. clean
# Drop columns that identify a specific flow rather than describe its behaviour (only in some versions)
id_cols = [c for c in ["Flow ID", "Source IP", "Source Port", "Destination IP",
                       "Destination Port", "Timestamp", "Protocol"] if c in data.columns]
labels = data["Label"].astype(str).str.strip()
features = data.drop(columns=["Label"] + id_cols).apply(pd.to_numeric, errors="coerce")
features = features.replace([np.inf, -np.inf], np.nan)

before = len(features)
mask = features.notna().all(axis=1)
features, labels = features[mask], labels[mask]
dup = features.duplicated()
features, labels = features[~dup], labels[~dup]
print(f"Cleaning removed {before - len(features):,} rows (NaN/inf/duplicates). Remaining: {len(features):,}")

# ---------------------------------------------------------------- 3. subsample + split
is_benign = (labels.str.lower() == "benign").values
X_benign = features[is_benign].astype("float32")
X_attack = features[~is_benign].astype("float32")
y_attack_type = labels[~is_benign].values

if len(X_benign) > args.max_benign:
    X_benign = X_benign.sample(args.max_benign, random_state=args.seed)

# cap each attack type
keep_idx = []
for t in np.unique(y_attack_type):
    idx = np.where(y_attack_type == t)[0]
    if len(idx) > args.max_per_attack:
        idx = rng.choice(idx, args.max_per_attack, replace=False)
    keep_idx.extend(idx)
keep_idx = np.array(sorted(keep_idx))
X_attack, y_attack_type = X_attack.iloc[keep_idx], y_attack_type[keep_idx]

X_benign = X_benign.sample(frac=1.0, random_state=args.seed)       # shuffle
n = len(X_benign)
n_train, n_val = int(0.70 * n), int(0.15 * n)
benign_train = X_benign.iloc[:n_train]
benign_val = X_benign.iloc[n_train:n_train + n_val]
benign_test = X_benign.iloc[n_train + n_val:]

# remove columns that never change in normal traffic (they carry no information)
nonconstant = benign_train.columns[benign_train.std() > 0]
benign_train, benign_val, benign_test, X_attack = [d[nonconstant] for d in
                                                   (benign_train, benign_val, benign_test, X_attack)]
print(f"Features kept: {len(nonconstant)}")

# ---------------------------------------------------------------- 4. scale
# IMPORTANT: the scaler is fitted on normal TRAINING data only (no peeking at test data).
scaler = MinMaxScaler().fit(benign_train.values)
X_train = scaler.transform(benign_train.values).astype("float32")
X_val = scaler.transform(benign_val.values).astype("float32")
X_test_benign = scaler.transform(benign_test.values).astype("float32")
X_test_attack = scaler.transform(X_attack.values).astype("float32")

# test set = unseen normal rows + all attack rows
X_test = np.vstack([X_test_benign, X_test_attack])
y_test = np.concatenate([np.zeros(len(X_test_benign)), np.ones(len(X_test_attack))]).astype("int8")  # 0 normal, 1 attack
test_type = np.concatenate([np.array(["BENIGN"] * len(X_test_benign)), y_attack_type])

# ---------------------------------------------------------------- 5. save
np.savez_compressed(os.path.join(args.out_dir, "dataset.npz"),
                    X_train=X_train, X_val=X_val, X_test=X_test, y_test=y_test, test_type=test_type)
joblib.dump(scaler, os.path.join(args.out_dir, "scaler.joblib"))
pd.Series(list(nonconstant)).to_csv(os.path.join(args.out_dir, "feature_names.csv"), index=False, header=False)

print("\nSaved to", args.out_dir)
print(f"  train (normal only): {X_train.shape}")
print(f"  validation (normal): {X_val.shape}")
print(f"  test: {X_test.shape}  -> normal {int((y_test == 0).sum()):,}, attacks {int((y_test == 1).sum()):,}")
print("  test rows per type:\n", pd.Series(test_type).value_counts().to_string())
