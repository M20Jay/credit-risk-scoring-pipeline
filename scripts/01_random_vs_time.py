"""
Step 1 of the credit-risk rigour pass: how much does a random split flatter the model?

Uses the repo's own preprocessing and feature code, and the model settings in
configs/model.yaml, so the model design is the same as the original.

Run from the repo root:   python3 scripts/01_random_vs_time.py

It only reads the data and prints results. It writes no files.
It never scores loans issued in 2014 or 2015 (those are kept for later steps).
"""
import sys
import warnings

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.data.preprocessing import load_config, preprocess
from src.features.feature_engineering import build_features, get_feature_columns

try:
    from imblearn.over_sampling import ADASYN
except ImportError:
    ADASYN = None

TRAIN_LAST_YEAR = 2012   # train on 2007-2012
VALID_YEAR = 2013        # score on 2013 only
N_BOOT = 200


def fit_predict(X_tr, y_tr, X_te, config, use_adasyn):
    """Same steps as src/models/train.py: median-impute, optional ADASYN, XGBoost."""
    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_te_i = imp.transform(X_te)
    if use_adasyn:
        X_tr_i, y_tr = ADASYN(random_state=42).fit_resample(X_tr_i, y_tr)
    model = xgb.XGBClassifier(**config["model"]["params"])
    model.fit(X_tr_i, y_tr)
    return model.predict_proba(X_te_i)[:, 1]


def auc_range(y, p, n=N_BOOT, seed=0):
    """95% range of ROC-AUC from bootstrap resamples of the test loans."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def report(name, y, p):
    lo, hi = auc_range(y, p)
    return {
        "arm": name,
        "loans": len(y),
        "default_rate": float(np.mean(y)),
        "roc_auc": roc_auc_score(y, p),
        "lo": lo,
        "hi": hi,
        "pr_auc": average_precision_score(y, p),
    }


def main():
    config = load_config()
    df = build_features(preprocess(config), config)
    features = get_feature_columns(df, config)
    target = config["features"]["target"]
    year = df["issue_d"].dt.year

    arms = [False] + ([True] if ADASYN is not None else [])
    if ADASYN is None:
        print("NOTE: imbalanced-learn is not installed, so the ADASYN rows are skipped.")

    rows = []

    # A) The original method: random 60/20/20 split, scored on the random test part.
    X, y = df[features], df[target]
    X_tmp, X_te, y_tmp, y_te = train_test_split(
        X, y,
        test_size=config["training"]["test_size"],
        random_state=config["training"]["random_state"],
        stratify=y,
    )
    X_tr, _X_va, y_tr, _y_va = train_test_split(
        X_tmp, y_tmp,
        test_size=config["training"]["val_size"],
        random_state=config["training"]["random_state"],
        stratify=y_tmp,
    )
    for ad in arms:
        p = fit_predict(X_tr, y_tr, X_te, config, ad)
        rows.append(report(f"random split, {'with' if ad else 'no'} ADASYN", y_te, p))

    # B) By time: train 2007-2012, score 2013.
    tr = year <= TRAIN_LAST_YEAR
    te = year == VALID_YEAR
    for ad in arms:
        p = fit_predict(df.loc[tr, features], df.loc[tr, target],
                        df.loc[te, features], config, ad)
        rows.append(report(f"time split (2007-{TRAIN_LAST_YEAR} -> {VALID_YEAR}), "
                           f"{'with' if ad else 'no'} ADASYN", df.loc[te, target], p))

    print()
    print(f"Training loans for the time split: {int(tr.sum()):,}   "
          f"scored loans ({VALID_YEAR}): {int(te.sum()):,}")
    print()
    print(f"{'arm':<52}{'loans':>8}{'default%':>10}{'ROC-AUC':>9}{'95% range':>17}{'PR-AUC':>8}")
    for r in rows:
        rng_txt = f"{r['lo']:.3f}-{r['hi']:.3f}"
        print(f"{r['arm']:<52}{r['loans']:>8,}{r['default_rate']*100:>9.1f}%"
              f"{r['roc_auc']:>9.3f}{rng_txt:>17}{r['pr_auc']:>8.3f}")
    print()
    print("PR-AUC of a model that guesses at random = the default% in that row.")


if __name__ == "__main__":
    main()
