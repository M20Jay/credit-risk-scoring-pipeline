"""
Step 2 of the credit-risk rigour pass: calibration, threshold, and 2013 by quarter.

  Train            : loans issued 2007-2011
  Calibrate + pick the threshold : loans issued 2012
  Monitor          : each quarter of 2013, scored with the 2012 rules (nothing re-tuned)

Same model settings as configs/model.yaml, no ADASYN (step 1 showed no benefit).
The threshold rule is the original one: the highest threshold that still catches
`target_recall` of the defaulters (0.65 in the config), chosen on 2012 only.

Run from the repo root:   python3 scripts/02_calibrate_and_monitor.py

It only reads the data and prints results. It writes no files.
It never scores loans issued in 2014 or 2015 (the sealed test and the immature loans).
"""
import sys
import warnings

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_recall_curve, roc_auc_score

from src.data.preprocessing import load_config, preprocess
from src.features.feature_engineering import build_features, get_feature_columns

TRAIN_LAST_YEAR = 2011
CAL_YEAR = 2012
MONITOR_YEAR = 2013
N_BOOT = 200


# ---- three ways to turn raw model scores into probabilities ------------------
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Raw:
    name = "raw (no calibration)"

    def fit(self, p, y):
        return self

    def predict(self, p):
        return p


class Platt:
    name = "Platt (sigmoid)"

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000)
        self.lr.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    name = "isotonic"

    def fit(self, p, y):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        return self

    def predict(self, p):
        return self.iso.predict(p)


# ---- helpers -----------------------------------------------------------------
def pick_threshold(y, s, target_recall):
    """Highest threshold that still reaches the target recall."""
    _prec, rec, thr = precision_recall_curve(y, s)
    ok = np.where(rec[:-1] >= target_recall)[0]
    return float(thr[ok[-1]])


def at_threshold(y, s, t):
    flag = s >= t
    caught = int((flag & (y == 1)).sum())
    return {
        "flag_rate": float(flag.mean()),
        "recall": caught / max(int((y == 1).sum()), 1),
        "precision": caught / max(int(flag.sum()), 1),
    }


def auc_range(y, p, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    config = load_config()
    target_recall = config["training"]["target_recall"]
    df = build_features(preprocess(config), config)
    features = get_feature_columns(df, config)
    y_all = df[config["features"]["target"]].values
    year = df["issue_d"].dt.year.values
    month = df["issue_d"].dt.month.values
    quarter = df["issue_d"].dt.quarter.values

    tr = year <= TRAIN_LAST_YEAR
    cal = year == CAL_YEAR
    mon = year == MONITOR_YEAR

    imp = SimpleImputer(strategy="median").fit(df.loc[tr, features])
    model = xgb.XGBClassifier(**config["model"]["params"])
    model.fit(imp.transform(df.loc[tr, features]), y_all[tr])

    def raw_scores(mask):
        return model.predict_proba(imp.transform(df.loc[mask, features]))[:, 1]

    # ---- 1) which calibration method? fit on Jan-Jun 2012, judge on Jul-Dec 2012 ----
    p_cal, y_cal = raw_scores(cal), y_all[cal]
    first_half = month[cal] <= 6
    print()
    print(f"Training loans (2007-{TRAIN_LAST_YEAR}): {int(tr.sum()):,}   "
          f"calibration year ({CAL_YEAR}): {int(cal.sum()):,}   "
          f"monitoring year ({MONITOR_YEAR}): {int(mon.sum()):,}")
    print()
    print("CALIBRATION CHOICE (fit on Jan-Jun 2012, judged on Jul-Dec 2012)")
    print(f"actual default rate in Jul-Dec 2012: {y_cal[~first_half].mean()*100:.1f}%")
    print(f"{'method':<24}{'mean predicted':>16}{'Brier (lower=better)':>24}")
    results = {}
    for c in (Raw(), Platt(), Isotonic()):
        pred = c.fit(p_cal[first_half], y_cal[first_half]).predict(p_cal[~first_half])
        results[c.name] = (brier_score_loss(y_cal[~first_half], pred), type(c))
        print(f"{c.name:<24}{pred.mean()*100:>15.1f}%{results[c.name][0]:>24.5f}")
    best_name = min(results, key=lambda k: results[k][0])
    chosen = results[best_name][1]().fit(p_cal, y_cal)
    print(f"-> chosen: {best_name} (lowest Brier), then refit on all of {CAL_YEAR}")

    # ---- 2) threshold from the calibrated 2012 scores ----------------------------
    s_cal = chosen.predict(p_cal)
    thr = pick_threshold(y_cal, s_cal, target_recall)
    m = at_threshold(y_cal, s_cal, thr)
    print()
    print(f"THRESHOLD (target recall {target_recall:.2f}, chosen on {CAL_YEAR}): {thr:.3f}")
    print(f"on {CAL_YEAR} itself: flags {m['flag_rate']*100:.1f}% of loans, "
          f"recall {m['recall']*100:.1f}%, precision {m['precision']*100:.1f}%  (in-sample)")

    # ---- 3) each quarter of 2013, nothing re-tuned --------------------------------
    print()
    print(f"{MONITOR_YEAR} BY QUARTER, scored with the {CAL_YEAR} calibration and threshold")
    hdr = (f"{'block':<10}{'loans':>8}{'actual%':>9}{'pred%':>8}{'ROC-AUC':>9}"
           f"{'95% range':>14}{'flagged%':>10}{'recall%':>9}{'precis%':>9}")
    print(hdr)
    blocks = [(f"{MONITOR_YEAR}Q{q}", mon & (quarter == q)) for q in (1, 2, 3, 4)]
    blocks.append((f"{MONITOR_YEAR} all", mon))
    for name, mask in blocks:
        y = y_all[mask]
        s = chosen.predict(raw_scores(mask))
        lo, hi = auc_range(y, s)
        mm = at_threshold(y, s, thr)
        print(f"{name:<10}{len(y):>8,}{y.mean()*100:>9.1f}{s.mean()*100:>8.1f}"
              f"{roc_auc_score(y, s):>9.3f}{f'{lo:.3f}-{hi:.3f}':>14}"
              f"{mm['flag_rate']*100:>10.1f}{mm['recall']*100:>9.1f}{mm['precision']*100:>9.1f}")
    print()
    print("actual% = real default rate.  pred% = average predicted probability.")
    print("If pred% is well below actual%, the model under-predicts risk in that block.")


if __name__ == "__main__":
    main()
