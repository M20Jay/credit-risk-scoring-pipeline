"""
Step 3 of the credit-risk rigour pass:
  A) does the change in loan length (36 vs 60 months) explain the under-prediction?
  B) the retrain / recalibrate rule, applied to each quarter of 2013
  C) does recalibrating on recent loans fix the gap?

  Train 2007-2011, calibrate (Platt) on 2012, monitor 2013. Same model settings as
  configs/model.yaml, no ADASYN. Nothing is tuned on 2013 except the "what if" in A.

Run from the repo root:   python3 scripts/03_term_gap_and_rule.py

It only reads the data and prints results. It writes no files.
It never scores loans issued in 2014 or 2015.
"""
import sys
import warnings

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

from src.data.preprocessing import load_config, preprocess
from src.evaluation.rigour import (Platt, auc_range, block_flags, calibration_gap,
                                   first_trigger)
from src.features.feature_engineering import build_features, get_feature_columns

TRAIN_LAST_YEAR = 2011
CAL_YEAR = 2012
MONITOR_YEAR = 2013
# The rules, written down before the sealed 2014 test is touched:
MIN_DEFAULTS = 100     # a block needs at least this many defaulters to be judged
RECAL_GAP = 0.01       # recalibrate if actual minus predicted is more than 1 point ...
AUC_FLOOR = 0.65       # retrain if even the upper 95% bound of AUC is below this
CONSECUTIVE = 2        # ... in this many evaluated blocks in a row


def build_pipeline(df, features, y_all, tr, cal, config):
    """Train on `tr`, fit a Platt calibrator on `cal`. Returns raw(mask) and the calibrator."""
    imp = SimpleImputer(strategy="median").fit(df.loc[tr, features])
    model = xgb.XGBClassifier(**config["model"]["params"])
    model.fit(imp.transform(df.loc[tr, features]), y_all[tr])

    def raw(mask):
        return model.predict_proba(imp.transform(df.loc[mask, features]))[:, 1]

    return raw, Platt().fit(raw(cal), y_all[cal])


def line(name, y, s):
    gap, _lo, _hi = calibration_gap(y, s)
    lo, hi = auc_range(y, s)
    return (f"{name:<28}{len(y):>8,}{y.mean()*100:>9.1f}{s.mean()*100:>8.1f}"
            f"{gap*100:>+8.1f}{roc_auc_score(y, s):>9.3f}{f'{lo:.3f}-{hi:.3f}':>14}")


HDR = (f"{'':<28}{'loans':>8}{'actual%':>9}{'pred%':>8}{'gap':>8}{'ROC-AUC':>9}"
       f"{'95% range':>14}")


def main():
    config = load_config()
    df = build_features(preprocess(config), config)
    features = get_feature_columns(df, config)
    y_all = df[config["features"]["target"]].values
    year = df["issue_d"].dt.year.values
    quarter = df["issue_d"].dt.quarter.values
    is60 = df["term"].astype(str).str.strip().str.startswith("60").values
    df["term_60"] = is60.astype(int)

    tr, cal, mon = year <= TRAIN_LAST_YEAR, year == CAL_YEAR, year == MONITOR_YEAR

    # ---------------------------------------------------------------- A) loan length
    print()
    print("A) LOAN LENGTH")
    print("share of loans that are 60-month, and their default rate:")
    for y_ in (2011, 2012, 2013):
        m = year == y_
        print(f"   {y_}: 60-month share {is60[m].mean()*100:5.1f}%   "
              f"default rate: 36-month {y_all[m & ~is60].mean()*100:5.1f}%, "
              f"60-month {y_all[m & is60].mean()*100:5.1f}%")

    raw_a, cal_a = build_pipeline(df, features, y_all, tr, cal, config)
    print()
    print("Current model (term is NOT a feature), scored on 2013:")
    print(HDR)
    s_mon = cal_a.predict(raw_a(mon))
    t60 = is60[mon]
    print(line("2013, all loans", y_all[mon], s_mon))
    print(line("2013, 36-month loans", y_all[mon][~t60], s_mon[~t60]))
    print(line("2013, 60-month loans", y_all[mon][t60], s_mon[t60]))

    feats_b = features + ["term_60"]
    raw_b, cal_b = build_pipeline(df, feats_b, y_all, tr, cal, config)
    s_b = cal_b.predict(raw_b(mon))
    print()
    print('"What if" the model also knew the loan length (a diagnostic, not a decision):')
    print(HDR)
    print(line("2013, all loans", y_all[mon], s_b))
    print(line("2013, 36-month loans", y_all[mon][~t60], s_b[~t60]))
    print(line("2013, 60-month loans", y_all[mon][t60], s_b[t60]))
    print("gap = actual minus predicted, in points. Positive = the model under-predicts risk.")

    # ------------------------------------------------------------------- B) the rule
    print()
    print("B) THE RULE, applied to each quarter of 2013 (current model)")
    print(f"recalibrate if |gap| > {RECAL_GAP*100:.0f} point and its 95% range excludes zero;")
    print(f"retrain if the upper 95% AUC bound < {AUC_FLOOR}; judged only with >= {MIN_DEFAULTS} "
          f"defaulters; needs {CONSECUTIVE} blocks in a row.")
    print(f"{'block':<10}{'loans':>8}{'defaults':>9}{'gap (95% range)':>24}{'AUC upper':>11}"
          f"{'recalibrate?':>14}{'retrain?':>10}")
    recal_flags, retrain_flags = [], []
    quarters = (1, 2, 3, 4)
    for q in quarters:
        m = mon & (quarter == q)
        y, s = y_all[m], cal_a.predict(raw_a(m))
        gap, glo, ghi = calibration_gap(y, s)
        _lo, auc_hi = auc_range(y, s)
        blk = {"n_defaults": int(y.sum()), "gap_lo": glo, "gap_hi": ghi, "auc_hi": auc_hi}
        ev, recal, retrain = block_flags(blk, MIN_DEFAULTS, RECAL_GAP, AUC_FLOOR)
        recal_flags.append((ev, recal))
        retrain_flags.append((ev, retrain))
        gap_txt = f"{gap*100:+.1f} ({glo*100:+.1f} to {ghi*100:+.1f})"
        print(f"{MONITOR_YEAR}Q{q:<5}{len(y):>8,}{int(y.sum()):>9,}{gap_txt:>24}{auc_hi:>11.3f}"
              f"{('yes' if recal else 'no'):>14}{('yes' if retrain else 'no'):>10}")
    t_recal = first_trigger(recal_flags, CONSECUTIVE)
    t_retrain = first_trigger(retrain_flags, CONSECUTIVE)
    when_recal = f"after {MONITOR_YEAR}Q{quarters[t_recal]}" if t_recal is not None else "never"
    when_retrain = (f"after {MONITOR_YEAR}Q{quarters[t_retrain]}"
                    if t_retrain is not None else "never")
    print(f"-> recalibrate rule triggers: {when_recal}")
    print(f"-> retrain rule triggers:     {when_retrain}")

    # --------------------------------------------------------- C) does recalibrating help?
    print()
    print("C) RECALIBRATE on Q1+Q2 2013 loans, then check Q3 and Q4 (same model, new calibrator)")
    print("   Caveat: in real life the outcomes of the newest loans arrive months late, so this")
    print("   is the best case for how quickly a recalibration could be done.")
    fit_m = mon & (quarter <= 2)
    new_cal = Platt().fit(raw_a(fit_m), y_all[fit_m])
    print(HDR)
    for q in (3, 4):
        m = mon & (quarter == q)
        r = raw_a(m)
        print(line(f"2013Q{q}, 2012 calibrator", y_all[m], cal_a.predict(r)))
        print(line(f"2013Q{q}, recalibrated", y_all[m], new_cal.predict(r)))


if __name__ == "__main__":
    main()
