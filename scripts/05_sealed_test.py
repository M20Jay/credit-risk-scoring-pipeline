"""
Step 5 of the credit-risk rigour pass: the SEALED TEST. Run it once.

Everything below was frozen before any 2014 loan was scored:

  model        XGBoost with the settings in configs/model.yaml, no ADASYN,
               trained on loans issued 2007-2012
  calibration  Platt (sigmoid), fitted on loans issued 2013
  thresholds   chosen on 2013 only:
                 break-even  = G / (G + L)   <- the headline rule
                               (G = average gain on a repaid loan, L = average loss
                                on a defaulted loan, both from 2013)
                 catch 65%   = the original rule, for comparison
  scored once  loans issued in 2014 (the sealed test)
  shown apart  loans issued in 2015: their outcomes are incomplete ("immature")
  also         the monitoring rule from step 3 applied to each 2014 quarter, and an
               approval-rate check by state

A loan is DECLINED when its predicted default probability >= the threshold.
Profit per loan = cash that came back minus cash lent (total_pymnt - funded_amnt); it
ignores funding and servicing costs and payment timing.

Run from the repo root:   python3 scripts/05_sealed_test.py

It saves its result to reports/step5_sealed_test.txt and refuses to run again once that
file exists, so the sealed test cannot be scored twice by accident.
"""
import os
import sys
import warnings

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

OUT_PATH = "reports/step5_sealed_test.txt"
if os.path.exists(OUT_PATH):
    print(f"The sealed test was already scored: see {OUT_PATH}.")
    print("It is not run a second time. Delete the file only on purpose, and say why.")
    sys.exit(0)

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.data.preprocessing import load_config, preprocess
from src.evaluation.economics import (break_even, gain_range, policy_summary,
                                      realized_profit)
from src.evaluation.pipeline import build_pipeline
from src.evaluation.rigour import (at_threshold, auc_range, block_flags,
                                   calibration_gap, first_trigger, pick_threshold)
from src.features.feature_engineering import build_features, get_feature_columns

TRAIN_LAST_YEAR = 2012
CAL_YEAR = 2013
SEALED_YEAR = 2014
IMMATURE_YEAR = 2015
# monitoring rule from step 3:
MIN_DEFAULTS, RECAL_GAP, AUC_FLOOR, CONSECUTIVE = 100, 0.01, 0.65, 2
MIN_STATE_LOANS = 1000

LINES = []


def out(text=""):
    print(text)
    LINES.append(text)


def block_summary(label, y, s):
    gap, glo, ghi = calibration_gap(y, s)
    lo, hi = auc_range(y, s)
    out(f"{label}: {len(y):,} loans, {int(y.sum()):,} defaults ({y.mean()*100:.1f}%)")
    out(f"  predicted default rate     {s.mean()*100:.1f}%   "
        f"gap (actual - predicted) {gap*100:+.1f} points "
        f"(95% range {glo*100:+.1f} to {ghi*100:+.1f})")
    out(f"  ROC-AUC                    {roc_auc_score(y, s):.3f}   (95% range {lo:.3f}-{hi:.3f})")
    out(f"  PR-AUC                     {average_precision_score(y, s):.3f}   "
        f"(a random guess scores {y.mean():.3f})")
    out(f"  Brier score                {brier_score_loss(y, s):.4f}   "
        f"(predicting the 2013 rate for everyone: "
        f"{brier_score_loss(y, np.full(len(y), RATE_2013)):.4f}; lower is better)")


def policy_rows(y, s, p, policies):
    base = policy_summary(p, y, s, 1.01)["total_profit"]
    out(f"{'rule':<28}{'thresh':>7}{'approved%':>10}{'default% of':>12}{'declined defaulters%':>22}"
        f"{'profit':>9}{'gain vs approve-all':>24}")
    out(f"{'':<28}{'':>7}{'':>10}{'approved':>12}{'(recall)':>22}{'($m)':>9}{'($m, 95% range)':>24}")
    for name, t in policies:
        r = policy_summary(p, y, s, t)
        m = at_threshold(y, s, t)
        lo, hi = gain_range(p, s, t)
        gain = r["total_profit"] - base
        out(f"{name:<28}{t:>7.3f}{r['approve_rate']*100:>10.1f}{r['default_rate_approved']*100:>12.1f}"
            f"{m['recall']*100:>22.1f}{r['total_profit']/1e6:>9.1f}"
            f"{f'{gain/1e6:+.1f} ({lo/1e6:+.1f} to {hi/1e6:+.1f})':>24}")


def main():
    global RATE_2013
    config = load_config()
    df = build_features(preprocess(config), config)
    features = get_feature_columns(df, config)
    y_all = df[config["features"]["target"]].values
    year = df["issue_d"].dt.year.values
    quarter = df["issue_d"].dt.quarter.values
    profit = realized_profit(df)
    usable = ~np.isnan(profit)

    tr = (year <= TRAIN_LAST_YEAR) & usable
    cal = (year == CAL_YEAR) & usable
    sealed = (year == SEALED_YEAR) & usable
    immature = (year == IMMATURE_YEAR) & usable

    # ---- 1) fit and freeze: nothing from 2014 or 2015 is used here ------------------
    raw, calib = build_pipeline(df, features, y_all, tr, cal, config)
    s_cal, y_cal, p_cal = calib.predict(raw(cal)), y_all[cal], profit[cal]
    RATE_2013 = float(y_cal.mean())
    g, loss, t_even = break_even(p_cal, y_cal)
    t_recall = pick_threshold(y_cal, s_cal, config["training"]["target_recall"])

    out("SEALED TEST - FROZEN BEFORE SCORING")
    out(f"trained on {int(tr.sum()):,} loans issued 2007-{TRAIN_LAST_YEAR}; "
        f"calibrated on {int(cal.sum()):,} loans issued {CAL_YEAR}")
    out(f"{CAL_YEAR}: a repaid loan earned ${g:,.0f} on average, a defaulted loan lost ${loss:,.0f}")
    out(f"break-even threshold = {g:,.0f} / ({g:,.0f} + {loss:,.0f}) = {t_even:.3f}   (headline rule)")
    out(f"'catch 65%' threshold from {CAL_YEAR} = {t_recall:.3f}")
    policies = [("approve everyone", 1.01),
                ("break-even (headline)", t_even),
                ("catch 65% (original rule)", t_recall)]

    # ---- 2) the sealed test: scored once --------------------------------------------
    y_s, p_s = y_all[sealed], profit[sealed]
    s_s = calib.predict(raw(sealed))
    out()
    out("=" * 100)
    out(f"SEALED TEST: loans issued in {SEALED_YEAR}")
    out("=" * 100)
    block_summary(f"{SEALED_YEAR}", y_s, s_s)
    out()
    policy_rows(y_s, s_s, p_s, policies)

    out()
    out(f"MONITORING RULE (step 3) applied to each {SEALED_YEAR} quarter")
    out(f"{'block':<10}{'loans':>8}{'defaults':>9}{'gap (95% range)':>24}{'AUC upper':>11}"
        f"{'recalibrate?':>14}{'retrain?':>10}")
    recal_flags, retrain_flags = [], []
    for q in (1, 2, 3, 4):
        m = sealed & (quarter == q)
        yq, sq = y_all[m], calib.predict(raw(m))
        gap, glo, ghi = calibration_gap(yq, sq)
        _lo, auc_hi = auc_range(yq, sq)
        ev, recal, retrain = block_flags(
            {"n_defaults": int(yq.sum()), "gap_lo": glo, "gap_hi": ghi, "auc_hi": auc_hi},
            MIN_DEFAULTS, RECAL_GAP, AUC_FLOOR)
        recal_flags.append((ev, recal))
        retrain_flags.append((ev, retrain))
        out(f"{SEALED_YEAR}Q{q:<5}{len(yq):>8,}{int(yq.sum()):>9,}"
            f"{f'{gap*100:+.1f} ({glo*100:+.1f} to {ghi*100:+.1f})':>24}{auc_hi:>11.3f}"
            f"{('yes' if recal else 'no'):>14}{('yes' if retrain else 'no'):>10}")
    tr_re, tr_rt = first_trigger(recal_flags, CONSECUTIVE), first_trigger(retrain_flags, CONSECUTIVE)
    out(f"-> recalibrate rule triggers: "
        f"{'after ' + str(SEALED_YEAR) + 'Q' + str(tr_re + 1) if tr_re is not None else 'never'}")
    out(f"-> retrain rule triggers:     "
        f"{'after ' + str(SEALED_YEAR) + 'Q' + str(tr_rt + 1) if tr_rt is not None else 'never'}")

    # ---- 3) approval rate by state (headline rule) ----------------------------------
    states = df["addr_state"].values[sealed]
    rows = []
    for st in np.unique(states):
        m = states == st
        if m.sum() < MIN_STATE_LOANS:
            continue
        gap, glo, ghi = calibration_gap(y_s[m], s_s[m])
        rows.append((st, int(m.sum()), float((s_s[m] < t_even).mean()), float(y_s[m].mean()),
                     float(s_s[m].mean()), gap, glo, ghi))
    rows.sort(key=lambda r: r[2])
    out()
    out(f"BY STATE ({SEALED_YEAR}, states with at least {MIN_STATE_LOANS:,} loans), "
        f"break-even rule")
    out(f"{'state':<7}{'loans':>8}{'approved%':>11}{'actual%':>9}{'pred%':>8}{'gap':>8}   * = 95% range excludes 0")
    for st, n, ap, act, pr, gap, glo, ghi in rows:
        star = "*" if (glo > 0 or ghi < 0) else " "
        out(f"{st:<7}{n:>8,}{ap*100:>11.1f}{act*100:>9.1f}{pr*100:>8.1f}{gap*100:>+7.1f}{star}")
    if rows:
        aps = np.array([r[2] for r in rows])
        acts = np.array([r[3] for r in rows])
        out(f"lowest approval rate {aps.min()*100:.1f}% ({rows[0][0]}), highest {aps.max()*100:.1f}% "
            f"({rows[-1][0]}); lowest/highest = {aps.min()/aps.max():.2f}")
        out(f"correlation between a state's approval rate and its actual default rate: "
            f"{np.corrcoef(aps, acts)[0, 1]:+.2f}  (strongly negative = approvals follow real risk)")
        out(f"states whose calibration gap excludes zero: "
            f"{sum(1 for r in rows if r[6] > 0 or r[7] < 0)} of {len(rows)}")
    out("State is a location variable, not a protected group. This data has no age or gender.")

    # ---- 4) 2015: shown apart, outcomes incomplete ------------------------------------
    y_i, p_i = y_all[immature], profit[immature]
    s_i = calib.predict(raw(immature))
    out()
    out("=" * 100)
    out(f"{IMMATURE_YEAR} (NOT a test: most loans issued this year had not finished, so only the")
    out("ones that ended early are in the data and the default rate looks artificially low)")
    out("=" * 100)
    block_summary(f"{IMMATURE_YEAR}", y_i, s_i)
    out()
    policy_rows(y_i, s_i, p_i, policies)

    os.makedirs("reports", exist_ok=True)
    tmp = OUT_PATH + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(LINES) + "\n")
    os.replace(tmp, OUT_PATH)
    print()
    print(f"saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
