"""
Step 4 of the credit-risk rigour pass: who should the bank approve, in money terms?

  Train 2007-2011, calibrate (Platt) on 2012, then judge every rule on 2013.
  Each rule's threshold is chosen on 2012 only, then tested on 2013.

Rules compared (a loan is DECLINED when its predicted default probability >= threshold):
  approve everyone     no model
  catch 65%            the original rule: decline enough loans to catch 65% of defaulters
  break-even           decline when the risk is above G / (G + L)  (G = average gain on a
                       repaid loan, L = average loss on a defaulted one, both from 2012)
  best on 2012         the threshold with the highest total profit on 2012
  best on 2013 (hindsight)  for reference only: cannot be used in real life

Profit per loan = cash that came back minus cash that was lent (total_pymnt - funded_amnt).
It ignores the bank's cost of funds, servicing costs and the timing of payments, and the
newest loans have incomplete outcomes, so read it as a comparison between rules, not as
the bank's real profit.

Run from the repo root:   python3 scripts/04_profit_threshold.py

It only reads the data and prints results. It writes no files.
It never scores loans issued in 2014 or 2015.
"""
import sys
import warnings

sys.path.insert(0, ".")
warnings.filterwarnings("ignore")

import numpy as np

from src.data.preprocessing import load_config, preprocess
from src.evaluation.economics import (best_threshold, break_even, gain_range,
                                      policy_summary, realized_profit)
from src.evaluation.pipeline import build_pipeline
from src.evaluation.rigour import pick_threshold
from src.features.feature_engineering import build_features, get_feature_columns

TRAIN_LAST_YEAR = 2011
CAL_YEAR = 2012
EVAL_YEAR = 2013
GRID = np.arange(0.05, 0.60, 0.005)


def main():
    config = load_config()
    df = build_features(preprocess(config), config)
    features = get_feature_columns(df, config)
    y_all = df[config["features"]["target"]].values
    year = df["issue_d"].dt.year.values
    profit = realized_profit(df)

    missing = int(np.isnan(profit).sum())
    print()
    print(f"loans with a missing cash figure: {missing}")
    usable = ~np.isnan(profit)
    tr = (year <= TRAIN_LAST_YEAR) & usable
    cal = (year == CAL_YEAR) & usable
    ev = (year == EVAL_YEAR) & usable

    raw, calib = build_pipeline(df, features, y_all, tr, cal, config)
    s_cal, y_cal, p_cal = calib.predict(raw(cal)), y_all[cal], profit[cal]
    s_ev, y_ev, p_ev = calib.predict(raw(ev)), y_all[ev], profit[ev]

    # ---- sanity check: do repaid loans make money and defaulted ones lose it? -------
    print()
    print("SANITY CHECK: average profit per loan, in US dollars")
    print(f"{'year':<8}{'repaid loans':>14}{'avg profit':>13}{'defaulted loans':>18}{'avg profit':>13}")
    for name, y_, p_ in ((CAL_YEAR, y_cal, p_cal), (EVAL_YEAR, y_ev, p_ev)):
        print(f"{name:<8}{int((y_ == 0).sum()):>14,}{p_[y_ == 0].mean():>13,.0f}"
              f"{int((y_ == 1).sum()):>18,}{p_[y_ == 1].mean():>13,.0f}")

    # ---- thresholds, all chosen on 2012 ---------------------------------------------
    g, loss, t_even = break_even(p_cal, y_cal)
    print()
    print(f"From {CAL_YEAR}: a repaid loan earns about ${g:,.0f}, a defaulted loan loses about "
          f"${loss:,.0f}.")
    print(f"Break-even default probability = {g:,.0f} / ({g:,.0f} + {loss:,.0f}) = {t_even:.3f}")

    policies = [
        ("approve everyone", 1.01),
        ("catch 65% (original rule)", pick_threshold(y_cal, s_cal, config["training"]["target_recall"])),
        ("break-even", t_even),
        (f"best on {CAL_YEAR}", best_threshold(p_cal, s_cal, GRID)),
        (f"best on {EVAL_YEAR} (hindsight)", best_threshold(p_ev, s_ev, GRID)),
    ]

    # ---- results on 2013 ------------------------------------------------------------
    base = policy_summary(p_ev, y_ev, s_ev, 1.01)["total_profit"]
    print()
    print(f"RESULTS ON {EVAL_YEAR}  ({len(y_ev):,} loans, thresholds chosen on {CAL_YEAR})")
    print(f"{'rule':<32}{'thresh':>7}{'approved%':>10}{'default% of':>12}{'profit':>10}"
          f"{'per loan':>10}{'gain vs approve-all':>22}")
    print(f"{'':<32}{'':>7}{'':>10}{'approved':>12}{'($m)':>10}{'($)':>10}{'($m, 95% range)':>22}")
    for name, t in policies:
        r = policy_summary(p_ev, y_ev, s_ev, t)
        lo, hi = gain_range(p_ev, s_ev, t)
        gain = r["total_profit"] - base
        rng_txt = f"{gain/1e6:+.1f} ({lo/1e6:+.1f} to {hi/1e6:+.1f})"
        print(f"{name:<32}{t:>7.3f}{r['approve_rate']*100:>10.1f}{r['default_rate_approved']*100:>12.1f}"
              f"{r['total_profit']/1e6:>10.1f}{r['per_loan']:>10,.0f}{rng_txt:>22}")
    print()
    print("A loan is declined when its predicted default probability >= the threshold.")
    print("A declined loan is worth zero. 'gain vs approve-all' = money saved by the declines.")
    print("Profit = cash back minus cash lent. It ignores funding and servicing costs and")
    print("payment timing, and the newest loans have incomplete outcomes.")


if __name__ == "__main__":
    main()
