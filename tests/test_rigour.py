"""Tests for src/evaluation/rigour.py. Small invented data, no files, no model training."""
import numpy as np

from src.evaluation.rigour import (Isotonic, Platt, Raw, at_threshold, auc_range,
                                   block_flags, calibration_gap, first_trigger,
                                   pick_threshold)


def make_scores(n=4000, seed=0):
    """Invented loans: true default chance rises with a hidden risk, scores follow it."""
    rng = np.random.default_rng(seed)
    risk = rng.uniform(0, 1, n)
    y = (rng.random(n) < 0.05 + 0.35 * risk).astype(int)
    return y, risk


# ---- threshold ---------------------------------------------------------------
def test_at_threshold_counts_a_hand_example():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.4, 0.6, 0.1])
    m = at_threshold(y, s, 0.5)          # flags 0.9 and 0.6
    assert m["flag_rate"] == 0.5
    assert m["recall"] == 0.5            # caught 1 of 2 defaulters
    assert m["precision"] == 0.5         # 1 of 2 flagged really defaulted


def test_pick_threshold_reaches_the_target_recall():
    y, s = make_scores()
    t = pick_threshold(y, s, 0.65)
    assert at_threshold(y, s, t)["recall"] >= 0.65


def test_pick_threshold_is_the_highest_one_that_works():
    y, s = make_scores()
    t = pick_threshold(y, s, 0.65)
    higher = s[s > t].min()              # the next score above the threshold
    assert at_threshold(y, s, higher)["recall"] < 0.65


# ---- calibrators -------------------------------------------------------------
def test_raw_changes_nothing():
    p = np.array([0.1, 0.5, 0.9])
    assert np.array_equal(Raw().fit(p, np.array([0, 1, 1])).predict(p), p)


def test_platt_repairs_scores_that_are_too_high():
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.2).astype(int)           # real default rate 20%
    raw = np.clip(0.5 + rng.normal(0, 0.05, 5000), 0.01, 0.99)   # scores sit near 50%
    fixed = Platt().fit(raw, y).predict(raw)
    assert abs(fixed.mean() - 0.2) < 0.02


def test_isotonic_never_decreases_as_the_score_rises():
    y, s = make_scores()
    cal = Isotonic().fit(s, y)
    grid = np.linspace(0, 1, 50)
    out = cal.predict(grid)
    assert np.all(np.diff(out) >= -1e-12)


# ---- uncertainty -------------------------------------------------------------
def test_calibration_gap_is_positive_when_the_model_under_predicts():
    y = np.array([1] * 30 + [0] * 70)    # real rate 30%
    s = np.full(100, 0.20)               # model says 20%
    gap, lo, hi = calibration_gap(y, s)
    assert abs(gap - 0.10) < 1e-9
    assert lo < gap < hi


def test_calibration_gap_is_near_zero_when_the_model_is_right():
    y, s = make_scores(20000)
    p = 0.05 + 0.35 * s                  # the true chance for each loan
    gap, lo, hi = calibration_gap(y, p)
    assert lo < 0 < hi


def test_auc_range_contains_the_auc():
    from sklearn.metrics import roc_auc_score
    y, s = make_scores()
    lo, hi = auc_range(y, s, n=100)
    assert lo < roc_auc_score(y, s) < hi
    assert 0.5 < lo and hi < 1.0


# ---- the monitoring rules ----------------------------------------------------
def block(n_defaults=500, gap_lo=-0.005, gap_hi=0.005, auc_hi=0.70):
    return {"n_defaults": n_defaults, "gap_lo": gap_lo, "gap_hi": gap_hi, "auc_hi": auc_hi}


def test_small_blocks_are_not_judged():
    assert block_flags(block(n_defaults=50, gap_lo=0.05, gap_hi=0.06, auc_hi=0.5)) == (
        False, False, False)


def test_recalibrate_needs_a_gap_bigger_than_a_point_and_clear_of_zero():
    assert block_flags(block(gap_lo=0.02, gap_hi=0.03)) == (True, True, False)
    assert block_flags(block(gap_lo=-0.01, gap_hi=0.03)) == (True, False, False)   # range spans zero
    assert block_flags(block(gap_lo=0.002, gap_hi=0.008)) == (True, False, False)  # too small
    assert block_flags(block(gap_lo=-0.03, gap_hi=-0.02)) == (True, True, False)   # too HIGH also counts


def test_retrain_only_when_even_the_best_case_auc_is_low():
    assert block_flags(block(auc_hi=0.60)) == (True, False, True)
    assert block_flags(block(auc_hi=0.66)) == (True, False, False)


def test_first_trigger_needs_two_in_a_row():
    assert first_trigger([(True, True), (True, False), (True, True)]) is None
    assert first_trigger([(True, True), (True, True)]) == 1


def test_first_trigger_skips_blocks_that_were_not_judged():
    assert first_trigger([(True, True), (False, False), (True, True)]) == 2
    assert first_trigger([(False, False), (False, False)]) is None
