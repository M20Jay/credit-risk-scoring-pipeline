"""Tests for src/evaluation/economics.py. Small invented data, no files."""
import numpy as np
import pandas as pd

from src.evaluation.economics import (best_threshold, break_even, gain_range,
                                      policy_summary, realized_profit)


def test_realized_profit_is_cash_back_minus_cash_lent():
    df = pd.DataFrame({"funded_amnt": [1000.0, 2000.0], "total_pymnt": [1100.0, 500.0]})
    assert list(realized_profit(df)) == [100.0, -1500.0]


def test_break_even_matches_a_hand_calculation():
    profit = np.array([100.0, 100.0, -300.0])
    y = np.array([0, 0, 1])
    g, loss, t = break_even(profit, y)
    assert (g, loss) == (100.0, 300.0)
    assert t == 0.25                      # 100 / (100 + 300)


def test_break_even_really_is_the_point_where_approving_stops_paying():
    g, loss, t = break_even(np.array([100.0, -300.0]), np.array([0, 1]))
    expected_at_t = (1 - t) * g - t * loss
    assert abs(expected_at_t) < 1e-9


def test_policy_summary_on_a_hand_example():
    profit = np.array([100.0, 100.0, -300.0, -300.0])
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    r = policy_summary(profit, y, s, 0.5)           # approves the two low scores
    assert r["approve_rate"] == 0.5
    assert r["default_rate_approved"] == 0.0
    assert r["total_profit"] == 200.0
    assert r["per_loan"] == 100.0


def test_a_loan_exactly_at_the_threshold_is_declined():
    r = policy_summary(np.array([10.0]), np.array([0]), np.array([0.5]), 0.5)
    assert r["approve_rate"] == 0.0


def test_best_threshold_finds_the_most_profitable_cut():
    profit = np.array([100.0, 100.0, -300.0, -300.0])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    grid = np.array([0.05, 0.5, 0.95])
    assert best_threshold(profit, s, grid) == 0.5


def test_gain_range_contains_the_gain_from_declining():
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 3000)
    profit = np.where(rng.random(3000) < s * 0.5, -300.0, 100.0)
    t = 0.5
    gain = -profit[s >= t].sum()
    lo, hi = gain_range(profit, s, t, n=100)
    assert lo < gain < hi


def test_declining_nobody_gains_nothing():
    lo, hi = gain_range(np.array([1.0, -2.0, 3.0]), np.array([0.1, 0.2, 0.3]), 1.01, n=20)
    assert lo == 0.0 and hi == 0.0
