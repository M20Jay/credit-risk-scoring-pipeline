"""
Money-based evaluation for the credit-risk rigour pass.

A loan's realized profit is the cash that came back minus the cash that was lent
(US dollars, from the Lending Club columns `total_pymnt` and `funded_amnt`).
Simple on purpose: it ignores the bank's cost of funds, servicing costs and the
timing of payments, and the newest loans have incomplete outcomes.

The score `s` is the predicted default probability. A loan is APPROVED when s < t
and DECLINED when s >= t. A declined loan is worth zero.
"""
import numpy as np


def realized_profit(df):
    """Cash that came back minus cash that was lent, per loan."""
    return (df["total_pymnt"] - df["funded_amnt"]).to_numpy(dtype=float)


def break_even(profit, y):
    """G = average gain on a repaid loan, L = average loss on a defaulted loan.
    Approving a loan with default probability p pays off while (1-p)*G > p*L,
    so the break-even probability is G / (G + L)."""
    y = np.asarray(y)
    g = float(profit[y == 0].mean())
    loss = float(-profit[y == 1].mean())
    return g, loss, g / (g + loss)


def policy_summary(profit, y, s, t):
    """What happens if we approve every loan with score below t."""
    y, s = np.asarray(y), np.asarray(s)
    approve = s < t
    n = int(approve.sum())
    return {
        "approve_rate": float(approve.mean()),
        "default_rate_approved": float(y[approve].mean()) if n else float("nan"),
        "total_profit": float(profit[approve].sum()),
        "per_loan": float(profit[approve].mean()) if n else float("nan"),
    }


def best_threshold(profit, s, grid):
    """The threshold on `grid` with the highest total profit."""
    s = np.asarray(s)
    totals = [profit[s < t].sum() for t in grid]
    return float(grid[int(np.argmax(totals))])


def gain_range(profit, s, t, n=200, seed=0):
    """95% range (bootstrap) of the money gained by declining every loan with s >= t,
    compared with approving everyone. Declining a loan gains minus its profit."""
    declined = np.asarray(s) >= t
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(profit), len(profit))
        out.append(-profit[i][declined[i]].sum())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)
