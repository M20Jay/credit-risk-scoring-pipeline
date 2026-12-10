"""
Shared evaluation helpers for the credit-risk rigour pass.

Plain functions with no file access, so they are easy to test.
  - three calibrators (Raw, Platt, Isotonic)
  - pick_threshold / at_threshold   : the "catch X% of defaulters" rule
  - auc_range                       : bootstrap 95% range for ROC-AUC
  - calibration_gap                 : actual default rate minus mean predicted, with 95% range
  - block_flags / first_trigger     : the recalibrate and retrain rules
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score


# ---- calibrators: turn raw model scores into probabilities --------------------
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


# ---- threshold ---------------------------------------------------------------
def pick_threshold(y, s, target_recall):
    """Highest threshold that still catches `target_recall` of the defaulters."""
    _prec, rec, thr = precision_recall_curve(y, s)
    ok = np.where(rec[:-1] >= target_recall)[0]
    return float(thr[ok[-1]])


def at_threshold(y, s, t):
    flag = np.asarray(s) >= t
    y = np.asarray(y)
    caught = int((flag & (y == 1)).sum())
    return {
        "flag_rate": float(flag.mean()),
        "recall": caught / max(int((y == 1).sum()), 1),
        "precision": caught / max(int(flag.sum()), 1),
    }


# ---- uncertainty -------------------------------------------------------------
def auc_range(y, p, n=200, seed=0):
    """95% range of ROC-AUC from bootstrap resamples of the loans."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


def calibration_gap(y, s):
    """Actual default rate minus mean predicted probability, with a 95% range.
    A positive gap means the model under-predicts risk."""
    d = np.asarray(y, dtype=float) - np.asarray(s, dtype=float)
    gap = d.mean()
    se = d.std(ddof=1) / np.sqrt(len(d))
    return float(gap), float(gap - 1.96 * se), float(gap + 1.96 * se)


# ---- the monitoring rules ----------------------------------------------------
# A block is one period of loans, given as a dict with:
#   n_defaults, gap_lo, gap_hi (from calibration_gap), auc_hi (from auc_range)
def block_flags(block, min_defaults=100, recal_gap=0.01, auc_floor=0.65):
    """Returns (evaluated, recalibrate, retrain) for one block.
      evaluated   : the block has at least `min_defaults` defaulters
      recalibrate : the gap is bigger than `recal_gap` and its 95% range excludes zero
      retrain     : even the upper 95% bound of AUC is below `auc_floor`
    """
    if block["n_defaults"] < min_defaults:
        return False, False, False
    recal = block["gap_lo"] > recal_gap or block["gap_hi"] < -recal_gap
    retrain = block["auc_hi"] < auc_floor
    return True, bool(recal), bool(retrain)


def first_trigger(flags, consecutive=2):
    """Index of the block where `consecutive` evaluated blocks in a row were flagged.
    `flags` is a list of (evaluated, flagged). Blocks that are not evaluated are
    skipped, not counted as clean. Returns None if it never triggers."""
    run = 0
    for i, (evaluated, flagged) in enumerate(flags):
        if not evaluated:
            continue
        run = run + 1 if flagged else 0
        if run >= consecutive:
            return i
    return None
