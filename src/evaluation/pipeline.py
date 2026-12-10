"""
The model pipeline used in the rigour pass: median-impute, XGBoost (settings from
configs/model.yaml, no ADASYN), then a Platt calibrator fitted on a later period.
"""
import xgboost as xgb
from sklearn.impute import SimpleImputer

from src.evaluation.rigour import Platt


def build_pipeline(df, features, y_all, train_mask, cal_mask, config):
    """Train on `train_mask`, fit a Platt calibrator on `cal_mask`.
    Returns raw(mask) -> raw model scores, and the fitted calibrator."""
    imp = SimpleImputer(strategy="median").fit(df.loc[train_mask, features])
    model = xgb.XGBClassifier(**config["model"]["params"])
    model.fit(imp.transform(df.loc[train_mask, features]), y_all[train_mask])

    def raw(mask):
        return model.predict_proba(imp.transform(df.loc[mask, features]))[:, 1]

    return raw, Platt().fit(raw(cal_mask), y_all[cal_mask])
