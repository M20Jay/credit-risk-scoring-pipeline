# Credit Risk Scoring Pipeline

![tests](https://github.com/M20Jay/credit-risk-scoring-pipeline/actions/workflows/tests.yml/badge.svg)

Estimates the probability that a loan will default, and serves it through a FastAPI service with PostgreSQL logging and a Grafana dashboard. The model was evaluated the way a bank would test it: trained on the past, calibrated on a later year, and scored **once** on a year it had never seen.

**Stack:** XGBoost · scikit-learn · SHAP · FastAPI · PostgreSQL · Grafana · Docker · DVC · pytest · GitHub Actions

## What it does
- Scores each loan application with a calibrated **probability of default** and a recommendation (approve or decline) at a chosen threshold.
- Returns a **propensity score**, defined here as 1 minus the default probability, and a **customer segment** from proxy RFM features (recency, frequency and monetary stand-ins, since the data has no transaction history).
- Stores every prediction in PostgreSQL, which Grafana charts.
- SHAP summary and waterfall plots (offline, in `screenshots/`) show which features drive the scores.

## Results
Sealed test: loans issued in 2014 (68,694 loans), never used for training, calibration or choosing a threshold.

| Measure | Result |
|---|---|
| ROC-AUC | **0.694** (95% range 0.690–0.699) |
| PR-AUC | 0.352 (a random guess scores 0.204) |
| Predicted vs actual default rate | 20.5% vs 20.4% |
| Defaulters caught by the "catch 65%" rule | 64.6% |

What the evaluation found:
- A random split flattered the model a little: ROC-AUC 0.706 on a random split against 0.688 when scored on a later year.
- The raw model scores are far too high (an average of 46% against a real 15.9%), so calibration is required. A calibrator fitted on 2012 under-predicted 2013 risk by about 2 points; calibrating on the latest year fixed it (2014 gap −0.2 points).
- ADASYN oversampling did not help, so the re-evaluation drops it.
- Two threshold rules both beat approving everyone. The break-even rule I froze as the headline did **not** beat the older "catch 65%" rule.
- A check by state found uneven calibration in 7 of 22 states. It is a limitation to monitor, not proof of unfair treatment.

The full detail, limits and known issues are in [MODEL_CARD.md](MODEL_CARD.md).

## Live API
> **Temporarily offline** while I renew the hosting (back by the end of December). The same API runs locally with `docker compose up --build` (see "Run it" below).

Documentation: https://martin-mlops.com/credit/docs

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Health check |
| `/assess` | POST | Default probability, propensity score and recommendation |
| `/segment` | POST | Customer segment |

Example response from `/assess` (original model, May 2026):

```json
{
  "default_probability": 0.207,
  "credit_risk_score": 79.3,
  "propensity_score": 0.793,
  "recommendation": "Decline",
  "threshold_used": 0.183,
  "timestamp": "2026-05-04T16:25:14.285297"
}
```

**Note:** the API code in this repo still loads the original May 2026 model. The model evaluated above was trained for the re-evaluation and has not replaced it yet.

## How it works
```
LendingClub data ─► cleaning and features ─► XGBoost ─► Platt calibration ─► threshold ─► FastAPI ─► PostgreSQL ─► Grafana
```
- **Data:** LendingClub loans issued 2007–2015. The 252,971 loans that ended as Fully Paid or Charged Off are used (17.9% defaulted). Features are known at application time (loan amount, interest rate, income, debt-to-income, credit history, grade, purpose, home ownership and similar), 40 in all.
- **Evaluation:** train on loans issued 2007–2012, calibrate and set thresholds on 2013, sealed test on 2014 (scored once, with the script refusing to run again), 2015 shown apart because its outcomes are incomplete. A monitoring rule recalibrates when the predicted default rate drifts more than a point from the actual one, and retrains only when ranking quality falls.

## Project structure
```
.
├── api/                  FastAPI service: routes, schemas, helpers
├── configs/model.yaml    model and training settings
├── data/loan/            LendingClub data (Parquet)
├── models/               saved model, imputer and threshold (DVC pointer files alongside)
├── notebooks/            exploration and the original model training
├── notes/                build notes from the original May 2026 work
├── reports/              saved output of each evaluation step
├── scripts/              evaluation steps 1 to 5
├── src/
│   ├── data/             loading, cleaning, database
│   ├── features/         feature engineering
│   ├── models/           training and evaluation (original build)
│   └── evaluation/       calibration, thresholds, monitoring rules, profit calculations
├── tests/                22 unit tests
├── Dockerfile, docker-compose.yml
├── MODEL_CARD.md
└── requirements.txt, requirements-dev.txt
```

## Run it
**Tests and evaluation scripts.** Tested on Python 3.12 (the pinned scikit-learn 1.4.2 does not support Python 3.13).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest tests -q
python scripts/02_calibrate_and_monitor.py
```

| Step | Script | Saved output |
|---|---|---|
| 1 Random vs time split (slow: includes ADASYN) | `scripts/01_random_vs_time.py` | printed only |
| 2 Calibration and 2013 by quarter | `scripts/02_calibrate_and_monitor.py` | `reports/step2_output.txt` |
| 3 Loan length and the monitoring rule | `scripts/03_term_gap_and_rule.py` | `reports/step3_output.txt` |
| 4 Profit-based thresholds | `scripts/04_profit_threshold.py` | `reports/step4_output.txt` |
| 5 Sealed test | `scripts/05_sealed_test.py` | `reports/step5_sealed_test.txt` |

Run the scripts from the repo root. Step 5 was run once and its result is saved, so the script will not score the sealed test again.

**The API, with PostgreSQL and Grafana, through Docker.**

```bash
docker compose up --build
```

The API is then at http://localhost:8000/docs, PostgreSQL on port 5432 and Grafana at http://localhost:3000. The database and Grafana passwords in `docker-compose.yml` are local development defaults and must be changed for any real deployment. The API loads the files in `models/` at startup and needs the database, so it cannot start without it.

## Where this fits
A probability-of-default score is not a lending decision. It is one input into a larger system:

- **Underwriting and policy engine:** the score combines with hard rules a credit team already set (debt-to-income caps, loan-to-value limits). The model feeds the rules engine and does not decide alone.
- **Risk-based pricing:** the score can set the interest rate offered, not just approve or decline.
- **Loan origination system:** the score plugs into the system staff use to process applications end to end.
- **Capital (Basel):** risk estimates feed how much capital a bank holds against a loan.
- **Credit bureau reporting:** in Kenya, CRB. The outcome affects the applicant's future credit history.
- **Feedback loop:** actual repayment outcomes, months later, become the new labels that retrain the model.

This project covers the scoring stage only.

## Limitations
- US peer-to-peer loans from 2007–2015. Nothing here shows how the model would behave on Kenyan borrowers.
- Outcomes for newer loans are incomplete, so the dollar comparisons between decision rules compare rules and are not real profit.
- The data has no age or gender, so fairness was only checked by location.
- The RFM segment uses proxy features and was not assessed in the re-evaluation.

## Author
Martin James Ng'ang'a · [github.com/M20Jay](https://github.com/M20Jay) · Nairobi, Kenya
