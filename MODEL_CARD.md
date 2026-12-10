# Model card: credit risk scoring (Lending Club loans)

**Author:** Martin James Ng'ang'a · **Last updated:** 10 December 2026
**Status:** evaluated on out-of-time data (rigour pass, steps 1–5). Practice project on public historical data. Not for real lending decisions.

## Summary
A model that estimates the probability that a loan will default (be charged off), used as **one input** to a human credit decision. This card describes the model design that was re-evaluated in the rigour pass: it was trained on the past, calibrated on a later year, and scored **once** on a later year it never saw (2014).

| What | Result on the sealed 2014 test (68,694 loans) |
|---|---|
| ROC-AUC | **0.694** (95% range 0.690–0.699) |
| PR-AUC | 0.352 (a random guess scores 0.204) |
| Predicted vs actual default rate | 20.5% vs 20.4%; gap −0.2 points (95% range −0.5 to +0.1) |
| Money, declining the riskiest loans vs approving everyone | +$50.9m to +$55.3m on a $59.8m loss (see "Money results" for why these dollars are only a comparison) |

## Evaluated model and served model
The model **evaluated here** was trained for the rigour pass. The API code in this repo loads `models/credit_risk_model.pkl`, saved on 4 May 2026 from the **original** project (random split, ADASYN, threshold 0.183). That original model has not been replaced yet. Numbers in this card apply to the evaluated design, not to the saved file.

## Intended use
- **Intended:** ranking applicants by default risk as one input into a credit decision made with other rules and human review.
- **Not intended:** automatic approve or decline decisions; use on Kenyan or mobile-money borrowers (the data is from a US lender, 2007–2015); other loan products; any use that treats the dollar figures below as real profit.

## Data
- **Source:** Lending Club loans issued June 2007 to December 2015.
- **Size:** 252,971 loans that ended as *Fully Paid* (0) or *Charged Off* (1). Loans still in progress were removed. Overall default rate 17.9%.
- **Label:** `default` = 1 when the loan was charged off.
- **Features (40):** 14 numeric (loan amount, interest rate, instalment, income, debt-to-income, delinquencies, enquiries, open accounts, public records, revolving balance and utilisation, total accounts, credit history years, loan-to-income), 2 flags (high debt-to-income, any delinquency) and 24 one-hot columns (grade, purpose, home ownership). All are known when the loan is applied for. No after-the-fact column (such as `total_pymnt` or `recoveries`) is used.
- **Not in the data:** age, gender, or any Kenyan context.

## Model design
XGBoost, 100 trees, depth 4, learning rate 0.1, `scale_pos_weight` 5, seed 42 (from `configs/model.yaml`). Median imputation fitted on the training period. **No ADASYN.** Probabilities are calibrated with a Platt (sigmoid) fit on a later year, because the raw scores are far too high (see "Calibration").

## How it was evaluated
| Period (issue year) | Loans | Role |
|---|---|---|
| 2007–2012 | 87,288 | Train |
| 2013 | 71,232 | Calibrate, set thresholds |
| 2014 | 68,694 | **Sealed test**, scored once |
| 2015 | 25,757 | Shown apart, not a test (outcomes incomplete) |

Everything on the sealed test was frozen before scoring, and the script refuses to run a second time. Earlier steps used 2007–2011 for training, 2012 for calibration and 2013 for monitoring. One honest note: before choosing these periods I looked at default rates by year for all years, including 2014. No model was scored on 2014 before the sealed test.

## Results
**Random split flatters the model, a little.** Same model design, 2013 as the time-split test:

| | Random split | Time split (train 2007–2012, score 2013) |
|---|---|---|
| No ADASYN | 0.706 | 0.688 |
| With ADASYN | 0.699 | 0.685 |

The original README reported 0.703 on a random split. ADASYN showed no benefit (slightly lower AUC and no PR-AUC gain), so it was dropped.

**Sealed 2014 test:** ROC-AUC 0.694 (0.690–0.699), PR-AUC 0.352, Brier score 0.1496 against 0.1621 for predicting the 2013 rate for everyone.

**Calibration.** Raw scores average 46% against a real default rate of 15.9% (July–December 2012), because `scale_pos_weight` inflates them. Platt and isotonic both bring this to 18.6% and score almost the same (Brier 0.1262 and 0.1264, against 0.2245 raw). Platt was chosen as the simpler one. Never use the raw scores as probabilities.

**Drift.** With a calibrator fitted on 2012, the model under-predicted risk in every 2013 quarter, by 1.6 to 2.8 points (2013 overall: predicted 18.6%, actual 20.8%). Ranking stayed stable (ROC-AUC 0.676–0.686 by quarter). Roughly half of the rise in the default rate (16.3% to 20.8%) came from more 60-month loans (12.6% of loans in 2012, 21.8% in 2013). The other half is real: 36-month loans also defaulted more (13.5% to 17.6%). Adding loan length as a feature did not help (AUC 0.679 against 0.681). Refitting only the calibrator on the latest loans closed the gap (Q3 2013: +2.5 to +0.1 points; Q4: +1.6 to −0.7), and calibrating on 2013 gave a 2014 gap of −0.2.

**Ranking by loan length (2013, model trained to 2011).** ROC-AUC 0.667 for 36-month loans and 0.622 for 60-month loans. The overall 0.681 is partly the model telling the two lengths apart. Within the riskier 60-month loans it ranks only modestly.

## Decision thresholds and money results
A loan is declined when its predicted default probability is at or above the threshold. Two rules were frozen on 2013 before scoring 2014:

| Rule | Threshold | Approved | Defaulters declined | Gain vs approving everyone, 2014 (95% range) |
|---|---|---|---|---|
| Catch 65% of defaulters (original rule) | 0.209 | 58.0% | 64.6% | +$55.3m (53.0 to 57.4) |
| Break-even, G ÷ (G + L) (frozen headline) | 0.231 | 64.8% | 56.8% | +$50.9m (48.8 to 53.2) |

G and L are the average gain on a repaid loan and the average loss on a defaulted loan, in 2013 (+$2,272 and −$7,562). The headline rule was break-even, **and it did not beat the older rule on the sealed test**. Both rules cut losses sharply. The catch-65% promise held out of time (64.6% against a 65% target).

**Read the dollars with care.** Profit is cash back minus cash lent, with no funding cost, servicing cost or timing. Outcomes for newer loans are incomplete, so average profit per loan falls each year (repaid loan +$2,433 in 2012, +$593 in 2015; defaulted loan −$6,000 in 2012, −$13,169 in 2015) and the 2014 total for approving everyone is a loss of $59.8m. These figures compare rules. They are not the bank's profit.

**Recommendation made after seeing the sealed result (post-hoc, not tested):** use the catch-X% rule as the operating rule, because it does not depend on unfinished cash outcomes. Use break-even only as a cross-check with inputs taken from finished loans. Both depend on loan age, so they should be reviewed whenever new outcomes arrive.

## Monitoring rule
Defined before the sealed test, applied per quarter (a quarter needs at least 100 defaulters, and two in a row trigger):
- **Recalibrate** when actual minus predicted default rate is more than 1 point and its 95% range excludes zero.
- **Retrain** when even the upper 95% bound of ROC-AUC is below 0.65.

On 2013 the recalibrate rule triggered after Q2 and the retrain rule never did. On the sealed 2014 quarters neither triggered (gaps −0.2, +0.5, +0.1, −1.2 points; AUC upper bounds 0.692–0.720). The Q4 gap hints at over-prediction. In real life the outcomes of the newest loans arrive months late, so a recalibration would react more slowly than in these tests.

## Fairness check (location only)
Run on the 2014 sealed loans under the break-even rule, for the 22 states with at least 1,000 loans:
- Approval rates ranged from 56.8% (OH) to 69.7% (TX); lowest divided by highest = 0.81.
- A state's approval rate and its actual default rate are strongly related (correlation −0.69), so approvals largely follow real risk.
- **But calibration is uneven.** In 7 of 22 states the 95% range of the gap excludes zero (about 1 would be expected by chance): the model under-predicts risk in TN (+4.3 points), NY (+2.6) and PA (+1.9), and over-predicts it in CO (−5.3), WA (−2.4), TX (−1.4) and CA (−1.1).
- State is not a model input. This is a monitoring finding, not proof of unfair treatment. State is a location variable, not a protected group, and no age or gender data exists here. The draft CBK guidance on AI in banking lists bias testing by location, gender and age, so the gender and age parts remain untested.

## Limitations and known issues
- **Incomplete outcomes for newer loans.** 2015 shows a default rate of 10.8% against a predicted 20.0% (gap −9.2 points) for this reason, not because the model failed. Late-2014 and 2015 results are less reliable.
- **One lender, one country, one period.** US peer-to-peer loans, 2007–2015. Nothing here shows how it would behave on Kenyan borrowers.
- **Interest rate and grade are features.** They come from the lender's own pricing. How much the model relies on them was not measured in this pass.
- **Weaker ranking on 60-month loans** (see above).
- **Single training seed** (42); stability across seeds was not measured.
- Known issues in the original code, **not changed** in this pass:
  - In `notebooks/02_model_training.ipynb` the final model uses `learning_ratio=0.1`, which XGBoost ignores, so it ran at the default learning rate. The config file has the correct `learning_rate: 0.1`.
  - `build_features` checks for a column named `rev_util` (the column is `revol_util`), so `high_revol_util` is never built. The raw `revol_util` is still used.
  - `src/models/train.py` chooses the threshold on the test set, so that test is not sealed. The original README numbers (recall 65% at 0.183) share this issue.
  - The RFM functions in `feature_engineering.py` cannot run as written (`rfm_frequency` is never created, `rfm_recency` is overwritten by `total_acc`, KMeans gets `n_int`). The RFM segmentation was not assessed.
  - `requirements.txt` pins `shap==0.45.0` while 0.51.0 was installed, leaves `imbalanced-learn` unpinned, and does not list `pytest` or `mlflow`.

## Not assessed
Explainability of this variant (SHAP was produced in the original project and not re-checked), behaviour on real production traffic or over months of live use, fairness by age and gender, real funding and servicing costs, time-to-default, legal and regulatory review for Kenya.

## Decommissioning (proposed)
Retire or replace the model when the retrain rule triggers and retraining does not bring the AUC back above its floor, when the data source or the loan product changes, or when a regulator's requirement cannot be met. On retirement: stop the API, keep the prediction log and this card, and record the date and the reason.

## Reproduce
From the repo root, with the versions used here: `pandas` 2.2.2, `pyarrow` 14.0.2, `scikit-learn` 1.4.2, `xgboost` 2.0.3:

| Step | Script | Saved output |
|---|---|---|
| 1 Random vs time split | `scripts/01_random_vs_time.py` | (printed) |
| 2 Calibration and 2013 quarters | `scripts/02_calibrate_and_monitor.py` | `reports/step2_output.txt` |
| 3 Loan length and monitoring rule | `scripts/03_term_gap_and_rule.py` | `reports/step3_output.txt` |
| 4 Profit-based thresholds | `scripts/04_profit_threshold.py` | `reports/step4_output.txt` |
| 5 Sealed test (run once) | `scripts/05_sealed_test.py` | `reports/step5_sealed_test.txt` |

Helper code is in `src/evaluation/` with tests in `tests/` (`python -m pytest tests -q`).
