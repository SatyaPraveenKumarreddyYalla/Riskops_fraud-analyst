# Riskops_fraud-analyst
# RiskOps: Loan Default and Insurance Claim Fraud Models with an Automated MLOps Pipeline

Two risk models, one for **bank loan default** and one for **insurance claim fraud**, run through the same automated
model lifecycle: data validation, drift monitoring, retraining, a champion/challenger promotion gate and a versioned
model registry. Everything runs end to end with one command.

> **All data is simulated.** Loans and claims are generated for 24 months with **drift injected on purpose**
> (see "How the drift was built"). Results show the pipeline working, not how models behave on real portfolios.

![Loan default monitoring](images/01_loan_default_monitoring.png)

## What the pipeline does each month

```
new monthly batch -> validate (schema, nulls, duplicates, ranges, categories)
      fail -> quarantine the batch and log it (never scored)
      pass -> score with the champion -> compute PSI drift on every feature and the score
              -> retrain trigger: any PSI above 0.2, or AUC more than 0.04 below the reference
              -> train a challenger on a rolling 8-month window, holding out the 2 latest months
              -> promote only if the challenger beats the champion by more than 0.005 AUC on that holdout
              -> register every model with metadata (training months, metrics, reason); champion pointer updated
```

The challenger never sees its holdout months (asserted in code). One batch in month 20 is deliberately corrupted
(nulls and impossible values) to show quarantine.

## Results

| | Loan default | Claim fraud |
|---|---|---|
| Records / positive rate | 60,000 / 8.4% | 60,000 / 3.7% |
| Months monitored | 14 (months 11 to 24) | 14 |
| Batches quarantined by validation | 1 | 1 |
| Retrain triggers / promotions | 7 / 2 | 2 / 1 |
| Final champion version | v3 | v2 |
| Mean monthly AUC, static v1 vs automated | 0.719 vs 0.724 | 0.744 vs 0.746 |
| **Months 23 to 24 AUC, static v1 vs champion** | **0.708 vs 0.742** | **0.688 vs 0.706** |
| Months 23 to 24 KS, static vs champion | 0.297 vs 0.360 | 0.311 vs 0.316 |
| Months 23 to 24 Gini, static vs champion | 0.415 vs 0.483 | 0.375 vs 0.413 |
| Months 23 to 24 recall at 5% review, static vs champion | 14.9% vs 17.7% | 16.3% vs 15.7% |

![Claim fraud monitoring](images/02_claim_fraud_monitoring.png)

**Reading the results honestly**
- The benefit of retraining shows up late, after the concept drift in months 19 to 20. Over the whole period the mean
  AUC barely moves, because both models perform alike until then.
- Drift alerts are not always performance problems. Interest-rate drift in the loan data fired alerts for months, yet
  the gate correctly rejected challengers until the real relationship change (credit utilisation) was visible in
  the holdout. Promotion is decided on holdout performance, not on the alert alone.
- For claim fraud, AUC and KS improved but recall at a 5% review rate did not (15.7% vs 16.3%). The metrics disagree, so
  a real team would pick the metric that matches its review capacity.
- With about 90 fraud cases a month (and about 210 defaults a month for loans), monthly AUC is noisy, so small
  differences are not meaningful.

## How the drift was built

| Use case | Covariate drift (inputs change) | Concept drift (relationship changes) |
|---|---|---|
| Loan default | Income falls 15% and interest rates rise 2.5 points after month 16 | After month 18, credit utilisation matters far more, credit score less, and small-business loans get riskier |
| Claim fraud | Theft claims rise from 8% to 18% of claims after month 15 | After month 19, a police report no longer lowers fraud risk and repair-shop risk matters less |

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                  # 6 tests
python -m riskops.pipeline           # both use cases; writes models/, results/
python -m riskops.charts             # writes images/
```

Outputs: `results/<usecase>_monthly_log.csv` (one row per month with the decision taken), `results/<usecase>_summary.json`,
and `models/<usecase>/v*/` with `model.json` and `metadata.json` for each registered version.

## Layout

```
riskops/data_sim.py   simulated loans and claims with drift
riskops/validate.py   batch validation
riskops/monitor.py    PSI drift monitoring
riskops/registry.py   versioned model registry with champion pointer
riskops/pipeline.py   monthly automated lifecycle
riskops/charts.py     monitoring charts
tests/                PSI, validation, simulators, registry, end-to-end pipeline
.github/workflows/retrain.yml, Dockerfile, Makefile
```

## Glossary

- **PSI (Population Stability Index):** measures how much a distribution has moved. Below 0.1 is stable, above 0.2 is a
  significant shift.
- **Champion/challenger:** the live model (champion) is only replaced if a newly trained model (challenger) beats it.
- **KS and Gini:** standard credit-risk separation measures. Gini = 2 x AUC - 1.
- **Covariate drift vs concept drift:** the inputs change, versus the relationship between inputs and outcome changes.

## Limitations

- Simulated data and injected drift; real portfolios drift less cleanly and labels (defaults, confirmed fraud) arrive
  months late. Here, labels are assumed available after each month.
- One simulation run and one random seed; no confidence intervals.
- A local file registry instead of MLflow or a cloud registry; no serving layer, alerting or dashboards.
- The scheduled GitHub Actions workflow and Dockerfile are included but were **not executed** in the build environment.
- No fairness, explainability (for example SHAP) or regulatory model-risk documentation, which real credit models need.

## Next steps

MLflow tracking and registry, SHAP explanations, a Power BI monitoring dashboard, delayed-label handling, and deployment
behind an API.
