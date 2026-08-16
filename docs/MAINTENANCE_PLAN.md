# Maintenance Plan — Customer Churn Model

This document covers how the churn model should be kept reliable after
deployment: when to retrain, what to monitor, and how to version and
document future changes.

## 1. Retraining

**Trigger-based retraining** (preferred over a fixed calendar schedule):

- **Churn rate drift**: if `monitoring/monitor.py` flags a `CHURN_RATE_SHIFT`
  of more than 5 percentage points between consecutive nightly runs,
  investigate before assuming the model is still valid — this can mean
  either real business change (e.g. a price increase, a new competitor) or
  model staleness.
- **Scheduled baseline**: even without a drift flag, retrain at least once
  per quarter, since customer behavior and plan offerings evolve gradually
  even when no single run trips the threshold.
- **Upstream data changes**: if the gold-layer ETL pipeline changes column
  definitions, encoding, or scaling (e.g. a new `RobustScaler` fit), the
  model must be retrained — the saved `feature_columns.json` will no longer
  match reality otherwise.

**How to retrain:**
1. Run `python model/train_model.py` against the latest
   `data/customer_churn_gold.csv`.
2. Compare new train/test accuracy against the previous model's logged
   metrics (see `monitoring/logs/`).
3. If performance is comparable or better, replace `model/churn_model.pkl`
   and `model/feature_columns.json`, bump the model version (see §3), and
   restart the API so it picks up the new files at startup.
4. If performance is notably worse, do not deploy — investigate data
   quality first.

## 2. What to Monitor

| Signal | Where | What it means |
|---|---|---|
| API error rate / latency | `monitoring/logs/api.log` | Infra or input-schema problems (e.g. a new category value the model wasn't trained on) |
| Batch failure rate | `monitoring/logs/batch.log`, `batch_run_summary.jsonl` | Customers who failed to score overnight — check for API downtime, timeouts, malformed rows |
| Predicted churn rate over time | `batch_run_summary.jsonl`, via `monitoring/monitor.py` | Sudden shifts suggest either real business change or data/model drift |
| Feature distribution drift | (future work) compare incoming batch feature stats to training-set stats | Early warning that the model is scoring a population it wasn't trained on |
| Prediction-to-outcome accuracy | (future work) join predictions against actual churn outcomes once known, on a lag | The real ground truth check — should be added once enough labeled follow-up data exists |

Run `python monitoring/monitor.py` after every batch job (or wire it into
the same nightly cron/orchestration step) to get a one-glance table of
recent runs with automatic flags for high failure rates or churn-rate
shifts.

## 3. Versioning & Documentation

- **Model files**: `churn_model.pkl` is versioned informally via the
  `model_version` field returned by the API (`rf_v1`, `rf_v2`, ...). Bump
  this string in `api/main.py`'s `PredictionResponse` default whenever a
  newly retrained model is deployed, so every logged prediction is
  traceable to the model that produced it.
- **Code**: standard git history — every retrain that results in a new
  deployed model should correspond to a tagged commit (e.g. `v1.1-model`)
  so the exact training script and data snapshot used can be reproduced.
- **Data snapshots**: keep the exact `customer_churn_gold.csv` used for
  each training run (or a hash/reference to it) alongside the model
  version, so results are reproducible and any future drift can be traced
  back to a specific data cut.
- **Changelog**: maintain a short `CHANGELOG.md` entry per model version:
  date, reason for retraining, accuracy before/after, and who approved the
  deployment.

## 4. Known Limitations / Future Work

- No ground-truth feedback loop yet — we monitor *predicted* churn rate,
  not model accuracy against real outcomes, since actual churn is only
  known weeks/months later. This should be added once enough lagged
  outcome data accumulates.
- No feature-level drift detection yet (e.g. comparing incoming
  `avg_monthly_spend` distribution to the training distribution). This is a
  natural next addition to `monitoring/monitor.py`.
- The API currently loads the model once at startup; a rolling or
  blue/green deploy strategy would be needed to swap models with zero
  downtime in a real production setting.
