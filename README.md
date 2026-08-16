# Customer Churn Model — Deployment

Deploys the customer churn Random Forest model as a real-time HTTP API, and
uses that API in a nightly batch job to score all customers, with basic
logging and drift/failure monitoring on top.

## Architecture

```
data/customer_churn_gold.csv
        |
        v
model/train_model.py  --------->  model/churn_model.pkl
                                   model/feature_columns.json
        |                                |
        |                                v
        |                         api/main.py  (FastAPI: /predict, /health)
        |                                ^
        v                                |
batch/batch_score.py  --- HTTP calls, one customer at a time ---
        |
        v
data/scored_customers.csv
monitoring/logs/batch.log
monitoring/logs/api.log
monitoring/logs/batch_run_summary.jsonl
        |
        v
monitoring/monitor.py  -->  flags drift / high failure rates
```

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Train and save the model

```bash
python model/train_model.py
```

This reads `data/customer_churn_gold.csv`, trains a `RandomForestClassifier`
(`n_estimators=100`, `max_depth=5`), and saves `model/churn_model.pkl` plus
`model/feature_columns.json` (the exact column order the API needs at
inference time).

Actual result from the last run in this repo:

```
Train accuracy: 0.8003
Test accuracy:  0.7916
```

## 3. Run the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- `GET /health` — liveness check
- `POST /predict` — single customer prediction

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-TEST-001",
    "SeniorCitizen": 0,
    "tenure_robust": -0.51,
    "MonthlyCharges_robust": 0.43,
    "TotalCharges_robust": -0.38,
    "InternetService_ordinal": 1.0,
    "avg_monthly_spend": 65.2,
    "contract_length_months": 1,
    "num_addon_services": 2,
    "Contract": "Month-to-month",
    "PaymentMethod": "Electronic check"
  }'
```

Actual response from this repo's test run:

```json
{
  "customer_id": "CUST-TEST-001",
  "churn_prediction": "No",
  "churn_probability": 0.4209,
  "model_version": "rf_v1"
}
```

## 4. Run the nightly batch job

With the API running (step 3), score every customer:

```bash
python batch/batch_score.py \
  --input data/customer_churn_gold.csv \
  --output data/scored_customers.csv \
  --api-url http://localhost:8000/predict
```

Actual result from this repo's test run — all 7,043 customers, zero
failures, in about 80 seconds against a local API:

```
Batch run complete: {'run_timestamp': '2026-08-16T13:15:32.431029',
'total_customers': 7043, 'scored_successfully': 7043, 'failed': 0,
'predicted_churn_rate': 0.1555, 'elapsed_seconds': 80.24}
```

In production this would be triggered by cron (or an orchestrator like
Airflow) once per night, e.g.:

```cron
0 2 * * *  cd /path/to/repo && python batch/batch_score.py
```

## 5. Check monitoring

```bash
python monitoring/monitor.py
```

Prints a one-line-per-run summary and flags:
- `HIGH_FAILURE_RATE` if more than 2% of a batch run's customers failed to
  score
- `CHURN_RATE_SHIFT` if the predicted churn rate moved more than 5
  percentage points from the previous run

## Repo layout

```
churn-model-deployment/
├── README.md
├── requirements.txt
├── data/
│   └── customer_churn_gold.csv
├── model/
│   ├── train_model.py
│   ├── churn_model.pkl
│   └── feature_columns.json
├── api/
│   └── main.py
├── batch/
│   └── batch_score.py
├── monitoring/
│   ├── monitor.py
│   └── logs/
│       ├── api.log
│       ├── batch.log
│       └── batch_run_summary.jsonl
└── docs/
    └── MAINTENANCE_PLAN.md
```

See `docs/MAINTENANCE_PLAN.md` for the retraining schedule, monitoring
plan, and versioning approach.
