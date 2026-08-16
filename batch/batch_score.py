"""
batch_score.py

Nightly batch job: reads all active customers, calls the /predict API for
each one, and writes results + a run summary. Intended to be run on a
schedule (see docs/MAINTENANCE_PLAN.md for suggested cron setup).

Usage:
    python batch/batch_score.py \
        --input data/customer_churn_gold.csv \
        --output data/scored_customers.csv \
        --api-url http://localhost:8000/predict
"""

import argparse
import csv
import datetime as dt
import json
import logging
import os
import time

import pandas as pd
import requests

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(THIS_DIR, "..", "monitoring", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "batch.log")),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("batch_score")

RAW_FEATURES = [
    "customerID",
    "SeniorCitizen",
    "tenure_robust",
    "MonthlyCharges_robust",
    "TotalCharges_robust",
    "InternetService_ordinal",
    "avg_monthly_spend",
    "contract_length_months",
    "num_addon_services",
    "Contract",
    "PaymentMethod",
]


def row_to_payload(row: pd.Series) -> dict:
    return {
        "customer_id": row["customerID"],
        "SeniorCitizen": int(row["SeniorCitizen"]),
        "tenure_robust": float(row["tenure_robust"]),
        "MonthlyCharges_robust": float(row["MonthlyCharges_robust"]),
        "TotalCharges_robust": float(row["TotalCharges_robust"]),
        "InternetService_ordinal": float(row["InternetService_ordinal"]),
        "avg_monthly_spend": float(row["avg_monthly_spend"]),
        "contract_length_months": int(row["contract_length_months"]),
        "num_addon_services": int(row["num_addon_services"]),
        "Contract": row["Contract"],
        "PaymentMethod": row["PaymentMethod"],
    }


def run_batch(input_path: str, output_path: str, api_url: str, max_retries: int = 3):
    run_start = time.time()
    run_timestamp = dt.datetime.now().isoformat()

    df = pd.read_csv(input_path)
    df = df[RAW_FEATURES].copy()

    results = []
    n_success = 0
    n_failed = 0
    n_churn_yes = 0

    logger.info(f"Starting batch run for {len(df)} customers -> {api_url}")

    with open(output_path, "w", newline="") as out_f:
        writer = csv.writer(out_f)
        writer.writerow(["customer_id", "churn_prediction", "churn_probability", "scored_at"])

        for _, row in df.iterrows():
            payload = row_to_payload(row)
            attempt = 0
            success = False

            while attempt < max_retries and not success:
                attempt += 1
                try:
                    resp = requests.post(api_url, json=payload, timeout=5)
                    resp.raise_for_status()
                    result = resp.json()

                    writer.writerow(
                        [
                            result["customer_id"],
                            result["churn_prediction"],
                            result["churn_probability"],
                            dt.datetime.now().isoformat(),
                        ]
                    )
                    if result["churn_prediction"] == "Yes":
                        n_churn_yes += 1
                    n_success += 1
                    success = True

                except Exception as exc:
                    logger.warning(
                        f"customer_id={payload['customer_id']} attempt={attempt} "
                        f"FAILED: {exc}"
                    )
                    time.sleep(0.5 * attempt)  # simple backoff

            if not success:
                n_failed += 1
                logger.error(
                    f"customer_id={payload['customer_id']} gave up after "
                    f"{max_retries} attempts"
                )

    elapsed = round(time.time() - run_start, 2)
    churn_rate = round(n_churn_yes / n_success, 4) if n_success else None

    summary = {
        "run_timestamp": run_timestamp,
        "total_customers": len(df),
        "scored_successfully": n_success,
        "failed": n_failed,
        "predicted_churn_rate": churn_rate,
        "elapsed_seconds": elapsed,
    }

    summary_path = os.path.join(LOG_DIR, "batch_run_summary.jsonl")
    with open(summary_path, "a") as f:
        f.write(json.dumps(summary) + "\n")

    logger.info(f"Batch run complete: {summary}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/customer_churn_gold.csv")
    parser.add_argument("--output", default="data/scored_customers.csv")
    parser.add_argument("--api-url", default="http://localhost:8000/predict")
    args = parser.parse_args()

    run_batch(args.input, args.output, args.api_url)
