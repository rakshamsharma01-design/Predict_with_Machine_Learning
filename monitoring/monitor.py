"""
monitor.py

Reads the batch run history (monitoring/logs/batch_run_summary.jsonl) and
reports basic health/drift signals:

  - Failure rate per run (API errors during batch scoring)
  - Predicted churn rate per run, and how much it has moved run-over-run
  - A simple drift flag if the churn rate moves more than a threshold
    between consecutive runs

This is meant to run right after each nightly batch job and print/log a
short summary an on-call engineer can scan in a few seconds.
"""

import json
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SUMMARY_PATH = os.path.join(THIS_DIR, "logs", "batch_run_summary.jsonl")

# If the predicted churn rate shifts by more than this between consecutive
# runs, flag it as a possible drift signal worth a human look.
CHURN_RATE_DRIFT_THRESHOLD = 0.05

# If more than this fraction of customers fail to score in a run, flag it.
FAILURE_RATE_ALERT_THRESHOLD = 0.02


def load_runs():
    if not os.path.exists(SUMMARY_PATH):
        print("No batch run history found yet.")
        return []
    with open(SUMMARY_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    runs = load_runs()
    if not runs:
        return

    print(f"{'timestamp':<26} {'total':>7} {'ok':>7} {'failed':>7} {'churn_rate':>11} {'flags'}")

    prev_churn_rate = None
    for run in runs:
        flags = []

        total = run["total_customers"]
        failed = run["failed"]
        churn_rate = run["predicted_churn_rate"]

        failure_rate = failed / total if total else 0
        if failure_rate > FAILURE_RATE_ALERT_THRESHOLD:
            flags.append(f"HIGH_FAILURE_RATE({failure_rate:.1%})")

        if prev_churn_rate is not None and churn_rate is not None:
            delta = abs(churn_rate - prev_churn_rate)
            if delta > CHURN_RATE_DRIFT_THRESHOLD:
                flags.append(f"CHURN_RATE_SHIFT(+/-{delta:.3f})")

        prev_churn_rate = churn_rate if churn_rate is not None else prev_churn_rate

        print(
            f"{run['run_timestamp']:<26} {total:>7} {run['scored_successfully']:>7} "
            f"{failed:>7} {str(churn_rate):>11} {', '.join(flags) if flags else '-'}"
        )


if __name__ == "__main__":
    main()
