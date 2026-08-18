"""
AWS Lambda entry point. Triggered by an S3 ObjectCreated event on the raw-metrics bucket:
loads the new file, engineers features, scores it with the trained Isolation Forest, writes
the scored output back to S3, and raises a CloudWatch metric that the alarm in
infra/template.yaml watches.

Can also be run locally (outside Lambda) for testing with `--local <path>`.
"""
import argparse
import io
import json
import os

import boto3
import joblib
import pandas as pd

from features import FEATURE_COLUMNS, build_features

MODEL_PATH = os.environ.get("MODEL_PATH", "data/model.pkl")
OUTPUT_BUCKET = os.environ.get("OUTPUT_BUCKET", "")
ANOMALY_RATE_ALARM_THRESHOLD = float(os.environ.get("ANOMALY_RATE_ALARM_THRESHOLD", "0.10"))

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    model = _get_model()
    featurized = build_features(df)
    predictions = model.predict(featurized[FEATURE_COLUMNS])
    featurized["is_anomaly_predicted"] = predictions == -1
    featurized["anomaly_score"] = -model.score_samples(featurized[FEATURE_COLUMNS])  # higher = more anomalous
    return featurized


def lambda_handler(event, context):
    s3 = boto3.client("s3")
    cloudwatch = boto3.client("cloudwatch")

    results_summary = []

    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]

        obj = s3.get_object(Bucket=bucket, Key=key)
        df = pd.read_csv(io.BytesIO(obj["Body"].read()), parse_dates=["timestamp"])

        scored = score_dataframe(df)
        anomaly_rate = scored["is_anomaly_predicted"].mean()

        if OUTPUT_BUCKET:
            out_key = f"scored/{key.split('/')[-1]}"
            s3.put_object(
                Bucket=OUTPUT_BUCKET,
                Key=out_key,
                Body=scored.to_csv(index=False).encode("utf-8"),
            )

        cloudwatch.put_metric_data(
            Namespace="DataPipeline/AnomalyDetection",
            MetricData=[{"MetricName": "AnomalyRate", "Value": float(anomaly_rate), "Unit": "None"}],
        )

        results_summary.append(
            {"source_key": key, "rows_scored": len(scored), "anomaly_rate": round(float(anomaly_rate), 4)}
        )

    return {"statusCode": 200, "body": json.dumps(results_summary)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", help="Path to a local CSV to score outside of Lambda/S3")
    args = parser.parse_args()

    if args.local:
        df = pd.read_csv(args.local, parse_dates=["timestamp"])
        scored = score_dataframe(df)
        rate = scored["is_anomaly_predicted"].mean()
        print(f"[lambda_handler:local] scored {len(scored)} rows, predicted anomaly rate={rate:.3f}")
        print(scored[scored["is_anomaly_predicted"]][["service_id", "timestamp", "latency_ms", "anomaly_score"]].head(10))
