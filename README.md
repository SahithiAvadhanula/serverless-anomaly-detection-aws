# Serverless Anomaly Detection Pipeline (AWS Lambda + S3 + Scikit-learn)

An AI-ready data pipeline that automatically scores incoming operational metrics for anomalies
the moment they land in S3, using a serverless (Lambda) architecture -- no always-on cluster
required for inference.

This mirrors the AI-ready data preparation and anomaly-detection work of building curated
datasets, feature engineering, and evaluating Scikit-learn models for anomaly detection in
production telecom/operational data.

## Architecture

```
   S3 (raw metrics landing)
        │  ObjectCreated event
        ▼
   ┌─────────────────────┐
   │  AWS Lambda          │  1. load object
   │  (handler.py)        │  2. feature engineering
   │                       │  3. score with trained model
   │                       │  4. write result + alert
   └─────────────────────┘
        │                              │
        ▼                              ▼
   S3 (scored/*.json)           CloudWatch alarm (if anomaly_score > threshold)
```

## What it demonstrates

- **Feature engineering** for time-series operational metrics (rolling mean/std, z-score,
  rate-of-change) built with pandas/NumPy
- **Model training & evaluation** with Scikit-learn (Isolation Forest) including precision/recall
  against labeled synthetic anomalies
- **Serverless inference**: the trained model is packaged as a Lambda-compatible handler that
  scores new data on arrival, with no persistent compute
- **Model validation harness** — a repeatable evaluation script so retrained models are checked
  against a held-out set before being promoted
- Infra defined as code (`infra/template.yaml`, AWS SAM) for S3 trigger + Lambda + CloudWatch alarm

## Repo layout

```
src/
  train_model.py        # trains + evaluates an Isolation Forest on synthetic metrics, saves model.pkl
  features.py            # shared feature engineering (rolling stats, z-scores)
  lambda_handler.py       # AWS Lambda entry point: load -> featurize -> score -> alert
  generate_metrics.py     # synthetic operational-metrics generator (with injected anomalies)
infra/
  template.yaml           # AWS SAM template: S3 bucket, Lambda, trigger, CloudWatch alarm
requirements.txt
```

## Running locally

```bash
pip install -r requirements.txt
python src/generate_metrics.py          # creates data/metrics.csv with labeled anomalies
python src/train_model.py               # trains model, prints precision/recall, saves model.pkl
python src/lambda_handler.py --local data/metrics.csv   # runs the handler outside Lambda for testing
```

## Deploying to AWS

```bash
sam build
sam deploy --guided
```

`infra/template.yaml` wires an S3 bucket's `ObjectCreated` event directly to the Lambda function
and creates a CloudWatch alarm that fires when the anomaly rate in a batch exceeds a threshold —
the same alerting/observability pattern used for production data-quality monitoring.

## Tech
Python, Scikit-learn, pandas, NumPy, AWS Lambda, AWS S3, AWS SAM, CloudWatch
