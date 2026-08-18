"""
Trains an Isolation Forest anomaly detector on engineered features and evaluates it against
the labeled synthetic anomalies -- a repeatable validation harness so a retrained model is
checked before it's promoted to the Lambda deployment package.
"""
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from features import FEATURE_COLUMNS, build_features


def train(data_path: str = "data/metrics.csv", model_out: str = "data/model.pkl", contamination: float = 0.03):
    df = pd.read_csv(data_path, parse_dates=["timestamp"])
    df = build_features(df)

    train_df, test_df = train_test_split(df, test_size=0.25, random_state=42, stratify=df["is_anomaly"])

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    model.fit(train_df[FEATURE_COLUMNS])

    # IsolationForest outputs -1 for anomaly, 1 for normal; map to boolean to match labels
    raw_preds = model.predict(test_df[FEATURE_COLUMNS])
    pred_anomaly = raw_preds == -1

    precision, recall, f1, _ = precision_recall_fscore_support(
        test_df["is_anomaly"], pred_anomaly, average="binary", zero_division=0
    )
    print(f"[train_model] precision={precision:.3f} recall={recall:.3f} f1={f1:.3f}")
    print(classification_report(test_df["is_anomaly"], pred_anomaly, target_names=["normal", "anomaly"]))

    joblib.dump(model, model_out)
    print(f"[train_model] saved model to {model_out}")
    return model


if __name__ == "__main__":
    train()
