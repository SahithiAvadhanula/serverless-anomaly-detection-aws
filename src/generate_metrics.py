"""
Generates synthetic operational time-series metrics (e.g. request latency for a fleet of
services) with injected anomalies, plus a ground-truth label, so the model's precision/recall
can be evaluated honestly rather than eyeballed.
"""
import numpy as np
import pandas as pd


def generate_metrics(
    n_services: int = 5,
    n_points_per_service: int = 500,
    anomaly_rate: float = 0.03,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for service_idx in range(n_services):
        service_id = f"svc-{service_idx:02d}"
        baseline = rng.uniform(40, 120)  # each service has its own normal latency baseline
        timestamps = pd.date_range("2026-01-01", periods=n_points_per_service, freq="5min")

        values = rng.normal(loc=baseline, scale=baseline * 0.08, size=n_points_per_service)
        is_anomaly = rng.random(n_points_per_service) < anomaly_rate

        # inject anomalies: latency spikes of 4-10x baseline
        spike_multiplier = rng.uniform(4, 10, size=n_points_per_service)
        values = np.where(is_anomaly, values * spike_multiplier, values)

        for ts, val, anom in zip(timestamps, values, is_anomaly):
            rows.append(
                {
                    "service_id": service_id,
                    "timestamp": ts,
                    "latency_ms": round(max(val, 1.0), 2),
                    "is_anomaly": bool(anom),
                }
            )

    return pd.DataFrame(rows).sort_values(["service_id", "timestamp"]).reset_index(drop=True)


if __name__ == "__main__":
    import pathlib

    df = generate_metrics()
    out_dir = pathlib.Path("data")
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "metrics.csv", index=False)
    print(f"[generate_metrics] wrote {len(df)} rows to data/metrics.csv "
          f"({df['is_anomaly'].sum()} labeled anomalies)")
