from typing import Optional

from src.analytics import (
    ema_forecast,
    evaluate_chronological_mae,
    rolling_mad_anomalies,
    rolling_mean_forecast,
    rolling_zscore_anomalies,
)
from src.db import get_connection, init_db

def load_series_values(db_path: str, series_id: str) -> tuple[list[str], list[float]]:
    conn = get_connection(db_path)
    init_db(conn)
    rows = conn.execute(
        """
        SELECT timestamp_utc, value
        FROM observations
        WHERE series_id = ?
        ORDER BY timestamp_utc ASC
        """,
        (series_id,),
    ).fetchall()
    conn.close()

    timestamps = [row["timestamp_utc"] for row in rows]
    values = [row["value"] for row in rows]
    return timestamps, values

def main() -> None:
    db_path = "data/pipeline.sqlite"
    series_id = "open_meteo_morgantown_temp_c"

    timestamps, values = load_series_values(db_path, series_id)
    if not values:
        print(f"No observations found for series id={series_id!r} in {db_path}.")
        return

    print(f"Series: {series_id} ({len(values)} points, {timestamps[0]} -> {timestamps[-1]})")

    rolling_mae = evaluate_chronological_mae(
        values,
        train_ratio=0.8,
        forecast_fn=rolling_mean_forecast,
        window=24,
        min_periods=1,
    )
    ema_mae = evaluate_chronological_mae(
        values,
        train_ratio=0.8,
        forecast_fn=ema_forecast,
        alpha=0.2,
    )

    print(
        f"Rolling Mean (w=24) MAE: {rolling_mae['mae']:.4f} "
        f"(evaluated={rolling_mae['evaluated_count']}/{rolling_mae['test_count']})"
    )
    print(
        f"EMA (alpha=0.2) MAE:   {ema_mae['mae']:.4f} "
        f"(evaluated={ema_mae['evaluated_count']}/{ema_mae['test_count']})"
    )

    z_results = rolling_zscore_anomalies(values, window=24, threshold=2.5, min_periods=6)
    mad_results = rolling_mad_anomalies(values, window=24, threshold=3.5, min_periods=6)

    z_anomalies = [
        (timestamps[i], values[i], item["score"], item["baseline"])
        for i, item in enumerate(z_results)
        if item["is_anomaly"]
    ]
    mad_anomalies = [
        (timestamps[i], values[i], item["score"], item["baseline"])
        for i, item in enumerate(mad_results)
        if item["is_anomaly"]
    ]

    print(f"Rolling Z-Score anomalies (|z| >= 2.5): {len(z_anomalies)}")
    for ts, val, score, base in z_anomalies[:5]:
        print(f"   [Z]   {ts} | val={val:.2f} | base={base:.2f} | score={score:.2f}")

    print(f"Rolling MAD anomalies (|mod_z| >= 3.5): {len(mad_anomalies)}")
    for ts, val, score, base in mad_anomalies[:5]:
        print(f"   [MAD] {ts} | val={val:.2f} | base={base:.2f} | score={score:.2f}")


if __name__ == "__main__":
    main()    