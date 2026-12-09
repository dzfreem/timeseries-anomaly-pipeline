from datetime import datetime
from typing import Optional

import streamlit as st

from src.analytics import (
    ema_forecast,
    evaluate_chronological_mae,
    rolling_mad_anomalies,
    rolling_mean_forecast,
    rolling_zscore_anomalies,
)
from src.db import get_connection, init_db

def _parse_ts(ts: str) -> datetime:
    return datetime.fromisoformat(ts)

@st.cache_data(show_spinner=False)
def load_series(db_path: str, series_id: str) -> tuple[list[str], list[float]]:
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
    values = [float(row["value"]) for row in rows]
    return timestamps, values

def _fmt_metric(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.4f}"

def main() -> None:
    st.set_page_config(
        page_title="Time-Series Forecast & Anomaly Explorer",
        layout="wide",
    )
    st.title("Time-Series Forecast & Anomaly Explorer")

    db_path = "data/pipeline.sqlite"
    series_id = "open_meteo_morgantown_temp_c"

    timestamps, values = load_series(db_path, series_id)
    if not values:
        st.warning(
            f"No observations found for `{series_id}` in `{db_path}`."
            "Run `python3 -m run_ingest` first."
        )
        return

    st.sidebar.header("Controls")
    detector = st.sidebar.selectbox(
        "Anomaly Dectector",
        options=["Rolling Z-Score", "Rolling MAD"],
        index=0,
    )
    window = st.sidebar.slider("Rolling Window", min_value=3, max_value=72, value=24, step=1)
    default_thresh = 2.5 if detector == "Rolling Z-Score" else 3.5
    threshold = st.sidebar.slider(
        "Anomaly Threshold",
        min_value=0.5,
        max_value=8.0,
        value=default_thresh,
        step=0.1,
    )
    min_periods = st.sidebar.slider(
        "Min Periods (Warm-up)",
        min_value=2,
        max_value=window,
        value=min(6,window),
        step=1,
    )
    forecast_model = st.sidebar.selectbox(
        "Forecast model (MAE Eval)",
        options=["EMA", "Rolling Mean"],
        index=0,
    )
    ema_alpha = st.sidebar.slider(
        "EMA Alpha",
        min_value=0.05,
        max_value=1.0,
        value=0.2,
        step=0.05,
    )

    if detector == "Rolling Z-Score":
        anomaly_rows = rolling_zscore_anomalies(
            values,
            window=window,
            threshold=threshold,
            min_periods=min_periods,
        )
        baseline_label = "Rolling Mean Baseline"
    else:
        anomaly_rows = rolling_mad_anomalies(
            values,
            window=window,
            threshold=threshold,
            min_periods=min_periods,
        )
        baseline_label = "Rolling Median Baseline"

    if forecast_model == "EMA":
        mae_report = evaluate_chronological_mae(
            values,
            train_ratio=0.8,
            forecast_fn=ema_forecast,
            alpha=ema_alpha,
        )
    else:
        mae_report = evaluate_chronological_mae(
            values,
            train_ratio=0.8,
            forecast_fn=rolling_mean_forecast,
            window=window,
            min_periods=min(min_periods, window),
        )

    flagged = [
        {
            "timestamp_utc": timestamps[i],
            "value": values[i],
            "baseline": item["baseline"],
            "score": item["score"],
        }
        for i, item in enumerate(anomaly_rows)
        if item["is_anomaly"]
    ]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Observations", len(values))
    col2.metric("Flagged Anomalies", len(values))
    col3.metric(f"{forecast_model} MAE (80/20)", _fmt_metric(mae_report["mae"]))
    col4.metric(
        "Evaluated Test Points",
        f"{mae_report['evaluated_count']}/{mae_report['test_count']}",
    )

    st.caption(f"Series: `{series_id}` | Range: `{timestamps[0]}` + `{timestamps[-1]}`")

    chart_data = [
        {
            "timestamp": _parse_ts(timestamps[i]),
            "Actual": values[i],
            baseline_label: anomaly_rows[i]["baseline"],
            "Anomaly": values[i] if anomaly_rows[i]["is_anomaly"] else None,
        }
        for i in range(len(values))
    ]
    st.line_chart(
        chart_data,
        x="timestamp",
        y=["Actual", baseline_label, "Anomaly"],
        color=["#1f77b4", "#ff7f0e", "#d62728"]
    )

    st.subheader("Flagged Anomalies")
    if not flagged:
        st.info("No anomalies flagged at the current window and threshold.")
    else:
        st.dataframe(flagged, use_container_width=True)

if __name__ == "__main__":
    main()
    