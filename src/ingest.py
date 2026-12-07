from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Tuple
import requests

def parse_utc_iso(raw_ts: str) -> str:
    """Normalize an ISO timestamp string to a canonical UTC ISO-8601 string."""
    dt = datetime.fromisoformat(raw_ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    
    return dt.isoformat()

def validate_and_normalize_records(
    series_id: str,
    timestamps: List[str],
    values: List[Any],
    unit: str | None,
    ingested_at_utc: str,        
) -> Tuple[List[Tuple[str, str, float, str | None, str]], int]:
    """Return valid rows and a count of skipped/invalid records."""
    if len(timestamps) != len(values):
        raise ValueError("Timestamps and values must have the same length.")

    valid_rows: List[Tuple[str, str, float, str | None, str]] = []
    skipped = 0

    for raw_ts, raw_val in zip(timestamps, values):
        if raw_val is None or isinstance(raw_val, bool):
            skipped += 1
            continue
        try:
            num_val = float(raw_val)
            ts_utc = parse_utc_iso(raw_ts)
        except (TypeError, ValueError):
            skipped += 1
            continue

        if math.isnan(num_val) or math.isinf(num_val):
            skipped += 1
            continue

        valid_rows.append((series_id, ts_utc, num_val, unit, ingested_at_utc))

    return valid_rows, skipped

def fetch_open_meteo_hourly(
    latitude: float,
    longitude: float,
    hourly_var: str = "temperature_2m",
    past_days: int= 14,
    timeout_sec: int = 15,
) -> Dict[str, Any]:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": hourly_var,
        "past_days": past_days,
        "forecast_days": 1,
        "timezone": "UTC",
    }
    response = requests.get(url, params=params, timeout=timeout_sec)
    response.raise_for_status()
    return response.json()