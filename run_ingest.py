from datetime import datetime, timezone

from src.db import get_connection, init_db, upsert_observations
from src.ingest import fetch_open_meteo_hourly, validate_and_normalize_records

def main() -> None:
    db_path = "data/pipline.sqlite"
    series_id = "open_meteo_morgantown_temp_c"
    hourly_var = "temperature_2m"
    latitude = 39.6295
    longitude = -79.9559

    conn = get_connection(db_path)
    init_db(conn)

    payload = fetch_open_meteo_hourly(
        latitude=latitude, 
        longitude=longitude, 
        hourly_var=hourly_var,
        past_days=14,
    )
    hourly = payload["hourly"]
    unit = payload.get("hourly_units", {}).get(hourly_var)
    ingested_at_utc = datetime.now(timezone.utc).isoformat()

    valid_rows, skipped = validate_and_normalize_records(
        series_id=series_id,
        timestamps=hourly["time"],
        values=hourly[hourly_var],
        unit=unit,
        ingested_at_utc=ingested_at_utc,
    )

    inserted = upsert_observations(conn, valid_rows)
    total_rows = conn.execute(
        "SELECT COUNT(*) AS cnt FROM observations WHERE series_id = ?",
        (series_id,), 
    ).fetchone()["cnt"]

    print(
        f"Valid: {len(valid_rows)} | Skipped: {skipped} | "
        f"Newly inserted: {inserted} | Total stored for {series_id}: {total_rows}"
    )

if __name__ == "__main__":
    main()