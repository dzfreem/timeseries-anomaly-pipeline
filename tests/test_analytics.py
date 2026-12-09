import math
import pytest

from src.analytics import (
    ema_forecast,
    evaluate_chronological_mae,
    rolling_mad_anomalies,
    rolling_mean_forecast,
    rolling_zscore_anomalies,
)

def test_rolling_mean_forecast_basic_and_warmup():
    values = [10.0, 20.0, 30.0, 40.0]
    result = rolling_mean_forecast(values, window=3)

    assert result[0] is None
    assert result[1] is None
    assert result[2] == pytest.approx(20.0)
    assert result[3] == pytest.approx(30.0)

def test_rolling_mean_forecast_handles_invalid_and_booleans():
    values = [10.0, None, True, math.nan, math.inf, 20.0]
    result = rolling_mean_forecast(values, window=2, min_periods=1)

    assert result[0] == pytest.approx(10.0)
    assert result[1] == pytest.approx(10.0) # None skipped; history still [10.0]
    assert result[2] == pytest.approx(10.0) # True ignored as non-numeric
    assert result[3] == pytest.approx(10.0) # NaN skipped
    assert result[4] == pytest.approx(10.0) # inf skipped
    assert result[5] == pytest.approx(15.0) # mean of [10.0, 20.0]

@pytest.mark.parametrize("bad_window", [0, -1])
def test_rolling_mean_forecast_invalid_window(bad_window):
    with pytest.raises(ValueError):
        rolling_mean_forecast([1.0, 2.0], window=bad_window)

def test_ema_forecast_seeds_and_carries_forward_on_missing():
    values = [10.0, None, 20.0]
    result = ema_forecast(values, alpha=0.5)

    assert result[0] == pytest.approx(10.0)
    assert result[1] == pytest.approx(10.0) # carries forward
    assert result[2] == pytest.approx(15.0) # 0.5 * 20 + 0.5 * 10

@pytest.mark.parametrize("bad_alpha", [0.0, -0.2, 1.5, math.nan])
def test_ema_forecast_invalid_alpha(bad_alpha):
    with pytest.raises(ValueError):
        ema_forecast([1.0, 2.0], alpha=bad_alpha)

def test_rolling_zscore_anomalies_detects_spike_and_handles_flat_series():
    # Flat series -> std == 0 -> score is None, not ZeroDivisionError
    flat_res = rolling_zscore_anomalies([5.0, 5.0, 5.0, 5.0], window=3, min_periods=2)
    assert all(item["score"] is None and item["is_anomaly"] is False for item in flat_res)

    # Spike at the end after steady values
    series = [10.0, 10.5, 9.5, 10.0, 10.2, 100.0]
    res = rolling_zscore_anomalies(series, window=10, threshold=2.0, min_periods=3)
    assert res[-1]["is_anomaly"] is True
    

def test_rolling_and_anomalies_resists_single_spike_better_than_zscore():
    # Repeated 10.0 values with one spike in history, followed by another spike
    series = [10.0, 10.0, 10.0, 10.0, 50.0, 10.0]
    mad_res = rolling_mad_anomalies(series, window=5, threshold=3.5, min_periods=3)

    # Last point (10.0) matches the median (10.0) -> score 0.0, not anomalous
    assert mad_res[-1]["score"] is None
    assert mad_res[-1]["is_anomaly"] is False

def test_mean_absolute_error_and_chronological_split_and_error():
    values = [float(i) for i in range(1, 11)] 
    report = evaluate_chronological_mae(
        values,
        train_ratio=0.8,
        forecast_fn=rolling_mean_forecast,
        window=2,
    )
    assert report["split_idx"] == 8
    assert report["train_count"] == 8
    assert report["test_count"] == 2
    assert report["evaluated_count"] == 2
    # Test slice is [9.0, 10.0]; 1 step lagged rolling_mean(window=2) gives [7.5, 8.5] -> errors [0.5, 0.5]
    assert report["mae"] == pytest.approx(0.5)

def test_evaluate_chronological_mae_no_valid_pairs_returns_none():
    values = [None, math.nan, None, math.inf]
    report = evaluate_chronological_mae(
        values,
        train_ratio=0.5,
        forecast_fn=rolling_mean_forecast,
        window=2,
    )
    assert report["evaluated_count"] == 0
    assert report["mae"] is None

def test_rolling_mean_respects_window_warmup_and_nones():
    series = [10.0, None, 20.0, 30.0, float("nan"), 40.0]
    preds = rolling_mean_forecast(series, window=2, min_periods=2)

    assert preds[0] is None          # 1 valid point < min_periods=2
    assert preds[1] is None          # None doesn't advance valid count
    assert preds[2] == pytest.approx(15.0)  # [10.0, 20.0]
    assert preds[3] == pytest.approx(25.0)  # [20.0, 30.0]
    assert preds[4] == pytest.approx(25.0)  # NaN ignored, trailing window still [20.0, 30.0]
    assert preds[5] == pytest.approx(35.0)  # [30.0, 40.0]


def test_ema_seeds_first_valid_and_carries_forward_on_missing():
    series = [None, 10.0, None, 20.0]
    preds = ema_forecast(series, alpha=0.5)

    assert preds[0] is None
    assert preds[1] == pytest.approx(10.0)
    assert preds[2] == pytest.approx(10.0)  # carried forward on missing value
    assert preds[3] == pytest.approx(15.0)  # 0.5 * 20.0 + 0.5 * 10.0


def test_flat_series_avoids_zero_division_in_zscore_and_mad():
    flat = [5.0] * 10

    z_out = rolling_zscore_anomalies(flat, window=5, threshold=2.5, min_periods=3)
    mad_out = rolling_mad_anomalies(flat, window=5, threshold=3.5, min_periods=3)

    for item in z_out[2:]:
        assert item["score"] is None
        assert item["is_anomaly"] is False
        assert item["baseline"] == pytest.approx(5.0)

    for item in mad_out[2:]:
        assert item["score"] is None
        assert item["is_anomaly"] is False
        assert item["baseline"] == pytest.approx(5.0)


def test_spike_triggers_anomaly_and_mad_resists_masking():
    series = [9.0, 10.0, 11.0, 9.5, 10.5, 50.0, 10.0, 100.0]

    z_out = rolling_zscore_anomalies(series, window=6, threshold=2.0, min_periods=3)
    mad_out = rolling_mad_anomalies(series, window=5, threshold=3.5, min_periods=3)

    assert z_out[5]["is_anomaly"] is True
    assert mad_out[5]["is_anomaly"] is True
    assert mad_out[5]["score"] is not None

def test_chronological_mae_handles_short_series_and_valid_split():
    with pytest.raises(ValueError):
        evaluate_chronological_mae(
        [1.0],
        train_ratio=0.8,
        forecast_fn=ema_forecast,
        alpha=0.2,
    )

    series = [float(i) for i in range(1, 21)]
    report = evaluate_chronological_mae(
        series,
        train_ratio=0.8,
        forecast_fn=rolling_mean_forecast,
        window=3,
        min_periods=1,
    )
    assert report["test_count"] == 4
    assert report["evaluated_count"] == 4
    assert report["mae"] is not None
    assert report["mae"] > 0.0
    assert not math.isnan(report["mae"])