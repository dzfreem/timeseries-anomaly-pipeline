import math, statistics
from typing import Any, Dict, List, Optional, Sequence


def _to_valid_float(val: Optional[float]) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num

def rolling_mean_forecast(
    values: Sequence[Optional[float]], 
    window: int,
    min_periods: Optional[int] = None,
) -> List[Optional[float]]:
    """Compute a trailing rolling mean forecast for each point in a series.
    Returns 'None' until at leas"""
    if window < 1:
        raise ValueError("window must be >= 1")
    effective_min = window if min_periods is None else min_periods
    if effective_min < 1 or effective_min > window:
        raise ValueError("min_periods must be between 1 and window")

    forecasts: List[Optional[float]] = []
    history: List[float] = []

    for raw in values:
        num = _to_valid_float(raw)
        if num is not None:
            history.append(num)
            if len(history) > window:
                history.pop(0)

        if len(history) >= effective_min:
            forecasts.append(sum(history) / len(history))
        else:
            forecasts.append(None)

    return forecasts

def ema_forecast(
    values: Sequence[Optional[float]],
    alpha: float = 0.2,
) -> List[Optional[float]]:
    """Compute an ExponentialSeeds on the first valid observation and 
    carries the last EMA forward if an invalid/missing value appears.
    """
    if not (0.0 < alpha <= 1.0) or math.isnan(alpha):
        raise ValueError("alpha must be in (0,1]")

    forecasts: List[Optional[float]] = []
    ema: Optional[float] = None

    for raw in values:
        num = _to_valid_float(raw)
        if num is None:
            forecasts.append(ema)
            continue

        if ema is None: 
            ema = num
        else:
            ema = alpha * num + (1 - alpha) * ema

        forecasts.append(ema)

    return forecasts

def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))

def rolling_zscore_anomalies(
    values: Sequence[Optional[float]],
    window: int = 24,
    threshold: float = 2.5,
    min_periods: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Detect anomalies using a trailing rolling mean and population/sample std dev."""
    if window < 1:
        raise ValueError("window must be >= 1")
    if threshold <= 0 or math.isnan(threshold) or math.isinf(threshold):
        raise ValueError("threshold must be a positive finite number")

    effective_min = window if min_periods is None else min_periods
    if effective_min < 2 or effective_min > window:
        raise ValueError("min_periods must be between 2 and window")

    results: List[Dict[str, Any]] = []
    history: List[float] = []

    for raw in values:
        num = _to_valid_float(raw)
        if num is None:
            results.append({"score": None, "is_anomaly": False, "baseline": None})
            continue

        history.append(num)
        if len(history) > window:
            history.pop(0)

        if len(history) < effective_min:
            results.append({"score": None, "is_anomaly": False, "baseline": None})
            continue

        mean = sum(history) / len(history)
        variance = sum((x - mean) ** 2 for x in history) / len(history)
        std = math.sqrt(variance)

        if std == 0.0:
            results.append({"score": None, "is_anomaly": False, "baseline": mean})
            continue

        score = (num - mean) / std
        results.append(
            {
                "score": score,
                "is_anomaly": abs(score) >= threshold,
                "baseline": mean,
            }
        )

    return results


def rolling_mad_anomalies(
    values: Sequence[Optional[float]],
    window: int = 24,
    threshold: float = 3.5,
    min_periods: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Detect anomalies using trailing rolling median and scaled MAD (1.4826 * MAD)."""
    if window < 1:
        raise ValueError("window must be >= 1")
    if threshold <= 0 or math.isnan(threshold) or math.isinf(threshold):
        raise ValueError("threshold must be a positive finite number")

    effective_min = window if min_periods is None else min_periods
    if effective_min < 1 or effective_min > window:
        raise ValueError("min_periods must be between 1 and window")

    mad_scale = 1.4826
    results: List[Dict[str, Any]] = []
    history: List[float] = []

    for raw in values:
        num = _to_valid_float(raw)
        if num is None:
            results.append({"score": None, "is_anomaly": False, "baseline": None})
            continue

        history.append(num)
        if len(history) > window:
            history.pop(0)

        if len(history) < effective_min:
            results.append({"score": None, "is_anomaly": False, "baseline": None})
            continue

        med = _median(history)
        abs_devs = [abs(x - med) for x in history]
        mad = _median(abs_devs)
        scaled_mad = mad_scale * mad

        if scaled_mad == 0.0:
            results.append({"score": None, "is_anomaly": False, "baseline": med})
            continue

        score = (num - med) / scaled_mad
        results.append(
            {
                "score": score,
                "is_anomaly": abs(score) >= threshold,
                "baseline": med,
            }
        )

    return results

def mean_absolute_error(
    actuals: Sequence[Optional[float]],
    forecasts: Sequence[Optional[float]],
) -> Optional[float]:
    """Compute Mean Absolute Error (MAE) across aligned valid pairs"""
    if len(actuals) != len(forecasts):
        raise ValueError("actuals and forecasts must have the same length")

    errors: List[float] = []
    for raw_actual, raw_pred in zip(actuals, forecasts):
        actual = _to_valid_float(raw_actual)
        pred = _to_valid_float(raw_pred)
        if actual is None or pred is None:
            continue
        errors.append(abs(actual - pred))

    if not errors:
        return None

    return sum(errors) / len(errors)

def evaluate_chronological_mae(
    values: Sequence[Optional[float]],
    train_ratio: float = 0.8,
    forecast_fn=rolling_mean_forecast,
    **forecast_kwargs: Any,
) -> Dict[str, Any]:
    """Evaluate a baseline forecast function on a chronological test split.
    
    Generates forecasts across the full series using 'forecast_fn' (which 
    only uses trailing observations), then computes MAE on the held-out test slice
    '[split_idx:]' so there is no look-ahead leakage.
    """
    if not (0.0 < train_ratio < 1.0) or math.isnan(train_ratio):
        raise ValueError("train_ratio must be strictly between 0 and 1")
    if len(values) < 2:
        raise ValueError("values must contain at least 2 observations")

    split_idx = max(1, min(len(values) - 1, int(len(values) * train_ratio)))
    forecasts = forecast_fn(values, **forecast_kwargs)
    
    test_actuals = values[split_idx:]
    test_forecasts = forecasts[split_idx:]
    mae = mean_absolute_error(test_actuals, test_forecasts)

    paired_count = sum(
        1 
        for a, f in zip(test_actuals, test_forecasts)
        if _to_valid_float(a) is not None and _to_valid_float(f) is not None
    )

    return {
        "split_idx": split_idx,
        "train_count": split_idx,
        "test_count": len(values) - split_idx,
        "evaluated_count": paired_count,
        "mae": mae,
    }