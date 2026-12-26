"""Time-series forecasting methods and evaluation helpers for demand planning."""

from importlib import import_module
from numbers import Integral

import numpy as np
import pandas as pd


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_date_order(series):
    """Reject duplicate or out-of-order dates, which would misdate the forecast."""
    index = getattr(series, "index", None)
    if isinstance(index, (pd.DatetimeIndex, pd.PeriodIndex)) and not (
        index.is_unique and index.is_monotonic_increasing
    ):
        raise ValueError("history index must be unique and sorted in chronological order")


def _history(series, steps, nonnegative=False):
    """Validate a univariate history and forecast horizon."""
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("series must be a non-empty, finite, one-dimensional history")
    if nonnegative and (values < 0).any():
        raise ValueError("intermittent-demand methods require non-negative demand")
    _check_date_order(series)
    return values, _positive_int(steps, "steps")


def _smoothing_factor(value, name):
    if not np.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1]")
    return float(value)


def _format_forecast(series, values):
    """Extend a regular pandas time index; otherwise use positional indexing."""
    if not isinstance(series, pd.Series):
        return np.asarray(values, dtype=float)

    index = series.index
    steps = len(values)
    if isinstance(index, pd.PeriodIndex):
        future = pd.period_range(index[-1] + 1, periods=steps, freq=index.freq, name=index.name)
    elif isinstance(index, pd.DatetimeIndex) and (
        freq := index.freq or index.inferred_freq
    ) is not None:
        future = pd.date_range(index[-1], periods=steps + 1, freq=freq, name=index.name)[1:]
    elif isinstance(index, pd.RangeIndex):
        start = index[-1] + index.step
        future = pd.RangeIndex(start, start + steps * index.step, index.step, name=index.name)
    else:
        future = pd.RangeIndex(len(series), len(series) + steps)
    return pd.Series(values, index=future, name=series.name, dtype=float)


def _paired(actual, forecast):
    """Return both inputs as flat arrays of equal length, matched by position."""
    actual = np.asarray(actual, dtype=float).ravel()
    forecast = np.asarray(forecast, dtype=float).ravel()
    if actual.size == 0 or actual.size != forecast.size:
        raise ValueError(
            f"need equal, non-zero lengths, got {actual.size} and {forecast.size}"
        )
    if not (np.isfinite(actual).all() and np.isfinite(forecast).all()):
        raise ValueError("actual and forecast must not contain missing values")
    return actual, forecast


def wmape(actual, forecast):
    """Total absolute error as a percentage of total actuals."""
    actual, forecast = _paired(actual, forecast)
    total = np.abs(actual).sum()
    if total == 0:
        raise ValueError("wmape is undefined when every actual is zero")
    return float(np.abs(actual - forecast).sum() / total * 100)


def rmse(actual, forecast):
    """Root mean squared error, in the units of the data."""
    actual, forecast = _paired(actual, forecast)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def bias(actual, forecast):
    """Net error as a percentage of total actuals. Positive means too low."""
    actual, forecast = _paired(actual, forecast)
    total = np.abs(actual).sum()
    if total == 0:
        raise ValueError("bias is undefined when every actual is zero")
    return float((actual - forecast).sum() / total * 100)


def is_stationary(series, alpha=0.05):
    """Augmented Dickey-Fuller test. True when a unit root is rejected."""
    from statsmodels.tsa.stattools import adfuller

    result = adfuller(pd.Series(series).dropna(), autolag="AIC", result_object=True)
    return bool(result.pvalue <= alpha)


def split(data, test_size):
    """Hold out the last `test_size` rows, keeping time order."""
    if not 0 < test_size < len(data):
        raise ValueError("test_size must be between 1 and len(data) - 1")
    return data.iloc[:-test_size], data.iloc[-test_size:]


def naive(series, steps):
    """Repeat the last observed value throughout the forecast horizon."""
    values, steps = _history(series, steps)
    return _format_forecast(series, np.full(steps, values[-1]))


def seasonal_naive(series, steps, period):
    """Repeat the last complete seasonal cycle (e.g., 12 months)."""
    values, steps = _history(series, steps)
    period = _positive_int(period, "period")
    if period > len(values):
        raise ValueError("period must not exceed the history length")
    return _format_forecast(series, np.resize(values[-period:], steps))


def moving_average(series, steps, window):
    """Use the mean of the latest `window` observations for every future step."""
    values, steps = _history(series, steps)
    window = _positive_int(window, "window")
    if window > len(values):
        raise ValueError("window must not exceed the history length")
    return _format_forecast(series, np.full(steps, values[-window:].mean()))


def simple_exp_smoothing(series, steps, alpha=None):
    """Forecast a level with no explicit trend or seasonality; fit alpha by default."""
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    _, steps = _history(series, steps)
    if alpha is not None:
        alpha = _smoothing_factor(alpha, "alpha")
    model = SimpleExpSmoothing(series, initialization_method="estimated")
    return model.fit(smoothing_level=alpha).forecast(steps)


def holt(series, steps, damped=True):
    """Forecast a changing level and linear trend, optionally damped."""
    from statsmodels.tsa.holtwinters import Holt

    _, steps = _history(series, steps)
    model = Holt(series, damped_trend=damped, initialization_method="estimated")
    return model.fit().forecast(steps)


def holt_winters(series, steps, period, trend="add", seasonal="add"):
    """Forecast `steps` ahead with Holt-Winters smoothing."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    _check_date_order(series)
    model = ExponentialSmoothing(
        series, trend=trend, seasonal=seasonal, seasonal_periods=period
    )
    return model.fit().forecast(steps)


def sarimax(series, steps, order, seasonal_order=(0, 0, 0, 0),
            exog=None, future_exog=None):
    """Forecast `steps` ahead. `exog` adds outside drivers such as holidays."""
    if (exog is None) != (future_exog is None):
        raise ValueError("pass exog and future_exog together")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    _check_date_order(series)
    model = SARIMAX(series, exog=exog, order=order, seasonal_order=seasonal_order)
    return model.fit(disp=False).forecast(steps, exog=future_exog)


def croston(series, steps, alpha=0.1, bias_corrected=True):
    """Classic Croston or its SBA bias correction for intermittent demand."""
    values, steps = _history(series, steps, nonnegative=True)
    alpha = _smoothing_factor(alpha, "alpha")
    events = np.flatnonzero(values > 0)
    rate = 0.0
    if events.size:
        previous = events[0]
        size = values[previous]
        interval = float(previous + 1)
        for current in events[1:]:
            size += alpha * (values[current] - size)
            interval += alpha * (current - previous - interval)
            previous = current
        rate = size / interval
        if bias_corrected:
            rate *= 1 - alpha / 2
    return _format_forecast(series, np.full(steps, rate))


def tsb(series, steps, alpha=0.1, beta=0.1):
    """Teunter-Syntetos-Babai forecast: smooth demand size and occurrence separately."""
    values, steps = _history(series, steps, nonnegative=True)
    alpha = _smoothing_factor(alpha, "alpha")
    beta = _smoothing_factor(beta, "beta")
    events = np.flatnonzero(values > 0)
    rate = 0.0
    if events.size:
        first = events[0]
        size = values[first]
        probability = 1.0 / (first + 1)
        for value in values[first + 1:]:
            occurred = float(value > 0)
            probability += beta * (occurred - probability)
            if occurred:
                size += alpha * (value - size)
        rate = size * probability
    return _format_forecast(series, np.full(steps, rate))


def _optional_import(module, name, requirement):
    """Load an advanced backend only when its forecasting method is called."""
    try:
        return getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            f"{name} requires a compatible optional backend. "
            f"Install with: python -m pip install '{requirement}'"
        ) from exc


def _validate_time_index(series):
    if not isinstance(series, (pd.Series, pd.DataFrame)):
        return
    index = series.index
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("history index must be unique and sorted in chronological order")
    if isinstance(index, pd.DatetimeIndex):
        if index.hasnans or (index.freq is None and index.inferred_freq is None):
            raise ValueError("history must have a regular datetime frequency")
    elif isinstance(index, pd.PeriodIndex):
        if index.hasnans or not index.equals(pd.period_range(index[0], periods=len(index), freq=index.freq)):
            raise ValueError("history must have a regular period frequency")


def _advanced_history(series, steps):
    values, steps = _history(series, steps)
    _validate_time_index(series)
    return values, steps


def _checked_forecast(series, predictions, steps):
    values = np.asarray(predictions, dtype=float)
    if values.shape != (steps,) or not np.isfinite(values).all():
        raise ValueError("backend did not return a finite forecast of the requested length")
    return _format_forecast(series, values)


def tbats(series, steps, seasonal_periods, **model_kwargs):
    """Fit StatsForecast AutoTBATS, selecting a TBATS configuration by AIC."""
    values, steps = _advanced_history(series, steps)
    if isinstance(seasonal_periods, Integral):
        seasonal_periods = [seasonal_periods]
    try:
        periods = [_positive_int(period, "seasonal period") for period in seasonal_periods]
    except TypeError as exc:
        raise ValueError("seasonal_periods must be an integer or iterable of integers") from exc
    if not periods or min(periods) < 2 or len(set(periods)) != len(periods):
        raise ValueError("provide distinct seasonal periods of at least 2 observations")
    if len(values) < 2 * max(periods):
        raise ValueError("TBATS requires at least two cycles of the longest seasonal period")
    if (values <= 0).any():
        if model_kwargs.get("use_boxcox") is True:
            raise ValueError("Box-Cox transformation requires strictly positive observations")
        model_kwargs["use_boxcox"] = False
    AutoTBATS = _optional_import("statsforecast.models", "AutoTBATS", "statsforecast>=2.0.3,<3")
    model = AutoTBATS(season_length=periods, **model_kwargs).fit(values)
    return _checked_forecast(series, model.predict(h=steps)["mean"], steps)


def auto_arima(series, steps, period=1, **model_kwargs):
    """Select and fit an ARIMA/SARIMA specification using StatsForecast AutoARIMA."""
    values, steps = _advanced_history(series, steps)
    period = _positive_int(period, "period")
    if period > 1 and len(values) < 2 * period:
        raise ValueError("seasonal AutoARIMA requires at least two seasonal cycles")
    AutoARIMA = _optional_import("statsforecast.models", "AutoARIMA", "statsforecast>=2.0.3,<3")
    model = AutoARIMA(season_length=period, **model_kwargs).fit(values)
    return _checked_forecast(series, model.predict(h=steps)["mean"], steps)


def prophet(series, steps, **model_kwargs):
    """Fit Prophet on a regularly spaced, timezone-naive DatetimeIndex."""
    values, steps = _advanced_history(series, steps)
    if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("Prophet requires a pandas Series with a DatetimeIndex")
    if series.index.tz is not None:
        raise ValueError("Prophet requires timezone-naive timestamps")
    if len(values) < 2:
        raise ValueError("Prophet requires at least two observations")
    Prophet = _optional_import("prophet", "Prophet", "prophet>=1.1.5,<2")
    history = pd.DataFrame({"ds": series.index, "y": values})
    future = _format_forecast(series, np.zeros(steps)).index
    model = Prophet(**model_kwargs).fit(history)
    predictions = model.predict(pd.DataFrame({"ds": future}))
    if not pd.DatetimeIndex(predictions["ds"]).equals(future):
        raise ValueError("Prophet returned unexpected forecast timestamps")
    return _checked_forecast(series, predictions["yhat"], steps)


def _neural_forecast(values, steps, model_name, input_size, max_steps, random_seed, model_kwargs):
    """Train one NeuralForecast model on an aligned matrix of observations."""
    input_size = _positive_int(input_size, "input_size")
    max_steps = _positive_int(max_steps, "max_steps")
    n_obs, n_series = values.shape
    if n_obs < input_size + steps:
        raise ValueError("neural models require at least input_size + steps observations")
    requirement = "neuralforecast>=3.1,<4"
    NeuralForecast = _optional_import("neuralforecast", "NeuralForecast", requirement)
    Model = _optional_import("neuralforecast.models", model_name, requirement)
    options = {
        "accelerator": "cpu", "devices": 1, "logger": False,
        "enable_checkpointing": False, "enable_progress_bar": False,
        "enable_model_summary": False,
        "scaler_type": "identity" if model_name == "TSMixer" else "standard",
        **model_kwargs,
    }
    if model_name == "TSMixer":
        options["n_series"] = n_series
        # The backend's own default (-1) becomes a float step size that current PyTorch
        # rejects. One decay falls after the last step, so the learning rate stays constant.
        options.setdefault("num_lr_decays", 1)
    # Set the alias to keep the point-forecast column consistent across backends.
    options["alias"] = model_name
    model = Model(h=steps, input_size=input_size, max_steps=max_steps,
                  random_seed=random_seed, **options)
    data = pd.DataFrame({
        "unique_id": np.repeat(np.arange(n_series), n_obs),
        "ds": np.tile(np.arange(n_obs), n_series),
        "y": values.T.reshape(-1),
    })
    nf = NeuralForecast(models=[model], freq=1)
    nf.fit(df=data)
    forecast = nf.predict().sort_values(["unique_id", "ds"])
    expected_ids = np.repeat(np.arange(n_series), steps)
    expected_times = np.tile(np.arange(n_obs, n_obs + steps), n_series)
    if (not np.array_equal(forecast["unique_id"], expected_ids)
            or not np.array_equal(forecast["ds"], expected_times)):
        raise ValueError("neural backend returned unexpected forecast IDs or time steps")
    predictions = forecast[model_name].to_numpy(dtype=float).reshape(n_series, steps).T
    if not np.isfinite(predictions).all():
        raise ValueError("neural backend returned nonfinite forecasts")
    return predictions


def nbeats(series, steps, input_size=24, max_steps=100, random_seed=42, **model_kwargs):
    """Train N-BEATS for a single series with a direct multi-step forecast."""
    values, steps = _advanced_history(series, steps)
    predictions = _neural_forecast(values[:, None], steps, "NBEATS", input_size,
                                   max_steps, random_seed, model_kwargs)
    return _checked_forecast(series, predictions[:, 0], steps)


def tsmixer(series, steps, input_size=24, max_steps=100, random_seed=42, **model_kwargs):
    """Train TSMixer on one series or an aligned wide DataFrame of related series."""
    if isinstance(series, pd.DataFrame):
        values = series.to_numpy(dtype=float)
        steps = _positive_int(steps, "steps")
        if not values.size or not np.isfinite(values).all() or not series.columns.is_unique:
            raise ValueError("TSMixer requires finite, nonempty data and unique columns")
        _validate_time_index(series)
    else:
        values, steps = _advanced_history(series, steps)
        values = values[:, None]
    predictions = _neural_forecast(values, steps, "TSMixer", input_size,
                                   max_steps, random_seed, model_kwargs)
    if isinstance(series, pd.DataFrame):
        index = _format_forecast(series.iloc[:, 0], predictions[:, 0]).index
        return pd.DataFrame(predictions, index=index, columns=series.columns)
    return _checked_forecast(series, predictions[:, 0], steps)


def chronos(series, steps, model_id="amazon/chronos-2", device="cpu",
            local_files_only=False, pipeline=None):
    """Zero-shot Chronos-2 inference, returning the 0.5 quantile as a point forecast."""
    values, steps = _advanced_history(series, steps)
    if pipeline is None:
        Chronos2Pipeline = _optional_import("chronos", "Chronos2Pipeline", "chronos-forecasting>=2.0,<3")
        pipeline = Chronos2Pipeline.from_pretrained(model_id, device_map=device,
                                                    local_files_only=local_files_only)
    quantiles, _ = pipeline.predict_quantiles(
        [values.astype(np.float32)], prediction_length=steps, quantile_levels=[0.5]
    )
    median = quantiles[0]
    if hasattr(median, "detach"):
        median = median.detach().cpu().numpy()
    median = np.asarray(median)
    if median.shape != (1, steps, 1):
        raise ValueError("Chronos-2 returned an unexpected quantile forecast shape")
    return _checked_forecast(series, median[0, :, 0], steps)


def score(actual, forecast):
    """All three error measures in one dict."""
    return {
        "wmape": wmape(actual, forecast),
        "rmse": rmse(actual, forecast),
        "bias": bias(actual, forecast),
    }
