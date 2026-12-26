"""Rolling-origin model comparison for the demand forecasting toolkit.

Run ``python benchmark.py --help`` for a reproducible synthetic benchmark, or
import ``rolling_backtest`` to compare models on your own demand history.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping

import numpy as np
import pandas as pd

import forecasting as fc

Forecast = Callable[[pd.Series, int], pd.Series | np.ndarray]


@dataclass(frozen=True)
class DemandCase:
    """A history and its known seasonal structure / optional known calendar."""

    history: pd.Series
    period: int = 12
    seasonal_periods: tuple[int, ...] = (12,)
    known_exog: pd.Series | pd.DataFrame | None = None


@dataclass
class BacktestResult:
    """Leaderboard, per-window diagnostics, and forecast-level evidence."""

    summary: pd.DataFrame
    folds: pd.DataFrame
    predictions: pd.DataFrame
    selection_metric: str
    requested_metric: str
    baseline: str | None

    @property
    def winner(self) -> str | None:
        winners = self.summary.loc[self.summary["rank"].eq(1), "model"]
        return str(winners.iloc[0]) if len(winners) else None


@dataclass
class SuiteResult:
    """Combined benchmark tables for multiple demand cases."""

    summary: pd.DataFrame
    folds: pd.DataFrame
    predictions: pd.DataFrame
    winners: pd.DataFrame

    def save(self, directory):
        """Export the auditable results, including unsuccessful model runs."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("summary", "folds", "predictions", "winners"):
            getattr(self, name).to_csv(directory / f"{name}.csv", index=False)


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _history(series):
    """Require a finite, regular and chronologically ordered univariate series."""
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("history must be a finite, nonempty, one-dimensional series")
    if not isinstance(series, pd.Series):
        return pd.Series(values, name="demand")
    series = pd.Series(values, index=series.index, name=series.name)
    index = series.index
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("history index must be unique and chronological")
    if isinstance(index, pd.DatetimeIndex):
        freq = index.freq or index.inferred_freq
        if freq is None or index.hasnans:
            raise ValueError("history must have a regular datetime frequency")
        series.index = pd.DatetimeIndex(index, freq=freq, name=index.name)
    elif isinstance(index, pd.PeriodIndex):
        if index.hasnans or not index.equals(pd.period_range(index[0], periods=len(index), freq=index.freq)):
            raise ValueError("history must have a regular period frequency")
    elif isinstance(index, pd.RangeIndex):
        pass
    elif index.equals(pd.RangeIndex(len(index))):
        series.index = pd.RangeIndex(len(index), name=index.name)
    else:
        raise ValueError("use a regular DatetimeIndex, PeriodIndex, or RangeIndex")
    return series


def _metrics(actual, predicted):
    """Compute RMSE even when percentage metrics are undefined (zero demand)."""
    total = np.abs(actual).sum()
    return {
        "wmape": fc.wmape(actual, predicted) if total else np.nan,
        "rmse": fc.rmse(actual, predicted),
        "bias": fc.bias(actual, predicted) if total else np.nan,
    }


def _aligned_prediction(prediction, test):
    """Check shape, finiteness, and timestamps before scoring."""
    if isinstance(prediction, pd.Series) and not prediction.index.equals(test.index):
        raise ValueError("forecast index does not match the holdout dates")
    values = np.asarray(prediction, dtype=float)
    if values.shape != (len(test),) or not np.isfinite(values).all():
        raise ValueError("forecast must contain exactly one finite prediction per holdout period")
    return values


def rolling_backtest(
    series, models: Mapping[str, Forecast], *, horizon=12, initial_train_size=48,
    step=None, max_folds=None, metric="wmape", baseline="Seasonal naive", max_abs_bias=None,
) -> BacktestResult:
    """Compare expanding-window forecasts on identical, complete holdouts.

    Model callables receive only the training prefix plus the forecast horizon.
    With ``step=None`` the step is the horizon (nonoverlapping holdouts). A model
    must succeed on every window to be eligible for ranking. Percentage metrics
    pool forecast instances, rather than averaging per-window percentages.
    """
    series = _history(series)
    horizon = _positive_int(horizon, "horizon")
    initial_train_size = _positive_int(initial_train_size, "initial_train_size")
    step = horizon if step is None else _positive_int(step, "step")
    if max_folds is not None:
        max_folds = _positive_int(max_folds, "max_folds")
    if metric not in ("wmape", "rmse"):
        raise ValueError("metric must be 'wmape' or 'rmse'")
    if max_abs_bias is not None:
        try:
            max_abs_bias = float(max_abs_bias)
        except (ValueError, TypeError) as exc:
            raise ValueError("max_abs_bias must be a finite nonnegative percentage") from exc
        if not np.isfinite(max_abs_bias) or max_abs_bias < 0:
            raise ValueError("max_abs_bias must be a finite nonnegative percentage")
    if not models or not all(isinstance(name, str) and name and callable(model)
                             for name, model in models.items()):
        raise ValueError("models must map nonempty names to forecast callables")
    origins = list(range(initial_train_size, len(series) - horizon + 1, step))
    if not origins:
        raise ValueError("history must contain the initial training window and a complete holdout")
    if max_folds is not None:
        origins = origins[-max_folds:]

    actual_all = np.concatenate([series.iloc[o:o + horizon].to_numpy() for o in origins])
    selection_metric = "rmse" if metric == "wmape" and not np.abs(actual_all).sum() else metric
    summary_rows, fold_rows, prediction_rows = [], [], []
    for name, model in models.items():
        successful = []
        errors = []
        elapsed = 0.0
        for fold, origin in enumerate(origins, 1):
            train = series.iloc[:origin].copy()
            test = series.iloc[origin:origin + horizon].copy()
            row = {
                "model": name, "fold": fold, "train_size": origin,
                "train_end": train.index[-1], "test_start": test.index[0],
                "test_end": test.index[-1], "horizon": horizon,
                "wmape": np.nan, "rmse": np.nan, "bias": np.nan,
                "status": "ok", "error_type": "", "error_message": "",
            }
            started = perf_counter()
            try:
                predicted = _aligned_prediction(model(train, horizon), test)
                actual = test.to_numpy(dtype=float)
                scores = _metrics(actual, predicted)
                if not np.isfinite(scores["rmse"]):
                    raise ValueError("forecast errors overflowed the metric calculation")
                row.update(scores)
                successful.append(predicted)
                prediction_rows.extend(
                    {"model": name, "fold": fold, "train_end": train.index[-1],
                     "target": timestamp, "lead": lead, "actual": a,
                     "forecast": f, "error": a - f}
                    for lead, (timestamp, a, f) in enumerate(zip(test.index, actual, predicted), 1)
                )
            except ImportError as exc:
                row.update(status="skipped", error_type=type(exc).__name__, error_message=str(exc))
                errors.append("skipped")
            except Exception as exc:
                # An individual model failure must not erase valid comparisons.
                row.update(status="failed", error_type=type(exc).__name__, error_message=str(exc))
                errors.append("failed")
            row["elapsed_seconds"] = perf_counter() - started
            elapsed += row["elapsed_seconds"]
            fold_rows.append(row)

        complete = len(successful) == len(origins)
        status = ("ok" if complete else "partial" if successful else
                  "skipped" if all(e == "skipped" for e in errors) else "failed")
        scores = _metrics(actual_all, np.concatenate(successful)) if complete else {
            "wmape": np.nan, "rmse": np.nan, "bias": np.nan,
        }
        summary_rows.append({
            "model": name, "status": status, "folds_completed": len(successful),
            "folds_requested": len(origins), **scores,
            "elapsed_seconds": elapsed, "selection_metric": selection_metric,
        })

    summary = pd.DataFrame(summary_rows)
    summary["abs_bias"] = summary["bias"].abs()
    summary["max_abs_bias"] = max_abs_bias if max_abs_bias is not None else np.nan
    summary["rank"] = pd.array([pd.NA] * len(summary), dtype="Int64")
    complete = summary.status.eq("ok") & np.isfinite(summary[selection_metric])
    summary["eligibility_reason"] = np.where(complete, "eligible", "incomplete or invalid forecast")
    within_bias_limit = pd.Series(True, index=summary.index)
    if max_abs_bias is not None:
        # For all-zero holdouts, percentage bias is undefined and RMSE remains usable.
        within_bias_limit = summary["abs_bias"].isna() | summary["abs_bias"].le(max_abs_bias)
        summary.loc[complete & ~within_bias_limit, "eligibility_reason"] = "absolute bias exceeds limit"
    eligible = summary.loc[complete & within_bias_limit]
    secondary = "rmse" if selection_metric == "wmape" else "wmape"
    ranked = eligible.sort_values([selection_metric, secondary, "abs_bias", "model"], na_position="last")
    summary.loc[ranked.index, "rank"] = np.arange(1, len(ranked) + 1)
    summary["error_reduction_vs_baseline_pct"] = np.nan
    baseline_row = summary.loc[complete & summary.model.eq(baseline), selection_metric]
    if len(baseline_row) and baseline_row.iloc[0] > 0:
        base_error = baseline_row.iloc[0]
        summary.loc[complete, "error_reduction_vs_baseline_pct"] = (
            (base_error - summary.loc[complete, selection_metric]) / base_error * 100
        )
    summary = summary.sort_values(["rank", "model"], na_position="last").reset_index(drop=True)
    prediction_columns = ["model", "fold", "train_end", "target", "lead", "actual", "forecast", "error"]
    return BacktestResult(summary, pd.DataFrame(fold_rows),
                          pd.DataFrame(prediction_rows, columns=prediction_columns),
                          selection_metric, metric, baseline)


def default_models(*, period=12, seasonal_periods=None, known_exog=None,
                   include_advanced=False, include_chronos=False, neural_steps=100,
                   input_size=24, chronos_local_files_only=False) -> dict[str, Forecast]:
    """Build a registry of model callables with a common train/horizon interface.

    Optional dependencies are loaded only when a model runs. Chronos is a separate
    opt-in because a first run may download weights. A known exogenous calendar
    can be supplied for a SARIMAX candidate; it must already be known in advance.
    """
    period = _positive_int(period, "period")
    neural_steps = _positive_int(neural_steps, "neural_steps")
    input_size = _positive_int(input_size, "input_size")
    models = {
        "Naive": fc.naive,
        "Moving average": partial(fc.moving_average, window=max(1, period // 2)),
        "SES": fc.simple_exp_smoothing,
        "Holt (damped)": fc.holt,
        "ARIMA": partial(fc.sarimax, order=(1, 1, 1)),
        "Croston": partial(fc.croston, bias_corrected=False),
        "SBA": fc.croston,
        "TSB": fc.tsb,
    }
    if period > 1:
        models.update({
            "Seasonal naive": partial(fc.seasonal_naive, period=period),
            "Holt-Winters": partial(fc.holt_winters, period=period),
            "SARIMA": partial(fc.sarimax, order=(1, 1, 1), seasonal_order=(0, 1, 1, period)),
        })
    if known_exog is not None:
        if not isinstance(known_exog, (pd.Series, pd.DataFrame)):
            raise ValueError("known_exog must be an aligned pandas Series or DataFrame")
        exog = known_exog.copy()
        if not exog.index.is_unique or not exog.index.is_monotonic_increasing:
            raise ValueError("known_exog index must be unique and chronological")
        if not np.isfinite(exog.to_numpy(dtype=float)).all():
            raise ValueError("known_exog must contain finite values")

        def sarimax_known(train, steps):
            expected = fc._format_forecast(train, np.zeros(steps)).index
            history_exog = exog.reindex(train.index)
            future_exog = exog.reindex(expected)
            if history_exog.isna().to_numpy().any() or future_exog.isna().to_numpy().any():
                raise ValueError("known regressors must cover all training and future timestamps")
            return fc.sarimax(train, steps, order=(1, 1, 1),
                              exog=history_exog, future_exog=future_exog)

        models["SARIMAX (known driver)"] = sarimax_known
    if include_advanced:
        periods = tuple(seasonal_periods) if seasonal_periods is not None else (period,)
        if all(p > 1 for p in periods) and periods:
            models["TBATS"] = partial(fc.tbats, seasonal_periods=periods)
        models.update({
            "AutoARIMA": partial(fc.auto_arima, period=period),
            "Prophet": fc.prophet,
            "N-BEATS": partial(fc.nbeats, input_size=input_size, max_steps=neural_steps),
            "TSMixer": partial(fc.tsmixer, input_size=input_size, max_steps=neural_steps),
        })
    if include_chronos:
        # Reuse the loaded weights across origins and avoid downloading on import.
        pipeline = None

        def chronos_cached(train, steps):
            nonlocal pipeline
            if pipeline is None:
                Chronos2Pipeline = fc._optional_import("chronos", "Chronos2Pipeline", "chronos-forecasting>=2.0,<3")
                pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu",
                                                            local_files_only=chronos_local_files_only)
            return fc.chronos(train, steps, pipeline=pipeline)

        models["Chronos-2"] = chronos_cached
    return models


def synthetic_cases(n=96, seed=42) -> dict[str, DemandCase]:
    """Reproducible nonnegative monthly demand histories with distinct patterns."""
    n = _positive_int(n, "n")
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    index = pd.date_range("2018-01-01", periods=n, freq="MS")

    def history(name, values):
        return pd.Series(np.maximum(values, 0), index=index, name=name, dtype=float)

    stable = 100 + rng.normal(0, 5, n)
    trend = 50 + 1.5 * t + rng.normal(0, 5, n)
    seasonal = 100 + 22 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 5, n)
    combined = 70 + t + 18 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 6, n)
    multi = 100 + 20 * np.sin(2 * np.pi * t / 12) + 12 * np.cos(2 * np.pi * t / 5) + rng.normal(0, 5, n)
    intermittent = (rng.random(n) < 0.25) * rng.poisson(18, n)
    declining = (rng.random(n) < np.linspace(0.7, 0.03, n)) * rng.poisson(25, n)
    scheduled_event = pd.Series((t % 9 == 2).astype(float), index=index, name="planned_event")
    driven = 100 + 55 * scheduled_event.to_numpy() + rng.normal(0, 5, n)
    return {
        "stable": DemandCase(history("stable", stable)),
        "trend": DemandCase(history("trend", trend)),
        "seasonal": DemandCase(history("seasonal", seasonal)),
        "trend_seasonal": DemandCase(history("trend_seasonal", combined)),
        "multiple_seasonal": DemandCase(history("multiple_seasonal", multi), seasonal_periods=(12, 5)),
        "intermittent": DemandCase(history("intermittent", intermittent)),
        "declining_intermittent": DemandCase(history("declining_intermittent", declining)),
        "known_driver": DemandCase(history("known_driver", driven), known_exog=scheduled_event),
    }


def benchmark_suite(cases: Mapping[str, DemandCase | pd.Series], *, models=None,
                    horizon=12, initial_train_size=48, step=None, max_folds=None,
                    metric="wmape", max_abs_bias=None, include_advanced=False, include_chronos=False,
                    neural_steps=100, input_size=24, chronos_local_files_only=False) -> SuiteResult:
    """Run the same rolling comparison independently for each demand pattern."""
    if not cases:
        raise ValueError("provide at least one demand case")
    summaries, folds, predictions, winners = [], [], [], []
    shared_chronos = None
    for name, case in cases.items():
        if not isinstance(case, DemandCase):
            case = DemandCase(case)
        registry = models if models is not None else default_models(
            period=case.period, seasonal_periods=case.seasonal_periods, known_exog=case.known_exog,
            include_advanced=include_advanced, include_chronos=include_chronos,
            neural_steps=neural_steps, input_size=input_size,
            chronos_local_files_only=chronos_local_files_only,
        )
        if models is None and include_chronos:
            if shared_chronos is None:
                shared_chronos = registry["Chronos-2"]
            else:
                registry["Chronos-2"] = shared_chronos
        result = rolling_backtest(case.history, registry, horizon=horizon,
                                  initial_train_size=initial_train_size, step=step,
                                  max_folds=max_folds, metric=metric, max_abs_bias=max_abs_bias)
        for table, collection in ((result.summary, summaries), (result.folds, folds),
                                  (result.predictions, predictions)):
            collection.append(table.assign(case=name))
        winner = result.summary.loc[result.summary["rank"].eq(1)]
        winners.append({
            "case": name, "winner": result.winner, "selection_metric": result.selection_metric,
            "wmape": winner["wmape"].iloc[0] if len(winner) else np.nan,
            "rmse": winner["rmse"].iloc[0] if len(winner) else np.nan,
            "bias": winner["bias"].iloc[0] if len(winner) else np.nan,
            "models_ranked": int(result.summary["rank"].notna().sum()),
            "models_requested": len(result.summary),
            "error_reduction_vs_baseline_pct": (
                winner["error_reduction_vs_baseline_pct"].iloc[0] if len(winner) else np.nan),
        })
    return SuiteResult(pd.concat(summaries, ignore_index=True), pd.concat(folds, ignore_index=True),
                       pd.concat(predictions, ignore_index=True), pd.DataFrame(winners))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases", nargs="+", help="Subset of synthetic demand-case names")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--initial-train-size", type=int, default=48)
    parser.add_argument("--step", type=int, help="Origin spacing (default: horizon)")
    parser.add_argument("--max-folds", type=int, default=3)
    parser.add_argument("--metric", choices=["wmape", "rmse"], default="wmape")
    parser.add_argument("--max-abs-bias", type=float, help="Optional absolute-bias eligibility limit (percentage points)")
    parser.add_argument("--advanced", action="store_true", help="Include optional advanced statistical and neural models")
    parser.add_argument("--chronos", action="store_true", help="Include Chronos-2 (may download pretrained weights)")
    parser.add_argument("--chronos-local-only", action="store_true", help="Use only cached Chronos weights")
    parser.add_argument("--neural-steps", type=int, default=100)
    parser.add_argument("--input-size", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, help="Save leaderboard, folds, predictions, and winners as CSVs")
    args = parser.parse_args(argv)
    cases = synthetic_cases(args.observations, args.seed)
    if args.cases:
        unknown = set(args.cases) - cases.keys()
        if unknown:
            parser.error(f"unknown cases: {', '.join(sorted(unknown))}; choose from {', '.join(cases)}")
        cases = {name: cases[name] for name in args.cases}
    result = benchmark_suite(cases, horizon=args.horizon, initial_train_size=args.initial_train_size,
                             step=args.step, max_folds=args.max_folds, metric=args.metric,
                             max_abs_bias=args.max_abs_bias,
                             include_advanced=args.advanced, include_chronos=args.chronos,
                             neural_steps=args.neural_steps, input_size=args.input_size,
                             chronos_local_files_only=args.chronos_local_only)
    print("\nWinning eligible model by demand pattern (synthetic data)\n")
    print(result.winners.round(2).to_string(index=False))
    print("\nModel/case status counts:")
    print(result.summary["status"].value_counts().to_string())
    if args.output_dir:
        result.save(args.output_dir)
        print(f"\nResults saved in {args.output_dir}")
    return 0 if result.winners["winner"].notna().all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
