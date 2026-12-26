"""Tests for the rolling-origin benchmarking engine (NumPy and pandas only)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import benchmark as bm
import forecasting as fc


class RollingBacktestTests(unittest.TestCase):
    def test_expanding_windows_and_no_future_data(self):
        history = pd.Series(range(1, 13), index=pd.date_range("2024-01-01", periods=12, freq="MS"))
        seen = []

        def spy(train, steps):
            seen.append((len(train), train.iloc[-1], steps))
            return fc.naive(train, steps)

        result = bm.rolling_backtest(history, {"Naive": spy}, horizon=2,
                                     initial_train_size=4, step=3, max_folds=2, baseline="Naive")
        self.assertEqual(seen, [(7, 7, 2), (10, 10, 2)])
        self.assertEqual(result.winner, "Naive")
        self.assertEqual(result.summary.iloc[0].folds_completed, 2)
        self.assertEqual(list(result.predictions.actual), [8, 9, 11, 12])
        self.assertTrue((result.predictions.target > result.predictions.train_end).all())
        self.assertEqual(list(result.predictions.lead), [1, 2, 1, 2])

    def test_overlapping_windows_count_each_forecast_instance(self):
        result = bm.rolling_backtest(pd.Series(range(1, 10)), {"Naive": fc.naive},
                                     horizon=3, initial_train_size=5, step=1)
        self.assertEqual(len(result.folds), 2)
        self.assertEqual(len(result.predictions), 6)
        # The same target can have two separate forecasts issued at different origins.
        self.assertEqual(result.predictions["target"].nunique(), 4)
        np.testing.assert_array_equal(result.predictions.forecast, [5, 5, 5, 6, 6, 6])
        self.assertAlmostEqual(result.summary.iloc[0].wmape, 12 / 45 * 100)

    def test_pooled_metrics_and_ranking(self):
        history = pd.Series([10, 10, 1, 1, 100, 100])

        def fixed_error(train, steps):
            return np.full(steps, 0.0 if len(train) == 2 else 99.0)

        result = bm.rolling_backtest(history, {"Zero": lambda t, h: np.zeros(h),
                                               "Small error": fixed_error},
                                     horizon=2, initial_train_size=2, baseline="Zero")
        summary = result.summary.set_index("model")
        self.assertEqual(result.winner, "Small error")
        # Four errors of 1; WMAPE is pooled across 202 units, not the mean of 100% and 1%.
        self.assertAlmostEqual(summary.loc["Small error", "wmape"], 400 / 202)
        self.assertAlmostEqual(summary.loc["Small error", "rmse"], 1.0)
        self.assertAlmostEqual(summary.loc["Small error", "bias"], 400 / 202)
        self.assertAlmostEqual(summary.loc["Small error", "error_reduction_vs_baseline_pct"],
                               100 - 400 / 202)
        self.assertAlmostEqual(result.folds.loc[result.folds.model.eq("Small error"), "wmape"].mean(), 50.5)

    def test_zero_actual_fold_and_all_zero_fallback(self):
        result = bm.rolling_backtest([1, 2, 0, 0, 4, 4], {"Naive": fc.naive},
                                     horizon=2, initial_train_size=2)
        self.assertTrue(np.isnan(result.folds.iloc[0]["wmape"]))
        self.assertEqual(result.folds.iloc[0]["rmse"], 2)
        self.assertAlmostEqual(result.summary.iloc[0]["wmape"], 150)

        zero = bm.rolling_backtest([0] * 8, {"Zero": fc.naive, "One": lambda t, h: np.ones(h)},
                                   horizon=2, initial_train_size=4)
        self.assertEqual(zero.requested_metric, "wmape")
        self.assertEqual(zero.selection_metric, "rmse")
        self.assertEqual(zero.winner, "Zero")
        self.assertTrue(zero.summary["wmape"].isna().all())
        self.assertTrue(zero.summary["bias"].isna().all())
        self.assertEqual(zero.summary.iloc[0]["rmse"], 0)

    def test_partial_failed_and_missing_models_never_rank(self):
        def partial_model(train, h):
            if len(train) > 4:
                raise RuntimeError("second window failed")
            return np.zeros(h)

        def missing(train, h):
            raise ImportError("backend unavailable")

        def bad_dates(train, h):
            return pd.Series(np.zeros(h), index=pd.RangeIndex(h))

        result = bm.rolling_backtest([1] * 8, {
            "Naive": fc.naive,
            "Partial": partial_model,
            "Missing": missing,
            "Bad dates": bad_dates,
            "Bad shape": lambda t, h: np.zeros((h, 1)),
            "Nonfinite": lambda t, h: np.full(h, np.nan),
        }, horizon=2, initial_train_size=4)
        summary = result.summary.set_index("model")
        self.assertEqual(result.winner, "Naive")
        self.assertEqual(summary.loc["Partial", "status"], "partial")
        self.assertEqual(summary.loc["Partial", "folds_completed"], 1)
        self.assertEqual(summary.loc["Missing", "status"], "skipped")
        self.assertEqual(summary.loc["Bad dates", "status"], "failed")
        self.assertEqual(summary.loc["Bad shape", "status"], "failed")
        self.assertEqual(summary.loc["Nonfinite", "status"], "failed")
        self.assertTrue(summary.loc[summary.status.ne("ok"), "rank"].isna().all())
        self.assertTrue(summary.loc[summary.status.ne("ok"), "wmape"].isna().all())
        self.assertIn("second window failed", result.folds.error_message.tolist())

    def test_no_eligible_models_returns_no_winner(self):
        result = bm.rolling_backtest([1] * 8, {"Wrong": lambda t, h: [1]},
                                     horizon=2, initial_train_size=4)
        self.assertIsNone(result.winner)
        self.assertTrue(result.predictions.empty)

    def test_deterministic_ties_and_rmse_selection(self):
        result = bm.rolling_backtest([3] * 8, {"Zulu": fc.naive, "Alpha": fc.naive},
                                     horizon=2, initial_train_size=4, metric="rmse", baseline="Zulu")
        self.assertEqual(result.winner, "Alpha")
        self.assertEqual(result.selection_metric, "rmse")
        self.assertTrue(result.summary.error_reduction_vs_baseline_pct.isna().all())  # perfect baseline

    def test_selection_metric_changes_winner(self):
        models = {"Spiky": lambda t, h: np.array([10, 17]),
                  "Steady": lambda t, h: np.array([14, 14])}
        wmape = bm.rolling_backtest([10] * 8, models, horizon=2, initial_train_size=4)
        rmse = bm.rolling_backtest([10] * 8, models, horizon=2, initial_train_size=4, metric="rmse")
        self.assertEqual(wmape.winner, "Spiky")
        self.assertEqual(rmse.winner, "Steady")

    def test_optional_bias_guardrail(self):
        models = {"Underforecast": lambda t, h: np.full(h, 8),
                  "Balanced": lambda t, h: np.array([0, 20])}
        unconstrained = bm.rolling_backtest([10] * 8, models, horizon=2, initial_train_size=4)
        self.assertEqual(unconstrained.winner, "Underforecast")
        constrained = bm.rolling_backtest([10] * 8, models, horizon=2,
                                           initial_train_size=4, max_abs_bias=10, baseline="Underforecast")
        self.assertEqual(constrained.winner, "Balanced")
        rejected = constrained.summary.set_index("model").loc["Underforecast"]
        self.assertEqual(rejected.status, "ok")
        self.assertTrue(pd.isna(rejected["rank"]))
        self.assertEqual(rejected.eligibility_reason, "absolute bias exceeds limit")
        self.assertEqual(constrained.summary.iloc[0].error_reduction_vs_baseline_pct, -400)

    def test_invalid_inputs(self):
        for kwargs in [dict(horizon=0), dict(initial_train_size=8), dict(step=0),
                       dict(max_folds=0), dict(metric="bias"), dict(max_abs_bias=-1)]:
            options = dict(horizon=2, initial_train_size=4)
            options.update(kwargs)
            with self.assertRaises(ValueError):
                bm.rolling_backtest([1] * 8, {"Naive": fc.naive}, **options)
        for history in [[1, np.nan, 3], [1, np.inf, 3], [[1], [2]], []]:
            with self.assertRaises(ValueError):
                bm.rolling_backtest(history, {"Naive": fc.naive}, horizon=1, initial_train_size=1)
        irregular = pd.Series([1, 2, 3, 4], index=pd.to_datetime(["2024-01-01", "2024-02-01", "2024-04-01", "2024-05-01"]))
        with self.assertRaises(ValueError):
            bm.rolling_backtest(irregular, {"Naive": fc.naive}, horizon=1, initial_train_size=2)

    def test_model_mutation_does_not_change_history_or_other_folds(self):
        history = pd.Series(range(8), dtype=float)

        def mutate(train, steps):
            train.iloc[:] = 99
            return fc.naive(train, steps)

        result = bm.rolling_backtest(history, {"Mutator": mutate, "Naive": fc.naive},
                                     horizon=2, initial_train_size=4)
        np.testing.assert_array_equal(history, np.arange(8))
        np.testing.assert_array_equal(result.predictions.loc[result.predictions.model.eq("Naive"), "forecast"],
                                      [3, 3, 5, 5])


class SuiteTests(unittest.TestCase):
    def test_synthetic_cases_are_reproducible(self):
        first = bm.synthetic_cases(72, seed=7)
        second = bm.synthetic_cases(72, seed=7)
        self.assertEqual(len(first), 8)
        for name, case in first.items():
            pd.testing.assert_series_equal(case.history, second[name].history)
            self.assertTrue((case.history >= 0).all())
            self.assertEqual(len(case.history), 72)
        self.assertGreater((first["intermittent"].history == 0).sum(), 0)
        self.assertEqual(first["multiple_seasonal"].seasonal_periods, (12, 5))
        self.assertIsNotNone(first["known_driver"].known_exog)

    @patch("forecasting.sarimax")
    def test_known_driver_uses_correct_future_calendar(self, sarimax):
        case = bm.synthetic_cases(60)["known_driver"]
        models = bm.default_models(known_exog=case.known_exog)

        def fake(train, steps, **kwargs):
            self.assertTrue(kwargs["exog"].index.equals(train.index))
            expected = pd.date_range(train.index[-1], periods=steps + 1, freq="MS")[1:]
            self.assertTrue(kwargs["future_exog"].index.equals(expected))
            pd.testing.assert_series_equal(kwargs["future_exog"], case.known_exog.reindex(expected))
            return fc.naive(train, steps)

        sarimax.side_effect = fake
        result = bm.rolling_backtest(case.history, {"Known driver": models["SARIMAX (known driver)"]},
                                     horizon=12, initial_train_size=36)
        self.assertEqual(result.winner, "Known driver")
        self.assertEqual(sarimax.call_count, 2)

    def test_advanced_registry_is_lazy(self):
        with patch("forecasting._optional_import") as backend:
            models = bm.default_models(include_advanced=True, include_chronos=True)
            self.assertTrue({"AutoARIMA", "TBATS", "Prophet", "N-BEATS", "TSMixer", "Chronos-2"} <= models.keys())
            self.assertFalse(backend.called)

    def test_suite_and_export(self):
        cases = {"stable": bm.synthetic_cases(36)["stable"], "zero": pd.Series([0.0] * 36)}
        suite = bm.benchmark_suite(cases, models={"Naive": fc.naive, "SBA": fc.croston},
                                   horizon=3, initial_train_size=24, max_folds=2)
        self.assertEqual(len(suite.summary), 4)
        self.assertEqual(len(suite.folds), 8)
        self.assertEqual(len(suite.predictions), 24)
        self.assertEqual(suite.winners.set_index("case").loc["zero", "selection_metric"], "rmse")
        with tempfile.TemporaryDirectory() as tmp:
            suite.save(tmp)
            self.assertEqual({f.name for f in Path(tmp).iterdir()},
                             {"summary.csv", "folds.csv", "predictions.csv", "winners.csv"})
            self.assertEqual(len(pd.read_csv(Path(tmp) / "predictions.csv")), 24)


if __name__ == "__main__":
    unittest.main()
