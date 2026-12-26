import importlib.util
import unittest

import numpy as np
import pandas as pd

import forecasting as fc


class Metrics(unittest.TestCase):
    def test_known_values(self):
        actual, forecast = [100, 200], [90, 220]
        self.assertAlmostEqual(fc.wmape(actual, forecast), 10)
        self.assertAlmostEqual(fc.rmse(actual, forecast), 250 ** 0.5)
        self.assertAlmostEqual(fc.bias(actual, forecast), -10 / 3)

    def test_one_column_frame_matches_series(self):
        # A column against a flat array must not broadcast into a grid.
        actual = pd.DataFrame({"y": [100, 200]})
        self.assertAlmostEqual(fc.wmape(actual, pd.Series([90, 220])), 10)

    def test_bad_input_is_rejected(self):
        for actual, forecast in [([1, 2], [1]), ([], []), ([0, 0], [1, 1]),
                                 ([1, np.nan], [1, 1])]:
            with self.assertRaises(ValueError):
                fc.wmape(actual, forecast)


class Baselines(unittest.TestCase):
    def test_naive_and_moving_average(self):
        history = [2, 4, 6, 8]
        np.testing.assert_allclose(fc.naive(history, 3), [8, 8, 8])
        np.testing.assert_allclose(fc.moving_average(history, 3, window=2), [7, 7, 7])

    def test_seasonal_naive_repeats_and_preserves_index(self):
        history = pd.Series([1, 2, 3, 4, 5, 6],
                            index=pd.date_range("2024-01-01", periods=6, freq="MS"))
        forecast = fc.seasonal_naive(history, 5, period=3)
        np.testing.assert_allclose(forecast, [4, 5, 6, 4, 5])
        self.assertTrue(forecast.index.equals(pd.date_range("2024-07-01", periods=5, freq="MS")))

    def test_forecast_indices(self):
        for index, expected in [
            (pd.period_range("2024-01", periods=3, freq="M"),
             pd.period_range("2024-04", periods=2, freq="M")),
            (pd.RangeIndex(2, 8, 2), pd.RangeIndex(8, 12, 2)),
            (pd.DatetimeIndex(["2024-01-01", "2024-02-01", "2024-03-01"]),
             pd.date_range("2024-04-01", periods=2, freq="MS")),
        ]:
            result = fc.naive(pd.Series([1, 2, 3], index=index), 2)
            self.assertTrue(result.index.equals(expected))

    def test_invalid_history_horizon_and_window(self):
        for history, steps in [([], 1), ([1, np.nan], 1), ([[1], [2]], 1),
                               ([1], 0), ([1], 1.5), ([1], True)]:
            with self.assertRaises(ValueError):
                fc.naive(history, steps)
        for window in [0, 3, 1.5]:
            with self.assertRaises(ValueError):
                fc.moving_average([1, 2], 1, window)
            with self.assertRaises(ValueError):
                fc.seasonal_naive([1, 2], 1, window)


    def test_unordered_or_duplicate_dates_are_rejected(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="MS")
        models = [fc.naive, fc.croston, fc.tsb,
                  lambda s, h: fc.seasonal_naive(s, h, 2),
                  lambda s, h: fc.moving_average(s, h, 2)]
        if importlib.util.find_spec("statsmodels"):
            models += [fc.simple_exp_smoothing, fc.holt,
                       lambda s, h: fc.holt_winters(s, h, 2),
                       lambda s, h: fc.sarimax(s, h, (1, 0, 0))]
        for index in [dates[::-1], dates.to_period("M")[::-1], dates[[0, 1, 1, 2]]]:
            history = pd.Series([1., 2, 3, 4], index=index)
            for model in models:
                with self.assertRaisesRegex(ValueError, "chronological"):
                    model(history, 2)


class IntermittentDemand(unittest.TestCase):
    def test_croston_and_sba_known_values(self):
        history = [0, 4, 0, 0, 8]
        np.testing.assert_allclose(fc.croston(history, 3, alpha=0.5, bias_corrected=False), 2.4)
        np.testing.assert_allclose(fc.croston(history, 3, alpha=0.5), 1.8)

    def test_tsb_known_values_and_demand_decay(self):
        history = [0, 4, 0, 8, 0]
        np.testing.assert_allclose(fc.tsb(history, 3, alpha=0.5, beta=0.5), 1.875)
        self.assertLess(fc.tsb(history + [0, 0], 1, beta=0.5)[0],
                        fc.tsb(history, 1, beta=0.5)[0])
        # Croston does not update its demand rate during trailing zero periods.
        np.testing.assert_allclose(fc.croston(history + [0, 0], 3), fc.croston(history, 3))

    def test_all_zero_and_invalid_demand(self):
        for model in [fc.croston, fc.tsb]:
            np.testing.assert_allclose(model([0, 0, 0], 2), [0, 0])
            with self.assertRaises(ValueError):
                model([1, -1], 2)
            with self.assertRaises(ValueError):
                model([1, 0], 2, alpha=0)
        with self.assertRaises(ValueError):
            fc.tsb([1, 0], 2, beta=1.1)


@unittest.skipUnless(importlib.util.find_spec("statsmodels"), "statsmodels not installed")
class Models(unittest.TestCase):
    def test_stationarity(self):
        noise = np.random.default_rng(0).normal(size=400)
        self.assertTrue(fc.is_stationary(noise))
        self.assertFalse(fc.is_stationary(noise.cumsum()))

    def test_co2_forecasts_beat_last_year(self):
        import statsmodels.api as sm

        co2 = sm.datasets.co2.load_pandas().data["co2"]
        train, test = fc.split(co2.resample("MS").mean().interpolate(), 12)
        repeat = fc.wmape(test, train[-12:])
        smooth = fc.holt_winters(train, 12, period=12)
        sarima = fc.sarimax(train, 12, (1, 1, 1), (0, 1, 1, 12))
        self.assertTrue(smooth.index.equals(test.index))
        self.assertLess(fc.wmape(test, smooth), repeat)
        self.assertLess(fc.wmape(test, sarima), repeat)

    def test_simple_exponential_smoothing_constant_level(self):
        series = pd.Series(np.full(24, 20.0), index=pd.date_range("2024-01-01", periods=24, freq="MS"))
        for alpha in [None, 0.3]:
            forecast = fc.simple_exp_smoothing(series, 3, alpha=alpha)
            np.testing.assert_allclose(forecast, [20, 20, 20], atol=0.01)
            self.assertTrue(forecast.index.equals(pd.date_range("2026-01-01", periods=3, freq="MS")))

    def test_holt_linear_trend(self):
        series = pd.Series(np.arange(1, 25, dtype=float))
        forecast = fc.holt(series, 3, damped=False)
        np.testing.assert_allclose(forecast, [25, 26, 27], atol=0.5)

    def test_holidays_help_when_they_matter(self):
        rng = np.random.default_rng(1)
        days = pd.date_range("2024-01-01", periods=300, freq="D")
        holiday = pd.Series((rng.random(300) < 0.1).astype(float), index=days)
        visits = 100 + 60 * holiday + rng.normal(0, 3, 300)
        train, test = fc.split(visits, 40)
        h_train, h_test = fc.split(holiday, 40)
        plain = fc.sarimax(train, 40, (1, 1, 1))
        informed = fc.sarimax(train, 40, (1, 1, 1),
                              exog=h_train, future_exog=h_test)
        self.assertLess(fc.wmape(test, informed), fc.wmape(test, plain) / 2)
        with self.assertRaises(ValueError):
            fc.sarimax(train, 40, (1, 1, 1), exog=h_train)


if __name__ == "__main__":
    unittest.main()
