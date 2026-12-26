"""Tests for optional forecasting adapters and opt-in integration smoke tests."""

import importlib.util
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import forecasting as fc


def sample_history(n=72):
    t = np.arange(n)
    return pd.Series(100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12),
                     index=pd.date_range("2020-01-01", periods=n, freq="MS"))


class AdapterTests(unittest.TestCase):
    """Test our data preparation and backend contracts without heavy packages."""

    @patch("forecasting._optional_import")
    def test_tbats_and_auto_arima(self, optional_import):
        history = sample_history()
        factory = optional_import.return_value
        model = factory.return_value
        model.fit.return_value = model
        model.predict.return_value = {"mean": np.array([1., 2., 3.])}

        result = fc.tbats(history, 3, seasonal_periods=[6, 12], use_trend=False)
        optional_import.assert_called_with("statsforecast.models", "AutoTBATS", "statsforecast>=2.0.3,<3")
        factory.assert_called_with(season_length=[6, 12], use_trend=False)
        np.testing.assert_array_equal(model.fit.call_args.args[0], history.to_numpy())
        model.predict.assert_called_with(h=3)
        self.assertTrue(result.index.equals(pd.date_range("2026-01-01", periods=3, freq="MS")))
        np.testing.assert_array_equal(result, [1, 2, 3])

        result = fc.auto_arima(history, 3, period=12, stepwise=False)
        optional_import.assert_called_with("statsforecast.models", "AutoARIMA", "statsforecast>=2.0.3,<3")
        factory.assert_called_with(season_length=12, stepwise=False)
        np.testing.assert_array_equal(result, [1, 2, 3])
        # Zeros disable the optional Box-Cox transform.
        fc.tbats([0, 5, 3, 8], 3, 2)
        factory.assert_called_with(season_length=[2], use_boxcox=False)

    @patch("forecasting._optional_import")
    def test_prophet_uses_only_history_and_exact_future_dates(self, optional_import):
        history = sample_history()
        factory = optional_import.return_value
        model = factory.return_value
        model.fit.return_value = model
        predicted_dates = pd.date_range("2026-01-01", periods=3, freq="MS")
        model.predict.return_value = pd.DataFrame({"ds": predicted_dates, "yhat": [1., 2., 3.]})
        result = fc.prophet(history, 3, yearly_seasonality=True)
        factory.assert_called_with(yearly_seasonality=True)
        pd.testing.assert_frame_equal(model.fit.call_args.args[0],
                                      pd.DataFrame({"ds": history.index, "y": history.to_numpy()}))
        pd.testing.assert_frame_equal(model.predict.call_args.args[0], pd.DataFrame({"ds": predicted_dates}))
        self.assertTrue(result.index.equals(predicted_dates))
        np.testing.assert_array_equal(result, [1, 2, 3])

    @patch("forecasting._optional_import")
    def test_neural_models_and_multivariate_column_order(self, optional_import):
        history = sample_history(36)
        model_factory = Mock()
        nf_factory = Mock()
        nf = nf_factory.return_value
        optional_import.side_effect = lambda module, name, req: nf_factory if name == "NeuralForecast" else model_factory
        nf.predict.return_value = pd.DataFrame({
            "unique_id": [0, 0, 0], "ds": [38, 36, 37], "NBEATS": [3., 1., 2.],
        })
        result = fc.nbeats(history, 3, input_size=12, max_steps=2)
        np.testing.assert_array_equal(result, [1, 2, 3])
        self.assertEqual(model_factory.call_args.kwargs["h"], 3)
        self.assertEqual(model_factory.call_args.kwargs["input_size"], 12)
        self.assertEqual(nf_factory.call_args.kwargs["freq"], 1)
        self.assertEqual(len(nf.fit.call_args.kwargs["df"]), len(history))

        wide = pd.DataFrame({"part_B": history, "part_A": history * 2})
        # Shuffled backend rows must still map to the original (nonalphabetical) columns.
        nf.predict.return_value = pd.DataFrame({
            "unique_id": [1, 0, 1, 0, 0, 1], "ds": [37, 38, 36, 36, 37, 38],
            "TSMixer": [20., 3., 10., 1., 2., 30.],
        })
        result = fc.tsmixer(wide, 3, input_size=12, max_steps=2)
        self.assertEqual(model_factory.call_args.kwargs["n_series"], 2)
        self.assertEqual(model_factory.call_args.kwargs["num_lr_decays"], 1)
        fit_df = nf.fit.call_args.kwargs["df"]
        np.testing.assert_array_equal(fit_df.loc[fit_df.unique_id == 1, "y"], wide["part_A"])
        self.assertEqual(list(result.columns), ["part_B", "part_A"])
        self.assertTrue(result.index.equals(pd.date_range("2023-01-01", periods=3, freq="MS")))
        np.testing.assert_array_equal(result, [[1, 10], [2, 20], [3, 30]])

    def test_chronos_returns_explicit_median(self):
        pipeline = Mock()
        # Deliberately use different values in the second return object to test median selection.
        pipeline.predict_quantiles.return_value = ([np.array([[[4.], [5.], [6.]]])], [np.zeros((1, 3))])
        result = fc.chronos([1, 2, 3], 3, pipeline=pipeline)
        np.testing.assert_array_equal(result, [4, 5, 6])
        self.assertEqual(pipeline.predict_quantiles.call_args.kwargs["quantile_levels"], [0.5])
        self.assertEqual(pipeline.predict_quantiles.call_args.kwargs["prediction_length"], 3)
        np.testing.assert_array_equal(pipeline.predict_quantiles.call_args.args[0][0], [1, 2, 3])

    @patch("forecasting._optional_import")
    def test_chronos_loads_selected_checkpoint(self, optional_import):
        pipeline_class = optional_import.return_value
        pipeline = pipeline_class.from_pretrained.return_value
        pipeline.predict_quantiles.return_value = ([np.ones((1, 2, 1))], [np.zeros((1, 2))])
        result = fc.chronos([1, 2, 3], 2, model_id="local-checkpoint", local_files_only=True)
        pipeline_class.from_pretrained.assert_called_once_with("local-checkpoint", device_map="cpu", local_files_only=True)
        np.testing.assert_array_equal(result, [1, 1])

    def test_invalid_inputs_are_rejected_before_backend_loading(self):
        with self.assertRaises(ValueError):
            fc.prophet([1, 2, 3], 2)
        with self.assertRaises(ValueError):
            fc.tbats([1, 2, 3], 2, [12])
        with self.assertRaises(ValueError):
            fc.tbats([0, 1, 0, 1], 2, [2], use_boxcox=True)
        with self.assertRaises(ValueError):
            fc.auto_arima([1, 2, 3], 0)
        with self.assertRaises(ValueError):
            fc.auto_arima(sample_history().iloc[::-1], 3)
        with self.assertRaises(ValueError):
            fc.chronos(sample_history().drop(sample_history().index[3]), 3)
        with self.assertRaises(ValueError):
            fc.nbeats([1, 2, 3], 2, input_size=3)
        with self.assertRaises(ValueError):
            fc.tsmixer(pd.DataFrame({"x": [1, np.nan]}), 2)

    @patch("forecasting.import_module", side_effect=ImportError("missing"))
    def test_installation_error(self, _):
        with self.assertRaisesRegex(ImportError, "pip install.*statsforecast"):
            fc.auto_arima([1, 2, 3, 4], 1)

    def test_malformed_backend_result_is_rejected(self):
        pipeline = Mock()
        pipeline.predict_quantiles.return_value = ([np.ones((1, 1, 1))], [])
        with self.assertRaises(ValueError):
            fc.chronos([1, 2, 3], 3, pipeline=pipeline)


class BackendSmokeTests(unittest.TestCase):
    """Actually train optional models when installed; no network needed except Chronos."""

    def assert_forecast(self, result):
        self.assertTrue(result.index.equals(pd.date_range("2026-01-01", periods=3, freq="MS")))
        self.assertTrue(np.isfinite(result.to_numpy()).all())

    @unittest.skipUnless(importlib.util.find_spec("statsforecast"), "statsforecast not installed")
    def test_tbats(self):
        self.assert_forecast(fc.tbats(sample_history(), 3, [12], use_boxcox=False,
                                      use_arma_errors=False, use_trend=False))

    @unittest.skipUnless(importlib.util.find_spec("statsforecast"), "statsforecast not installed")
    def test_auto_arima(self):
        self.assert_forecast(fc.auto_arima(sample_history(), 3, period=12))

    @unittest.skipUnless(importlib.util.find_spec("prophet"), "prophet not installed")
    def test_prophet(self):
        self.assert_forecast(fc.prophet(sample_history(), 3, yearly_seasonality=True))

    @unittest.skipUnless(importlib.util.find_spec("neuralforecast"), "neuralforecast not installed")
    def test_nbeats(self):
        self.assert_forecast(fc.nbeats(sample_history(), 3, input_size=12, max_steps=2))

    @unittest.skipUnless(importlib.util.find_spec("neuralforecast"), "neuralforecast not installed")
    def test_tsmixer(self):
        history = sample_history()
        wide = pd.DataFrame({"B": history * 2, "A": history})
        result = fc.tsmixer(wide, 3, input_size=12, max_steps=2, ff_dim=16, n_block=1)
        self.assert_forecast(result)
        self.assertEqual(list(result.columns), ["B", "A"])

    @unittest.skipUnless(os.getenv("RUN_CHRONOS_SMOKE") == "1" and importlib.util.find_spec("chronos"),
                         "Chronos requires explicit opt-in (may download model weights)")
    def test_chronos(self):
        self.assert_forecast(fc.chronos(sample_history(), 3))


if __name__ == "__main__":
    unittest.main()
