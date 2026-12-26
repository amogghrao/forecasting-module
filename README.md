# Demand Forecasting Toolkit

A Python toolkit for **time-series forecasting, demand planning, and model evaluation**. It combines a lightweight statistical core with optional advanced backends for automated statistical forecasting, multi-seasonal models, neural networks, and pretrained time-series foundation models in one reusable interface. Its rolling-origin benchmarking engine compares candidates on identical historical forecast windows and selects an eligible model using forecast error and optional bias constraints.

The goal is to make it easy to move from historical demand to a defensible forecast: compare methods against a baseline, understand forecast bias, and choose a model that fits the behavior of the data rather than simply the most complex one available.

Typical applications include spare-parts and service inventory planning, SKU-level demand, monthly sales forecasting, and estimating demand affected by known calendar events. The examples use synthetic or publicly available sample data, not proprietary business data.

## Forecasting methodologies

| Method | Function | When to use it |
| --- | --- | --- |
| Naive | `naive()` | A simple benchmark that repeats the latest observation. |
| Seasonal naive | `seasonal_naive()` | Recurring patterns, such as the same month last year. |
| Moving average | `moving_average()` | Relatively stable demand with short-term noise. |
| Simple exponential smoothing (SES) | `simple_exp_smoothing()` | A changing demand level without a clear trend or seasonality. |
| Holt's linear / damped trend | `holt()` | Demand growing or declining over time without explicit seasonality. |
| Holt-Winters | `holt_winters()` | Demand with level, trend, and a repeating seasonal pattern. |
| ARIMA / SARIMA | `sarimax()` without `exog` | Serial dependence, differencing, and optional seasonal dynamics. |
| SARIMAX | `sarimax()` with `exog` | Demand influenced by known external drivers, such as holidays or planned promotions. |
| Croston | `croston(..., bias_corrected=False)` | Intermittent demand with long stretches of zero demand. |
| Syntetos-Boylan approximation (SBA) | `croston()` | Bias-adjusted Croston forecasting for sparse demand. |
| Teunter-Syntetos-Babai (TSB) | `tsb()` | Intermittent items whose probability of demand may change, including potentially declining or obsolete items. |
| TBATS (automatic configuration) | `tbats()` | Multiple seasonal cycles, such as daily and weekly patterns in hourly data. |
| AutoARIMA | `auto_arima()` | Automatically selecting ARIMA or SARIMA orders rather than specifying them manually. |
| Prophet | `prophet()` | Calendar seasonality, changing trends, and optional holiday effects. |
| N-BEATS | `nbeats()` | Nonlinear demand patterns learned from historical windows. |
| TSMixer | `tsmixer()` | Temporal patterns and relationships across aligned, related demand series. |
| Chronos-2 | `chronos()` | Zero-shot forecasting with a pretrained time-series foundation model. |

Naive, seasonal naive, moving average, Croston, and TSB are implemented using NumPy and pandas. Exponential smoothing, manually specified ARIMA-family models, and the stationarity test use statsmodels. The six advanced methods delegate fitting or inference to their respective optional backends rather than reimplementing the research architectures from scratch.

## Forecasting workflow

```mermaid
flowchart LR
    A[Historical demand] --> B[Prepare chronological series]
    B --> C[Train / holdout split]
    C --> D[Baseline and candidate models]
    C --> E[Holdout actuals]
    D --> F[Forecasts]
    F --> G[WMAPE, RMSE, bias]
    E --> G
    G --> H[Compare and select model]
    H --> I[Forecast from full history]
```

1. Aggregate observations to a consistent time frequency, such as weekly or monthly demand. Distinguish genuine zero demand from missing records before filling gaps.
2. Inspect level, trend, seasonality, intermittent demand, and known external drivers.
3. Hold out the most recent observations, preserving chronological order.
4. Fit a naive or seasonal-naive baseline alongside suitable candidate models.
5. Evaluate all candidate forecasts over the same holdout horizon using WMAPE, RMSE, and signed bias.
6. Select a method based on out-of-sample performance, stability, and business context. Refit trainable models on the full available history; supply full historical context to zero-shot models.

## Getting started

From the project directory, create a virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` instead of `source`.

The module can be used directly from the project directory without installing it as a separate package.

```python
import forecasting as fc
```

### Optional advanced backends

The base installation does not install deep-learning frameworks or pretrained model weights. Install only the advanced backends you need, or install them together using `requirements-advanced.txt`. Python 3.12 is recommended for an advanced-model environment because the compiled scientific and PyTorch dependencies may have different version support.

```bash
python -m pip install -r requirements-advanced.txt
```

| Method(s) | Install separately | Backend |
| --- | --- | --- |
| TBATS, AutoARIMA | `python -m pip install 'statsforecast>=2.0.3,<3'` | [StatsForecast](https://github.com/Nixtla/statsforecast) |
| Prophet | `python -m pip install 'prophet>=1.1.5,<2'` | [Prophet](https://facebook.github.io/prophet/) |
| N-BEATS, TSMixer | `python -m pip install 'neuralforecast>=3.1,<4'` | [NeuralForecast](https://github.com/Nixtla/neuralforecast) |
| Chronos-2 | `python -m pip install 'chronos-forecasting>=2.0,<3'` | [Amazon Chronos](https://github.com/amazon-science/chronos-forecasting) |

All advanced backends are imported on demand. If a backend is missing, the relevant function raises an installation message without preventing the other methods from running. N-BEATS, TSMixer, and Chronos default to CPU execution. Chronos downloads its pretrained checkpoint on first use if it is not already cached; the module does not download weights on import.

## Rolling-origin benchmarking and automated model selection

`benchmark.py` provides a reproducible benchmarking engine for comparing forecasting approaches on multiple demand patterns. Instead of judging a model from a single train/test split, the engine advances the cutoff date and refits each candidate from the observations available at that cutoff. Every eligible model is scored against the same holdout windows.

### Run the benchmark

```bash
python benchmark.py --output-dir benchmark-results
```

The default CLI uses 96 months of simulated history, a 12-month forecast horizon, a minimum of 48 training observations, and the three most recent complete, nonoverlapping forecast windows. It compares the existing benchmark, statistical, and intermittent-demand methods. Missing optional dependencies are recorded as skipped models.

To include the advanced statistical and neural methods, plus pretrained Chronos-2:

```bash
python benchmark.py --advanced --chronos --output-dir benchmark-results
```

`--chronos` explicitly opts in to pretrained model loading, which may download weights. To prevent downloads, also pass `--chronos-local-only`. For a faster initial experiment, restrict the cases and training budget:

```bash
python benchmark.py --advanced --cases seasonal intermittent --max-folds 2 --neural-steps 30
```

### Rolling-origin design

```text
Fold 1: |------- training -------|--- forecast ---|
Fold 2: |------------ training ------------|--- forecast ---|
Fold 3: |------------------- training -------------------|--- forecast ---|
```

The training window expands at each origin; models never receive the holdout target values. `--step` controls the spacing between origins and defaults to the forecast horizon. A smaller step permits overlapping holdouts; every origin/lead-time forecast is counted as its own prediction instance, even if two forecasts refer to the same target month. Only complete holdouts are used. `--max-folds` retains the most recent complete windows from the configured origin schedule.

| Demand pattern | Simulated behavior |
| --- | --- |
| Stable | Constant demand level with random variation |
| Trend | Growing nonseasonal demand |
| Seasonal | Repeating annual demand cycle |
| Trend + seasonal | Growing level plus an annual cycle |
| Multiple seasonal | Annual and five-month recurring cycles |
| Intermittent | Infrequent nonzero demand events |
| Declining intermittent | Falling probability of nonzero demand (potential obsolescence) |
| Known driver | An advance-known recurring event changes demand |

Models are tested against all applicable cases rather than hard-coded as winners based on these labels. The known-driver case includes a SARIMAX candidate using the preplanned event calendar. TSMixer is evaluated in its single-series mode in this suite; Example 5 demonstrates its separate multivariate interface.

### How a model is selected

1. Validate forecast length, finite values, and pandas date alignment.
2. Pool all actual/forecast pairs across the requested origins. WMAPE and bias are calculated from the pooled demand volume; RMSE is calculated from all squared errors. This avoids giving a very low-volume window the same percentage-error weight as a high-volume one.
3. Rank only models that successfully forecast **every** requested window. Missing dependencies, backend failures, and partial results are shown in the diagnostic tables but never ranked on an easier subset of windows.
4. Choose the lowest WMAPE by default, breaking ties using RMSE, absolute bias, and finally the model name. Alternatively select by RMSE with `--metric rmse`; WMAPE becomes the first tiebreaker. When all evaluated actuals are zero, WMAPE and percentage bias are undefined, so ranking automatically uses RMSE.
5. Optionally apply an absolute-bias eligibility limit. For example, `--max-abs-bias 20` prevents otherwise successful models with aggregate bias greater than +20% or below -20% from winning. A zero-volume evaluation has undefined percentage bias, so the bias limit is not applied in that case.

The leaderboard reports relative error reduction versus seasonal naive where that baseline completed every window and its selection-metric error was nonzero. Positive reduction means lower error than the baseline; negative means worse. Bias constraints do not modify the forecasts themselves.

The selected model is the best **among eligible evaluated candidates**, not a guarantee of superior future performance. Reserve a separate final holdout (not used in model selection) to obtain a less optimistic estimate of deployed performance.

### Example benchmark results

The following is an actual run of the seeded synthetic benchmark with `--advanced --chronos --chronos-local-only` (96 observations, 12-month horizon, three origins, seed 42). This environment had NumPy and pandas but not the statistical/deep-learning backends, so only the six NumPy-based methods completed. All other candidates were explicitly skipped; no advanced-model accuracy is implied.

| Demand pattern | Best available model | WMAPE | RMSE | Bias |
| --- | --- | ---: | ---: | ---: |
| Stable | Croston | 3.04% | 3.69 | -0.53% |
| Trend | Naive | 4.93% | 10.36 | +3.74% |
| Seasonal | Seasonal naive | 6.24% | 7.54 | -0.09% |
| Trend + seasonal | Seasonal naive | 8.83% | 15.01 | +8.37% |
| Multiple seasonal | Naive | 14.90% | 18.12 | +5.92% |
| Intermittent | Moving average | 148.58% | 8.09 | +11.11% |
| Declining intermittent | Naive | 100.00% | 9.76 | +100.00% |
| Known driver | SBA | 9.52% | 19.16 | +3.98% |

In total, 48 of 137 model/case combinations completed, covering 1,728 scored forecast instances; 89 were skipped because their backends were unavailable. The declining-intermittent winner illustrates why WMAPE alone can be misleading for sparse demand: the forecast has 100% underforecast bias, so a stricter bias constraint or a different business objective may be warranted. Results are synthetic and should not be treated as commercial forecast accuracy.

### Use your own demand history

```python
import pandas as pd
import forecasting as fc
from benchmark import default_models, rolling_backtest, synthetic_cases

# Replace with a regularly spaced, chronological pandas Series of actual demand.
history = synthetic_cases()["seasonal"].history

# Reserve an untouched final year for evaluation after model selection.
development, final_test = fc.split(history, test_size=12)
models = default_models(period=12, include_advanced=False)
result = rolling_backtest(development, models, horizon=12,
                          initial_train_size=36, max_folds=3, max_abs_bias=20)

print(result.summary.round(2))
print("Selected model:", result.winner)

if result.winner is not None:
    final_forecast = models[result.winner](development, len(final_test))
    if isinstance(final_forecast, pd.Series):
        assert final_forecast.index.equals(final_test.index)
    print("Untouched final holdout:", fc.score(final_test, final_forecast))
    # Refit only after the independent evaluation, for the actual future horizon.
    future = models[result.winner](history, 12)
    print(future)
```

The result exposes the winner name (or `None` if no model qualifies), the full leaderboard, fold-level metrics and error messages, and every successful prediction. It also accepts custom candidates as a dictionary of callables with the signature `(train_series, steps) -> forecast`. For example:

```python
custom_models = {
    "Naive": fc.naive,
    "Three-month average": lambda train, steps: fc.moving_average(train, steps, window=3),
    "Six-month average": lambda train, steps: fc.moving_average(train, steps, window=6),
}

comparison = rolling_backtest(history, custom_models, horizon=6, initial_train_size=48)
print(comparison.summary)
```

To compare several of your own demand series, call `benchmark_suite()` with a mapping of case names to pandas Series, or `DemandCase` objects for explicit seasonality and known external drivers. Every series has an independent leaderboard and winner. This does not yet implement a global joint model search across a large SKU hierarchy.

### Benchmark outputs

The CLI writes the following CSVs when `--output-dir` is supplied; the same tables are available from `benchmark_suite()` in Python.

| File | Contents |
| --- | --- |
| `summary.csv` | Every model/case combination, aggregate errors, completion status, rank, bias eligibility, runtime, and baseline error reduction |
| `folds.csv` | Each model and forecast origin, training size, test dates, fold-level scores, and failure details |
| `predictions.csv` | Target timestamp, lead time, observed and predicted demand, signed error, model, fold, and case |
| `winners.csv` | Selected model and metrics for each demand pattern, with the number of ranked and requested models |

Forecast-level exports may include business-sensitive actual demand. The default `benchmark-results/` folder is ignored by Git; do not publish real operational data. Use synthetic or properly authorized and sanitized examples in a public repository.

### Example 1: Compare methods on monthly demand

This example generates monthly demand with trend, seasonality, and random variation. The last 12 months are reserved for evaluation; none of their actual demand is used to fit the candidate models.

```python
import numpy as np
import pandas as pd
import forecasting as fc

rng = np.random.default_rng(42)
t = np.arange(72)
demand = pd.Series(
    120 + 1.5 * t + 20 * np.sin(2 * np.pi * t / 12)
    + rng.normal(0, 5, len(t)),
    index=pd.date_range("2019-01-01", periods=len(t), freq="MS"),
    name="demand",
)

train, test = fc.split(demand, test_size=12)
horizon = len(test)

forecasts = {
    "Naive": fc.naive(train, horizon),
    "Seasonal naive": fc.seasonal_naive(train, horizon, period=12),
    "Moving average": fc.moving_average(train, horizon, window=6),
    "SES": fc.simple_exp_smoothing(train, horizon),
    "Holt": fc.holt(train, horizon),
    "Holt-Winters": fc.holt_winters(train, horizon, period=12),
    "SARIMA": fc.sarimax(train, horizon, order=(1, 1, 1),
                         seasonal_order=(0, 1, 1, 12)),
}

results = pd.DataFrame({
    name: fc.score(test, prediction)
    for name, prediction in forecasts.items()
}).T.sort_values("wmape")

print(results.round(2))
```

Each row is evaluated against the same 12 months of actual demand. Lower WMAPE and RMSE indicate smaller forecast errors; bias should generally be close to zero. A more complex model isn't necessarily better than the baseline.

For the baseline methods, the seeded example produces the following holdout results:

| Model | WMAPE | RMSE (units) | Bias |
| --- | ---: | ---: | ---: |
| Naive | 6.77% | 19.22 | +6.42% |
| Seasonal naive | 7.82% | 18.17 | +7.82% |
| Moving average | 11.41% | 28.11 | +11.41% |

Notice that the best baseline depends on the evaluation metric: here the naive forecast has lower WMAPE, while the seasonal-naive forecast has lower RMSE. These numbers are from the synthetic series above and are not claims about real-world forecast accuracy.

Optional visualization (requires `matplotlib`, which is not a core dependency):

```python
import matplotlib.pyplot as plt

comparison = pd.DataFrame({"Actual": test, **forecasts})
comparison.plot(figsize=(12, 5), title="Holdout demand vs. forecasts", ylabel="Units")
plt.tight_layout()
plt.show()
```

### Example 2: Forecast intermittent demand

Service parts and low-volume SKUs often have many zero-demand periods. Conventional trend models may struggle to represent this behavior. Croston-style methods estimate an underlying demand rate by modeling non-zero order sizes and how often demand occurs separately.

```python
import pandas as pd
import forecasting as fc

part_demand = pd.Series([0, 4, 0, 0, 8])

comparison = pd.DataFrame({
    "Croston": fc.croston(part_demand, steps=3, alpha=0.5,
                          bias_corrected=False),
    "SBA": fc.croston(part_demand, steps=3, alpha=0.5),
    "TSB": fc.tsb(part_demand, steps=3, alpha=0.5, beta=0.5),
})

print(comparison.round(2))
```

| Future period | Croston | SBA | TSB |
| --- | ---: | ---: | ---: |
| 1 | 2.40 | 1.80 | 3.38 |
| 2 | 2.40 | 1.80 | 3.38 |
| 3 | 2.40 | 1.80 | 3.38 |

*Illustrative expected demand per period, not a prediction of the exact timing or size of the next order.*

- **Croston:** Separately smooths the size of a positive demand event and the interval between positive demands, then divides the former by the latter. It only updates when positive demand is observed.
- **SBA:** Applies the factor `1 - alpha / 2` to Croston's estimated rate to reduce its upward bias. This is the default behavior of `croston()`.
- **TSB:** Smooths demand size (`alpha`) and the probability of a positive-demand period (`beta`). Its probability estimate updates even when actual demand is zero, allowing the rate to decline as additional zero-demand periods are observed.

All three return a constant expected rate across the requested forecast horizon. They do not predict the individual events or assume that unobserved future periods have zero demand. Demand must be nonnegative; an entirely zero history returns a zero forecast.

### Example 3: SARIMAX with an external driver

Suppose visit counts are influenced by whether a day is a holiday. SARIMAX can model that effect alongside the time-series dynamics by including holiday indicators as exogenous regressors.

```python
import numpy as np
import pandas as pd
import forecasting as fc

rng = np.random.default_rng(1)
dates = pd.date_range("2024-01-01", periods=300, freq="D")
holiday = pd.Series((rng.random(300) < 0.1).astype(float), index=dates)
visits = 100 + 60 * holiday + rng.normal(0, 3, len(dates))

train, test = fc.split(visits, 40)
history_drivers, future_drivers = fc.split(holiday, 40)

forecast = fc.sarimax(
    train,
    steps=len(test),
    order=(1, 1, 1),
    exog=history_drivers,
    future_exog=future_drivers,
)

print(fc.score(test, forecast))
```

Exogenous variables must be known in advance or independently forecast at the time the prediction is made. Pass training and future regressors together, with the same columns in the same order and timestamps corresponding to the demand history and forecast horizon. In this simulated example, the holiday calendar is assumed to be known in advance.

### Example 4: Compare advanced methods on the same holdout

Continue with `train`, `test`, and `horizon` from Example 1. Install the optional backends first. Each model receives only training observations, and the same holdout metrics can be used to compare statistical models, locally trained neural networks, and zero-shot predictions.

```python
advanced = {
    "TBATS": fc.tbats(train, horizon, seasonal_periods=[12]),
    "AutoARIMA": fc.auto_arima(train, horizon, period=12),
    "Prophet": fc.prophet(train, horizon, yearly_seasonality=True),
    "NBEATS": fc.nbeats(train, horizon, input_size=24, max_steps=100),
    "TSMixer": fc.tsmixer(train, horizon, input_size=24, max_steps=100),
    "Chronos-2": fc.chronos(train, horizon),
}

advanced_results = pd.DataFrame({
    name: fc.score(test, prediction)
    for name, prediction in advanced.items()
}).T.sort_values("wmape")

print(advanced_results.round(2))
```

The example is deliberately small for experimentation. Treat the neural network training settings as starting points, not optimized production configurations; longer histories and multiple validation windows are important for a fair comparison. No benchmark results are claimed for these advanced models until their real backends have been run.

#### How the advanced models differ

| Model | Methodology | Key trade-off |
| --- | --- | --- |
| [TBATS](https://nixtla.github.io/statsforecast/src/core/models.html) | Models seasonality through trigonometric terms, with optional Box-Cox transformation, trend, and ARMA residual structure. The wrapper uses AutoTBATS to select a configuration by AIC. | Flexible with multiple cycles, but search can be computationally expensive. For hourly data, try `seasonal_periods=[24, 168]` with sufficient history. |
| [AutoARIMA](https://nixtlaverse.nixtla.io/statsforecast/docs/getting-started/getting_started_short.html) | Searches ARIMA orders using an information criterion; defaults to the backend's AICc and stepwise search. | Less manual specification, but in-sample information criteria do not guarantee lower holdout error. |
| [Prophet](https://facebook.github.io/prophet/docs/quick_start.html) | Decomposes demand into a changing trend, seasonal effects, and optionally a known holiday calendar. | Useful for calendar-driven data with an actual DatetimeIndex; the default forecast is not designed specifically for intermittent demand. |
| [N-BEATS](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nbeats.py) | Learns residual blocks that estimate forecasts directly from previous observations. | Learns nonlinear patterns but requires enough training windows and careful validation. |
| [TSMixer](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/tsmixer.py) | Uses MLP mixing layers to model temporal and cross-series patterns. | Most useful with related series; cross-series information may hurt rather than help if they are unrelated. |
| [Chronos-2](https://amazon-science.github.io/chronos-forecasting/latest/chronos-2/quickstart/) | Uses a pretrained time-series model to forecast from historical context without fitting a new model to each series. | Requires pretrained weights and should be validated on the target domain. This adapter returns the median (0.5 quantile), not a full distribution. |

**TBATS and AutoARIMA:** seasonal periods are expressed as numbers of observations. The module requires at least two cycles of the longest requested seasonal period for TBATS and seasonal AutoARIMA. TBATS disables Box-Cox for zero or negative observations. Use `period=1` for nonseasonal AutoARIMA. Additional constructor options can be passed as keyword arguments.

**Prophet:** the history must be a regularly spaced pandas Series with a timezone-naive `DatetimeIndex`; predictions are generated for the exact future dates at that frequency. An optional holiday table can be passed as `holidays=...` with known past and future calendar events. Other model constructor options include `yearly_seasonality`, `weekly_seasonality`, and `changepoint_prior_scale`.

**Neural models:** `input_size` controls the number of lagged observations and `max_steps` controls training updates. The wrapper requires at least `input_size + steps` observations, but more history is recommended. Both default to CPU training with a reproducible random seed. Optional NeuralForecast model / trainer settings can be passed as keyword arguments, such as `learning_rate` or `accelerator="mps"` on compatible Apple Silicon installations; CPU is the default for portability. The wrappers expect ordinary point-forecast losses and do not currently expose covariates.

**Chronos-2:** this wrapper targets the Chronos-2 checkpoint (`amazon/chronos-2`) and its quantile API, rather than assuming compatibility with every Chronos generation. No fine-tuning is performed. For offline inference after obtaining weights, call `fc.chronos(train, horizon, local_files_only=True)` or supply the local checkpoint path in `model_id`. A previously loaded `Chronos2Pipeline` may also be supplied using `pipeline=...` to avoid reloading it for each forecast. Inference is local; the model files come from the Hugging Face Hub unless a local checkpoint is supplied.

### Example 5: TSMixer for related product demand

The multivariate TSMixer interface accepts a wide DataFrame with one demand series per column and aligned observations per row. In a service-parts scenario, this could represent related product categories. In this synthetic example, the second SKU is correlated with the first. Each SKU's final 12 observations remain in the holdout set.

```python
related = pd.DataFrame({
    "SKU_A": demand,
    "SKU_B": 0.7 * demand + rng.normal(0, 4, len(demand)),
})

panel_train, panel_test = fc.split(related, test_size=12)
panel_forecast = fc.tsmixer(panel_train, steps=12, input_size=24,
                            max_steps=100, n_block=2, ff_dim=64)

# Output preserves each SKU column and extends the chronological index.
print(panel_forecast.head())
print(pd.DataFrame({
    sku: fc.score(panel_test[sku], panel_forecast[sku])
    for sku in panel_train.columns
}).T.round(2))
```

Use related series that are available over the same historical time periods and frequency, with unique column names and finite observations. For a true comparison, evaluate the joint model against independently fitted univariate models for each SKU.

## Forecast evaluation

For actual demand `A` and forecast demand `F`:

| Metric | Calculation | Interpretation |
| --- | --- | --- |
| Weighted mean absolute percentage error (WMAPE) | `100 × sum(abs(A - F)) / sum(abs(A))` | Absolute forecast error relative to total actual volume. Lower is better. |
| Root mean squared error (RMSE) | `sqrt(mean((A - F)**2))` | Error in the original units, with a stronger penalty for large misses. Lower is better. |
| Forecast bias (%) | `100 × sum(A - F) / sum(abs(A))` | Positive = underforecasting; negative = overforecasting; zero = no net bias. |

```python
fc.score([100, 200], [90, 220])
# {'wmape': 10.0, 'rmse': 15.811388300841896, 'bias': -3.3333333333333335}
```

WMAPE is especially useful when evaluating demand volumes: unlike averaging individual percentage errors, it can handle individual zero-actual periods as long as total absolute actual demand is nonzero. Bias complements WMAPE because overforecasting and underforecasting have different consequences for inventory planning. A forecast with zero bias can still have large absolute errors that cancel out.

**Important:** Evaluation helpers match actuals and forecasts by position, not pandas index labels. Confirm date alignment before scoring. Empty, unequal-length, or nonfinite inputs are rejected. WMAPE and percentage bias are undefined when all actuals are zero; use RMSE separately for those evaluation windows.

## Stationarity and model selection

```python
fc.is_stationary(train, alpha=0.05)
```

`is_stationary()` applies the Augmented Dickey-Fuller test, dropping missing values and selecting lag length using AIC. A result of `True` means the test rejects the null hypothesis of a unit root at the selected significance level. A `False` result is not proof of nonstationarity. The test alone does not establish that the series satisfies every assumption of a forecasting model.

For SARIMAX, `order=(p, d, q)` specifies autoregressive order, differencing order, and moving-average order. `seasonal_order=(P, D, Q, s)` adds their seasonal counterparts and cycle length. For example, `s=12` for annual seasonality in monthly data or `s=7` for weekly seasonality in daily data. Without seasonal terms or exogenous regressors, the same function fits an ARIMA model.

For Holt-Winters, additive trend and seasonality are the defaults. Additive seasonality is appropriate when seasonal changes have roughly constant magnitude; multiplicative seasonality represents changes that grow or shrink proportionally with the demand level and requires strictly positive values. Damped Holt is useful when extrapolating a persistent linear trend indefinitely would be unrealistic.

## API reference

| Function | Parameters beyond the history | Returns |
| --- | --- | --- |
| `naive` | `steps` | Last observed value repeated |
| `seasonal_naive` | `steps, period` | Most recent cycle repeated |
| `moving_average` | `steps, window` | Mean of the last `window` observations repeated |
| `simple_exp_smoothing` | `steps, alpha=None` | Smoothed level; alpha fitted if omitted |
| `holt` | `steps, damped=True` | Holt trend forecast |
| `holt_winters` | `steps, period, trend="add", seasonal="add"` | Seasonal exponential smoothing forecast |
| `sarimax` | `steps, order, seasonal_order=(0, 0, 0, 0), exog=None, future_exog=None` | ARIMA-family forecast |
| `croston` | `steps, alpha=0.1, bias_corrected=True` | Croston or SBA demand rate |
| `tsb` | `steps, alpha=0.1, beta=0.1` | Expected intermittent demand |
| `tbats` | `steps, seasonal_periods, **model_kwargs` | Auto-selected TBATS forecast |
| `auto_arima` | `steps, period=1, **model_kwargs` | Auto-selected ARIMA/SARIMA forecast |
| `prophet` | `steps, **model_kwargs` | Prophet point forecast |
| `nbeats` | `steps, input_size=24, max_steps=100, random_seed=42, **model_kwargs` | Locally trained N-BEATS point forecast |
| `tsmixer` | `steps, input_size=24, max_steps=100, random_seed=42, **model_kwargs` | TSMixer point forecast (wide DataFrame for multiple series) |
| `chronos` | `steps, model_id="amazon/chronos-2", device="cpu", local_files_only=False, pipeline=None` | Zero-shot median forecast |
| `split` | `test_size` | Chronological training and test partitions from a pandas Series or DataFrame |
| `is_stationary` | `alpha=0.05` | Boolean ADF test result |
| `wmape`, `rmse`, `bias` | `actual, forecast` (two inputs) | Individual metric as a float |
| `score` | `actual, forecast` (two inputs) | Dictionary with all three metrics |

Forecasting methods expect a single series in chronological order unless otherwise noted; `steps` is the number of future periods, and seasonal periods/windows are measured in observations. Smoothing factors `alpha` and `beta` are in `(0, 1]` for the intermittent methods. A regular pandas time index is recommended. The NumPy-based and advanced methods return a pandas Series when given a pandas Series (extending regular date, period, or range indexes), or a NumPy array for array-like inputs. Advanced methods reject duplicate or unsorted indexes and irregular date or period histories. Prophet specifically requires a DatetimeIndex; TSMixer additionally supports a wide DataFrame and preserves its columns. The statsmodels-backed methods use statsmodels' native forecast output.

## Project structure

```text
forecasting-module/
├── forecasting.py                 # Models, optional backend adapters, evaluation
├── benchmark.py                   # Rolling-origin backtesting, model selection, CLI
├── test_forecasting.py            # Core forecasting tests
├── test_advanced_forecasting.py   # Adapter tests and backend smoke tests
├── test_benchmark.py              # Rolling-origin, ranking, validation, export tests
├── requirements.txt               # NumPy, pandas, statsmodels
├── requirements-advanced.txt      # Optional advanced backends
├── .gitignore                     # Exclude local environments and benchmark exports
└── README.md                      # Documentation and usage examples
```

## Testing

Run the test suite from the project directory:

```bash
python -m unittest -v
```

The tests cover:

- Known WMAPE, RMSE, and bias calculations, including input validation and array shapes.
- Baseline forecasts, seasonal repetition, forecast indexes, and invalid horizons/windows.
- Hand-calculated Croston, SBA, and TSB estimates, including all-zero demand and the impact of trailing zero-demand periods.
- Stationarity testing on simulated white noise and a random walk.
- Holt and simple exponential smoothing behavior on simulated series.
- Holt-Winters and SARIMA comparisons against a seasonal-naive baseline using statsmodels' bundled atmospheric CO₂ dataset.
- A synthetic holiday example that checks whether including a relevant external driver improves the forecast.
- Advanced adapter tests using mocked backends to check model arguments, chronological data preparation, point-forecast extraction, missing-dependency errors, and multivariate column alignment.
- Real-backend smoke tests for the six advanced methods, checking finite forecast values and index alignment when those packages are available.
- Rolling-origin training cutoffs, pooled metrics, absence of holdout target leakage, zero-demand fallback, bias limits, partial model failures, deterministic ranking and CSV export.

Tests for real backends are explicitly skipped if the relevant package is not installed. Adapter tests run without advanced dependencies; they test the integration contract, not model accuracy. Chronos smoke testing also requires explicit opt-in because it may download pretrained model weights:

```bash
RUN_CHRONOS_SMOKE=1 python -m unittest test_advanced_forecasting.BackendSmokeTests.test_chronos -v
```

These tests exercise specific examples, not universal guarantees that one model will outperform another.

## Scope and future improvements

The module focuses on **point forecasting**, with univariate methods, optional external regressors for SARIMAX, calendar effects for Prophet, and multivariate TSMixer for aligned related series. The benchmarking engine supports expanding-window cross-validation, transparent model eligibility, and model selection with configurable WMAPE/RMSE objectives and bias limits. TBATS and AutoARIMA search within their own model families, but cross-model hyperparameter tuning, automated large-scale SKU batch processing, and prediction intervals remain outside the current implementation. Statistical and neural models may require sufficient clean history and can produce negative forecasts or convergence warnings. For nonnegative demand planning, evaluate any clipping or alternative model as part of validation rather than silently modifying predictions.

Potential extensions:

- Multi-horizon comparisons and automated hyperparameter tuning with nested validation.
- Demand-pattern classification using average demand interval (ADI) and squared coefficient of variation (CV²).
- Portfolio-level WMAPE and bias reporting across SKU, product family, and location.
- Forecast intervals, demand uncertainty, and inventory decisions based on service-level targets.
