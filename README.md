# Short-Term Load Forecasting

Hourly electricity demand forecasting in PyTorch, wrapped in a Streamlit app.
Three models are included: a CNN-LSTM hybrid, a BiLSTM with attention, and a
plain BiLSTM baseline. All three take a 168 hour (7 day) input sequence over 21
features.

## Models

| Model | Architecture | Test MAPE | R² |
|---|---|---|---|
| BiLSTM + Attention | 3-layer BiLSTM, softmax attention, BatchNorm dense head | 2.13% | 0.9774 |
| CNN-LSTM hybrid | 1D CNN (64 filters, kernel 3, pool 2) into a 2-layer LSTM | 2.17% | 0.9752 |
| BiLSTM baseline | 2-layer BiLSTM, last output | 2.98% | 0.985 |

Those numbers, and the evaluation plots in `saved_models/`, come from the
original training run on real load data. **The history and scalers in this repo
are demo data** built by `generate_demo_data.py`, so the interactive forecast
won't reproduce them. The app says so on the evaluation tab. Everything else,
the architectures, the training pipeline and the results above, is the real
work.

## Features

Six exogenous time features (`hour_sin/cos`, `month_sin/cos`, `day_of_week`,
`holiday`), one weather feature (`heat_index_sq`, the squared Rothfusz heat
index from temperature and humidity), eleven lags and two rolling means.

The lags are grouped deliberately: 1 to 5 hours for recent momentum, 23 to 25
for the same hour yesterday, and 167 to 169 for the same hour last week. The
±1 hour spread around the daily and weekly marks gives the model something to
interpolate against when a day shifts slightly.

Everything is min-max scaled. The target is inverse-transformed using the
scaler's stored range for the demand column alone rather than round-tripping
the whole feature matrix.

## Forecasting

Weather comes from Open-Meteo for the first 16 days. Past that the app
generates weather from monthly climate normals, so the horizon isn't capped.

If the forecast window doesn't start where the history ends, the gap is filled
from the same week a year earlier, scaled by a year-on-year growth factor
derived from the last 30 days and clipped to ±15% so a bad month can't run away
with it.

The multi-step loop is recursive, but lag features are held to observed history
rather than being fed from the model's own predictions. Feeding predictions
back in compounds small biases into a visible upward drift over a few days.
Holding the lags costs some responsiveness and is the right trade for a
multi-day horizon.

Results come with daily and weekly aggregation, an hour-of-day profile, and CSV
export.

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Data and model weights are committed, so it runs as-is. `python
generate_demo_data.py` rebuilds the demo series and refits the scalers.

## Layout

```
app.py                     model definitions, feature pipeline, forecast loop, UI
generate_demo_data.py      demo series generator and scaler refit
saved_models/
  *.pth                    trained weights
  *_config.json            architecture and training history
  *_scaler.pkl             fitted MinMaxScaler
  *_eval.png, *_train.png  evaluation and training plots
```
