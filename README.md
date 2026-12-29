# Flight Delay Prediction

Predicts, **the day before departure**, whether a US domestic flight will arrive 15 or more minutes late. It is built on 14.1 million real flights from October 2024 to September 2026.

![Dashboard](docs/dashboard.png)

**Dashboard:** open [`docs/index.html`](docs/index.html) in a browser. It is one self-contained file that works offline.

## Results

Scored on 1,769,836 flights from July to September 2026, which were not used for training or tuning. 26.1% of them were late.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Historical-rate baseline | 0.675 | 0.399 | 35.8% | 70.3% | 0.474 |
| Logistic regression | 0.708 | **0.447** | 41.7% | 61.1% | 0.495 |
| LightGBM | **0.714** | 0.446 | 39.4% | 70.7% | **0.506** |

- **The ranking is useful.** The tenth of flights that LightGBM rates riskiest were late 52.5% of the time, against 6.8% for the tenth it rates safest.
- **LightGBM only just beats logistic regression.** Most of the gain over the baseline comes from the features, not the algorithm.
- **The best single signal is a flight's own record**: how often the same flight number on the same route was late over the previous eight weeks.
- **Weather adds a little.** On flights between the 50 busiest airports, adding weather raised ROC-AUC from 0.721 to 0.735. That uses the weather that actually happened, so a real forecast would help less.
- **Leave early.** 9% of flights scheduled in the 05:00 hour arrived late, rising to 32% in the 19:00 hour.

![Predicted and actual delay rate by risk group](reports/figures/risk_deciles.png)

## How it works

1. **Data.** 24 monthly files from the US Bureau of Transportation Statistics. The 224,727 cancelled and 40,149 diverted flights count towards airport traffic but are not predicted, as they have no arrival delay.
2. **Features.** 28 inputs: schedule, route, holidays, airport traffic, and recent late rates for the airline, airports, route and flight number.
3. **No leakage.** Actual departure time, taxi times and delay causes are never used. Late rates stop two days before the flight, because the day before is still in progress when the prediction is made. A test flips later outcomes and checks that the features do not change.
4. **Split by time.** October and November 2024 only seed the late rates. Models train on December 2024 to March 2026, are tuned on April to June 2026, and are tested on July to September 2026.
5. **Thresholds.** Each model's cut-off maximises F1 on the tuning months. The dashboard has a slider for other trade-offs.

## Run it

Needs Python 3.12, about 1 GB for downloads, and at least 16 GB of RAM (the feature step alone uses about 7 GB). A full run took about 40 minutes, two thirds of it downloading.

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

This downloads the data (no account or key needed), trains the models and rebuilds the dashboard. Use `--from train` to restart at a later step. Run the tests with `pytest`; they need no download.

## Project layout

```
run_pipeline.py        runs every step in order
src/flightdelay/       download, clean, features, weather, train, evaluate, dashboard
notebooks/             data exploration, already executed
reports/               metrics, tables and figures from the last run
docs/index.html        the dashboard
data/sample/           5,000 cleaned flights, to show the format
tests/                 unit tests, including the leakage check
```

Raw data, processed data and trained models are not in the repository; the pipeline recreates them.

## Limits

- Storms, late incoming aircraft and crew problems are mostly unknown the day before, which caps the accuracy of any such model.
- At the default threshold LightGBM flags 47% of flights, and about 6 in 10 of those arrive on time. Treat the output as a risk score, not a yes or no.
- It is slightly overconfident about the riskiest flights: 57.5% predicted against 52.5% actual.
- The test covers one summer quarter, so winter performance is not measured.
- The late rates assume outcomes are known within two days. Airlines have that; the public files are published weeks later.

## Sources

- [BTS On-Time Performance](https://www.transtats.bts.gov/)
- [Open-Meteo historical weather](https://open-meteo.com/) (CC BY 4.0)
- [OurAirports](https://ourairports.com/data/) (public domain)

Code is under the [MIT licence](LICENSE).
