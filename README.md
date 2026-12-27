# Traffic prediction for Indian cities with scarce data

[![tests](https://github.com/abhishek-k11/Traffic-Flow-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/abhishek-k11/Traffic-Flow-Prediction/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

**[Open the live app](https://indian-traffic-prediction.streamlit.app/)**

<a href="https://asterwoin.com/"><img src="assets/badge.svg" alt="Abhishek Kumar, asterwoin.com" height="52"></a>

Most traffic forecasting research relies on dense road sensors in places like California. Indian cities rarely have open data like that. This project uses real data from Delhi, Bengaluru and three more large cities to ask how far you can get with much less.

| Question | City | Answer |
|---|---|---|
| What forecasts best with a few days of data? | Delhi | A ready-made model, Chronos-3, used as downloaded. Averaged over history lengths, it beats the models built here on all 10 test days. |
| How many roads are needed to train a forecaster? | Delhi | About 100, if they are spread out. They work better than 988 roads from one area. |
| Can a model trained in California forecast Indian traffic? | Delhi | It works without any Delhi training, but no clear win over simple methods was proven. |
| Do road connections improve the forecast? | Delhi | No. The graph version is slightly worse. |
| How many ward pairs must be measured? | Bengaluru | With 10%, the rest are estimated with a 2.5 minute average error. |
| What about wards with no data? | Bengaluru | A simple nearest-trips method beats the neural networks. |
| How fast does data go stale? | Bengaluru | Year-old data plus a 1% refresh is about as good as re-measuring 20–40%. |
| Which pairs should be measured first? | Bengaluru | Spread them out. Surveying from a few sites gives clearly worse estimates. |
| Did traffic get worse from 2016 to 2018? | Bengaluru | No steady rise. By late 2018 the same trips took about 8% less time than two years earlier. |
| Does spreading measurements out help elsewhere? | Mumbai, Delhi, Bengaluru, Hyderabad, Kolkata | Yes. For estimating trip times it won in all five cities, in every random draw. |
| Can the error range be trusted? | Bengaluru | Yes for similar trips. No for wards with no data. |

## Watch the video

[![Watch the 95 second video: who is stuck the most at 6 pm?](assets/video-thumbnail.jpg)](assets/project-video.mp4)

*95 seconds: five Indian cities compared hour by hour, Bengaluru ward by ward, Delhi road by road, and what the study found.*

## Interactive maps

![Maps of forecast traffic in Delhi and travel times in Bengaluru](results/figures/app_maps.png)

*Left: forecast vehicles per hour on 24,938 road segments in Delhi. Right: travel time at 6 pm from one Bengaluru ward (orange). Darker is more traffic, or longer.* [Open it online](https://indian-traffic-prediction.streamlit.app/), or start it on your computer with `streamlit run app.py`.

## Delhi: forecasting traffic flow from a few days of data

Hourly GPS probe counts on 24,938 road segments (1,400 km of road, counting each direction separately) in central, south and inner east Delhi, August 2024. That is about 330 square kilometres, not the whole city. Each of the last 10 days is forecast in turn, 1 to 3 hours ahead, by models that saw only the days just before it.

![Error against days of Delhi data](results/figures/delhi_history.png)

Total error as a share of total traffic (WAPE, lower is better):

| Model | 2 days | 3 days | 5 days | 7 days | 10 days |
|---|---|---|---|---|---|
| Last hour | 28.1% | 28.1% | 28.1% | 28.1% | 28.1% |
| Same hour yesterday | 21.4% | 21.4% | 21.4% | 21.4% | 21.4% |
| Average by hour, weekday or weekend | 20.8% | 21.0% | 19.9% | 18.1% | 17.9% |
| Gradient boosting, Delhi only | 19.8% | 19.0% | 17.8% | 17.4% | 16.2% |
| Network, Delhi only | 25.8% | 19.3% | 17.6% | 17.1% | 16.1% |
| Network, California only | 18.3% | 18.2% | 18.2% | 18.2% | 18.2% |
| Network, California then Delhi | 20.1% | 19.3% | 17.5% | 17.2% | 15.9% |
| **Chronos-3 tiny, ready-made** | **15.5%** | **15.2%** | **14.6%** | **13.5%** | **13.1%** |

Chronos-3 is slow, so this table uses 1,000 roads drawn at random, the same ones for every method. All other methods also ran on all 24,938 roads. Those errors are up to 0.6 points higher, with a near-identical ranking ([results/delhi_wide.json](results/delhi_wide.json)).

- **The ready-made model wins at every history length.** Chronos-3 is a general forecasting model from Amazon, used here as downloaded. With 2 days of data it is slightly better than the best model built here is with 10.
- **The California network also works in Delhi without any Delhi training**, but its lead over simple methods is not proven.
- **With 10 days of data, local training pays off.** Gradient boosting then beats the California network by 1.9 points, on 9 of 10 days (corrected p = 0.10, so strong but not conclusive).

#### Which differences are statistically real?

Each day's error is averaged over the history lengths, and methods are compared on the same 10 test days with an exact Wilcoxon signed-rank test, Holm-corrected for the 7 comparisons. The study was first done on 988 roads in central Delhi. The last column shows whether the difference was also significant there.

| Comparison | Difference in error, points (95% interval) | Days won | Corrected p | Significant in central Delhi? |
|---|---|---|---|---|
| Chronos-3 vs gradient boosting | −3.7 (−4.9 to −2.6) | 10 of 10 | **0.014** | yes |
| Chronos-3 vs California only | −3.8 (−4.9 to −2.7) | 10 of 10 | **0.014** | yes |
| Chronos-3 vs California then Delhi | −3.7 (−5.1 to −2.3) | 10 of 10 | **0.014** | yes |
| California then Delhi vs Delhi only | −1.3 (−3.3 to −0.1) | 9 of 10 | 0.15 | yes |
| California then Delhi vs gradient boosting | −0.1 (−0.5 to +0.6) | 8 of 10 | 0.39 | no |
| California only vs gradient boosting | +0.1 (−1.1 to +1.2) | 4 of 10 | 0.62 | no |
| California only vs average by hour | −1.5 (−3.2 to +0.2) | 7 of 10 | 0.39 | no |

**Chronos-3's lead holds in both areas. The gain from California pre-training does not.** It was significant in central Delhi, but on the wider area it comes mostly from the 2-day case and is gone by 7 days.

This overall test was added after the first analysis, which tested every history length separately. With so many comparisons and only 10 days, that version could not call any result significant, however consistent. Both are in [results/delhi_significance.json](results/delhi_significance.json). Test days share training days, so the true uncertainty is somewhat larger than shown.

#### A few roads are enough for training, if they are spread out

Models were trained on 10 days from a limited set of roads, then tested on 7,099 other roads. Test roads share no uninterrupted stretch with training roads and lie outside central Delhi.

![Error on unseen roads against number of training roads](results/figures/delhi_few_roads.png)

| Training roads | Network, California then Delhi | Gradient boosting |
|---|---|---|
| 10, spread out | 18.1% | 18.0% |
| 100, spread out | 16.6% | 16.7% |
| 1,000, spread out | 16.1% | 16.3% |
| 17,477, spread out | 16.0% | 16.4% |
| 988, all from one area (30 areas tried) | 17.4% | 17.7% |
| 988, central Delhi | 18.1% | 18.2% |

- **100 roads spread over the area get within 0.6 points of using all 17,477.** From about 1,000 roads there is nothing more to gain.
- **The same number of roads from one compact area is clearly worse**: by 1.3 points on average, on all 10 days (corrected p = 0.012). Even 100 spread-out roads beat 988 from one area.
- **More places help steadily.** With the number of roads fixed at 990, taking them from 1, 3, 10, 30 or 100 places gives errors of 17.8%, 17.1%, 16.7%, 16.3% and 16.3%. About 30 places are enough.
- **The penalty grows with distance.** Compared with roads from 100 places, training in one place costs 0.2 points within 500 metres of it and 1.8 points beyond 8 km.
- **For a city with little data**, this suggests collecting training data from a few roads across the city, not from many roads in one district. The Bengaluru survey test below points the same way.
- The unseen roads still need their own recent counts as input. What carries over is the trained model, not the measurements.

![Actual and forecast total traffic over ten days](results/figures/delhi_forecast.png)

*All roads added together, one hour ahead, using 10 days of history. Totals are easier to predict than single roads: the error here is 6%.*

### Closer tests in central Delhi

The next three tests use the 988 segments around Kartavya Path. They were not repeated on the wider area.

#### Road connections do not help

The same network was trained with and without messages between connected roads:

| Network, California then Delhi | 2 days | 5 days | 10 days |
|---|---|---|---|
| With road connections | 23.4% | 19.9% | 17.8% |
| Without | **22.6%** | **19.3%** | **17.6%** |

Averaged over history lengths, the version with connections is 0.5 points worse, a small but significant difference (corrected p = 0.039). A likely reason is that neighbours carry little new information at hourly resolution. Where one segment leads straight into the next, their counts typically differ by only 1.4%. That close match is also good evidence that the data and the road links are genuine. It means the 988 segments behave more like about 390 separate streams of traffic. On the wider area the typical difference is 2.1%, with about 7,500 streams.

#### Festivals change traffic, but are not like weekends

Traffic ran at about 83% of its usual level on Independence Day and 89% on Janmashtami. Telling gradient boosting to treat them as weekend days did not help: the average error went from 17.7% to 18.0% with 10 days of history, and from 19.9% to 23.0% on Janmashtami itself. The test period has only one festival, so this is an observation, not a general result.

#### Rain did not improve the forecast

| Gradient boosting, inputs | 5 days of history | 10 days |
|---|---|---|
| Traffic only | **20.2%** | **17.7%** |
| Plus festivals | 20.4% | 18.0% |
| Plus rain | 20.6% | 18.6% |
| Plus both | 20.5% | 18.9% |

The models were given the recorded rain for the hours being forecast, so this is already a best case. Counts in heavy rain were about 4% above usual, but that rests on only 12 daytime hours. It rained on every one of the 20 days, so there is little dry weather to compare with, and the rain figures are an estimate for a wide area, not a gauge on these roads. A longer period could give a different answer.

## Bengaluru: estimating travel times from sparse measurements

Travel times between 198 wards for every hour of the day, from Uber Movement.

![Map of evening congestion by ward, and travel time by hour](results/figures/bengaluru_congestion.png)

*October to December 2018. At 6 pm the median trip takes 2.2 times as long as at 2–4 am. The eastern and south-eastern wards are hit hardest.*

#### With 10% of ward pairs measured, the rest can be estimated to within 2.5 minutes on average

![Error against share of ward pairs observed](results/figures/bengaluru_scarcity.png)

Mean absolute error in minutes on ward pairs hidden from the model (mean ± standard deviation over 5 random splits):

| Model | 1% observed | 5% | 10% | 20% | 80% |
|---|---|---|---|---|---|
| Distance only | 5.00 ± 0.12 | 4.94 ± 0.06 | 4.93 ± 0.06 | 4.92 ± 0.07 | 4.92 ± 0.06 |
| Nearest trips | 3.95 ± 0.12 | 3.18 ± 0.05 | 2.87 ± 0.05 | 2.56 ± 0.05 | 1.96 ± 0.02 |
| Gradient boosting | **3.94 ± 0.05** | 3.11 ± 0.07 | 2.86 ± 0.05 | 2.65 ± 0.04 | 2.46 ± 0.03 |
| Ward network, no graph | 4.26 ± 0.11 | 3.17 ± 0.06 | 2.63 ± 0.04 | 2.16 ± 0.01 | 1.72 ± 0.03 |
| Ward graph network | 4.22 ± 0.21 | **3.04 ± 0.07** | **2.47 ± 0.04** | **2.10 ± 0.01** | **1.69 ± 0.02** |

- Neural networks are worth using from about 5–10% coverage. Below that, simple methods are better.
- Sharing information between bordering wards helps most around 10% coverage (6% lower error) and little once data is plentiful.

#### For wards with no data, a simple method wins

20% of wards were hidden completely. Error in minutes:

| Model | One end in a hidden ward | Both ends hidden |
|---|---|---|
| Distance only | 4.88 ± 0.10 | 4.71 ± 0.22 |
| **Nearest trips** | **2.43 ± 0.09** | **3.14 ± 0.19** |
| Gradient boosting | 2.96 ± 0.01 | 3.40 ± 0.08 |
| Ward network, no graph | 2.81 ± 0.12 | 3.47 ± 0.22 |
| Ward graph network | 2.61 ± 0.14 | 3.26 ± 0.26 |

The graph improves the neural network here, but averaging the five trips with the closest endpoints is still better. A more complex model is not automatically the right choice for areas without data.

#### Year-old data stays useful if you refresh 1% of it

![Error of old data by quarter](results/figures/bengaluru_staleness.png)

Using a Q4 2017 reading unchanged for Q4 2018 gives an error of 2.83 minutes. Rescaling it by the hourly change seen on just 1% of ward pairs cuts that to 1.76. On the same test trips, a model trained only on fresh data gets 1.96 with 20% coverage and 1.68 with 40%.

So for a city with an old survey, re-measuring a small sample can be worth about as much as measuring 20–40% of ward pairs again.

#### Travel times did not rise steadily from 2016 to 2018

![Typical trip time and evening congestion by quarter](results/figures/bengaluru_trend.png)

A Spark job over all 12 raw files (9.8 million rows) follows the same 692,271 trip-hours through every quarter, so new trips joining the data cannot distort the result.

| Same season, two years apart | Change in travel time |
|---|---|
| Q1 2016 to Q1 2018 | +2.6% |
| Q2 | −3.2% |
| Q3 | −7.9% |
| Q4 | −7.6% |

- **The evening peak did not ease.** At 6 pm trips took 2.27 times as long as at night in Q4 2016, and 2.23 times in Q4 2018.
- **So "less congestion" is not the obvious reading.** Between those quarters trips at 2 am sped up by about 10%, as much as those at 6 pm. That could mean better roads or routes, but also a change in how Uber measured or in who was driving. The data cannot tell these apart.
- **The change differs by area.** Trips starting in the west, such as Basaveshwara Nagar, took about 15% less time at 6 pm. In the east, K R Puram and Basavanapura did not improve.

#### Spread measurements out

Error in minutes on hidden ward pairs, by how the measured pairs were chosen (ward graph network, 5 runs):

| Survey design | 1% measured | 2% | 5% | 10% |
|---|---|---|---|---|
| Random pairs | 3.99 ± 0.10 | 3.74 ± 0.17 | 3.04 ± 0.03 | 2.54 ± 0.05 |
| Evenly spread over the map | 4.02 ± 0.24 | 3.78 ± 0.10 | 3.11 ± 0.07 | 2.49 ± 0.03 |
| All trips touching a few wards | 4.51 ± 0.08 | 3.97 ± 0.13 | 3.31 ± 0.10 | 2.77 ± 0.05 |

Measuring only at a few sites is worse at every budget. Careful even spreading is no better than random for the network; it helps the nearest-trips method slightly (2–3%).

#### Spreading out also wins in Mumbai, Delhi, Hyderabad and Kolkata

Uber travel times for five cities, weekdays of July to September 2019. A city measures all trips that touch 10 areas. The 10 areas either sit side by side or are spread over the city, with the same number of trips in both cases. The models are scored on trips between areas they never saw (gradient boosting, mean of 12 random draws, error as a share of total trip time).

| City | Areas | Trip time at 6 pm against 2–4 am | Estimate: side by side | Estimate: spread out | Forecast: side by side | Forecast: spread out |
|---|---|---|---|---|---|---|
| Mumbai | 695 | 2.08 | 22.4% | 14.9% | 9.7% | 8.7% |
| Delhi | 290 | 1.95 | 18.0% | 15.0% | 8.2% | 7.8% |
| Bengaluru | 198 | 2.28 | 15.7% | 12.4% | 7.3% | 6.9% |
| Hyderabad | 145 | 1.84 | 14.9% | 13.8% | 7.2% | 7.0% |
| Kolkata | 141 | 2.10 | 13.3% | 11.3% | 8.2% | 7.7% |

- **Estimate** fills in the times of unmeasured trips. Spreading out won in all 12 draws in every city (corrected p = 0.015 each).
- **Forecast** predicts the next 3 hours from a trip's own last 6 hours, like the Delhi road study. Spreading out had the lower error in all five cities, but the gain is small: 0.2 to 0.9 points. It is significant in Mumbai, Delhi and Bengaluru, not in Hyderabad (p = 0.54) or Kolkata (p = 0.10).
- With only 5 spread-out areas against 10 side by side, results are mixed: clearly better in Mumbai and Kolkata, no difference in Hyderabad.

Run it with `python scripts/download_data.py --only india` (1 GB) and `python scripts/india_cities.py`. Results are in [results/india_cities.json](results/india_cities.json).

#### Error ranges work, except where there is no data

Each estimate can come with a 90% range from split conformal prediction. The table shows how often the true value falls inside it.

| Test | All trips | Under 2 km | 2–4 km | Touching wards | Average width |
|---|---|---|---|---|---|
| Hidden pairs, 5% observed | 89.9% | 94.2% | 89.7% | 88.1% | 14.5 min |
| Hidden pairs, 20% observed | 90.2% | 92.2% | 86.2% | 89.6% | 9.9 min |
| Hidden pairs, 80% observed | 89.8% | 88.9% | 85.3% | 83.6% | 7.5 min |
| **Wards with no data** | **73.9%** | 81.7% | 66.6% | 77.6% | 7.6 min |

- **An average can hide a failure.** The first version used one margin for all trips. It also scored 90% overall, but only about 45% for trips under 2 km, because relative errors are far larger on short trips. The range now depends on distance and on whether the wards touch, which also made it about 15–20% narrower.
- **For wards without data, a range that claims 90% is right only 74% of the time.** The method assumes new trips resemble measured ones, and there they do not.
- **One trip in ten still falls outside.** Hudi to Devasandra at 6 pm, the example shown first in the app, is one: with 80% of pairs observed the estimate is about 14 minutes, while 26 were measured.

## Check on a standard benchmark: PEMS08

170 California freeway sensors. The model reads the last hour and predicts vehicle counts for the next hour, on the last 20% of the timeline.

| Model | MAE | RMSE | MAPE | MAE at 60 min |
|---|---|---|---|---|
| Last value | 25.23 | 38.67 | 15.6% | 34.61 |
| Historical average | 23.25 | 40.59 | 14.5% | 23.22 |
| Linear regression | 22.38 | 34.23 | 15.0% | 30.37 |
| GRU | 21.86 | 34.02 | 13.7% | 29.25 |
| Network, no graph | 14.64 | 23.95 | 9.5% | 16.26 |
| **STGraphNet** | **14.54** | **23.64** | **9.4%** | **16.04** |

Knowing which sensor it is and what time it is explains nearly all of the gain. The road graph adds under 1% here, from a single training run each, so that difference may be noise.

![Forecast and actual flow for one sensor](results/figures/pems08_forecast.png)

*The sensor shown has the median error over these two days, so it is neither a best nor a worst case.*

## Run it

```bash
git clone https://github.com/abhishek-k11/Traffic-Flow-Prediction.git
cd Traffic-Flow-Prediction
pip install -e ".[app,dev]"

python scripts/download_data.py      # all three datasets, checksums verified
streamlit run app.py                 # interactive maps of Delhi and Bengaluru
```

Reproduce every number and figure (CPU is enough):

```bash
python scripts/delhi_experiments.py                       # central Delhi
python scripts/delhi_graph.py                    # road connections, about 30 minutes
pip install -e ".[foundation]" && python scripts/delhi_chronos.py     # about 2 hours on a laptop CPU
python scripts/delhi_wide.py                     # all 24,938 roads, about 2 hours
python scripts/delhi_chronos.py --area wide      # 1,000 random roads, about 2 hours
python scripts/delhi_spread.py                   # 990 roads from 1 to 100 places, about 1 hour
python scripts/delhi_events.py                   # festivals and rain
python scripts/delhi_significance.py
python scripts/bengaluru_experiments.py
python scripts/train.py --model stgraphnet       # PEMS08 models
python scripts/train.py --model stnet_nograph
python scripts/train.py --model gru --epochs 12
python scripts/evaluate.py
python scripts/make_figures.py
```

`make` has shortcuts for these: `make data`, `make experiments`, `make train`, `make figures`, `make test`, `make lint`. Needs Python 3.12 or newer. To check code style before each commit, run `pip install pre-commit && pre-commit install`.

Trained PEMS08 models are in `checkpoints/`, so `evaluate.py` also works without training.

## Prediction API

```bash
pip install -e ".[api]"
uvicorn api:app                      # then open http://localhost:8000/docs
```

or with Docker, which needs no datasets:

```bash
docker build -t traffic-api .
docker run --rm -p 8000:8000 traffic-api
```

| Request | Returns |
|---|---|
| `GET /bengaluru/travel-time?origin=Hudi&destination=Devasandra&hour=18` | Travel time in minutes, with a 90% range |
| `GET /bengaluru/wards` | The 198 ward names |
| `POST /delhi/forecast` | Vehicle counts on one road for the next 3 hours, from its last 24 hours |
| `GET /health` | Whether the service is running |

The Delhi endpoint uses the small network trained on California and then Delhi, not Chronos-3. It is trained on all 24,938 Delhi segments. Chronos-3 is more accurate (13.1% against 15.9% error with 10 days of history), but slower and a much larger download. Delhi forecasts are only meaningful for roads like those in the training area. Rebuild both models with `python scripts/train_serving.py`.

## Running several copies with Kubernetes

Turn on Kubernetes in Docker Desktop, then:

```bash
docker build -t traffic-api:local .
kubectl apply -f k8s/api.yaml
kubectl rollout status deployment/traffic-api
python scripts/check_cluster.py --seconds 60     # counts which copy answers
kubectl delete -f k8s/api.yaml                   # remove everything
```

Three copies of the API share the requests. A copy that stops answering is restarted, a deleted copy is replaced, and an update starts new copies before stopping old ones. Each runs without root rights and with a read-only file system.

GitHub checks this on every push: it deletes one copy, then restarts all of them, while requests keep coming. At most 2 requests may fail. The API is small enough to run without Kubernetes. This is how it would run at scale.

## Live-style streaming with Kafka

```bash
python scripts/download_data.py --only delhi
docker compose up --build --detach
docker compose logs --follow watch       # Ctrl+C stops watching
docker compose down                      # stop everything
```

```mermaid
flowchart LR
    A[replay<br>counts, hour by hour] --> B[(Kafka<br>delhi.counts)]
    B --> C[forecast<br>next 3 hours per road]
    C --> D[(Kafka<br>delhi.forecasts)]
    B --> E[watch<br>forecast against actual]
    D --> E
```

This replays August 2024, it is not live data. One replayed hour takes one second (`HOUR_SECONDS` changes that). The model saw only the first 10 days and is scored on the last 10: its one-hour-ahead error is 15.7%, the same as when it runs offline, against 24.6% for "same hour yesterday".

- Each road is a message key, so its readings stay in order, and up to three forecasters can share the work: `docker compose up --detach --scale forecast=3`.
- Repeated and late messages are ignored. A missing hour restarts that road's 24-hour history.
- A restarted forecaster rebuilds its memory by reading the topic again.

## Large-file processing with Spark

```bash
python scripts/download_data.py --only bengaluru --raw      # original files, 344 MB
docker compose run --build --rm spark
```

The job checks and cleans the 12 quarterly files, saves them as Parquet split by quarter, and writes [results/bengaluru_trend.json](results/bengaluru_trend.json). Its results match a separate NumPy calculation. This data also fits in memory, so Spark is a choice here and not a need. The same job would run on a cluster with more cities or daily data.

## Experiment tracking

```bash
pip install -e ".[tracking]"
python scripts/track_results.py                          # load all saved results
mlflow ui --backend-store-uri sqlite:///mlflow.db        # then open http://localhost:5000
```

Every method becomes one MLflow run, grouped by city, with its error curve and source file. To record a new training run as well, add `--track`, for example `python scripts/train.py --model stgraphnet --seed 1 --track`. Everything is stored on your computer.

## How it works

**Road network (Delhi).** A small network that corrects a "same hour yesterday" forecast. It sees only a road's last 24 hours divided by that road's average, plus the hour and weekend flags. Because nothing in it refers to a particular road, the same weights run in California and Delhi.

**Ward graph network (Bengaluru).** A distance formula gives a first estimate for each hour, and the network learns a correction.

```mermaid
flowchart LR
    A[Learned vector per ward] --> B[2 rounds of sharing<br>between bordering wards]
    B --> C[Origin + destination vectors]
    D[Trip geometry] --> E[MLP]
    C --> E
    E --> F[Correction for 24 hours]
    G[Distance formula] --> H[Travel time]
    F --> H
```

**STGraphNet (PEMS08).** Encodes each sensor's last hour with embeddings for sensor, time of day and weekday. Three blocks then mix information along the road network, in both directions, and along a learned graph. The embeddings follow STID and the learned graph follows Graph WaveNet.

**Avoiding leakage**
- A→B and B→A use almost the same roads, so both always fall on the same side of a split.
- Test pairs are the same at every coverage level, and small training sets are subsets of larger ones.
- Delhi models are fitted only on days before the day being forecast.
- PEMS08 is split by time (60/20/20). Early stopping uses validation data only.

## Project layout

```
src/trafficflow/
  delhi.py           Delhi counts, road links, transferable networks, baselines
  events.py          festivals and rain
  download.py        dataset downloads with checksums
  maps.py            shapes and colours for the app
  serving.py         saved models for the API
  tracking.py        optional MLflow records
  streaming.py       forecasting from a message stream
  stats.py           paired significance tests
  bengaluru.py       ward data, borders, leak-free splits, survey designs
  cities.py          five Indian cities, Uber travel times
  sparse_models.py   distance, nearest trips, boosting, ward networks, ranges
  data.py            PEMS08 loading and windowing
  models.py          GRU and STGraphNet
  baselines.py       last value, historical average, linear regression
  training.py        training loop      metrics.py   MAE, RMSE, MAPE
app.py, api.py       interactive maps, prediction API
compose.yaml         Kafka stream and Spark job
k8s/                 Kubernetes set-up for the API
scripts/             download, experiments, training, evaluation, figures
assets/              logo used in the app and figures
datasets/            compact Delhi counts (CC BY 4.0)
results/             saved metrics and figures
tests/               unit tests, run on every push
```

## Limitations

- **Delhi covers 20 days in one monsoon month.** The area is central, south and inner east Delhi. Old Delhi, Rohini, Dwarka and other outer districts are not in the data. Probe counts are a sample of vehicles, not all of them. The test days include one public holiday, Janmashtami.
- **The Delhi file's origin is only partly documented.** Its daily, weekly and holiday patterns look genuine, but how the counts were collected is not described.
- Transfer was tested from one source region only, and the test of few training roads used 10 days of history only.
- Chronos-3's training data is not fully known here, so it cannot be ruled out that it included similar traffic data. It also shares information between roads at each forecast time, which the other models do not.
- Bengaluru values are **travel times, not vehicle counts**, averaged over a quarter for each hour of the day. They describe typical conditions, not a particular day, rain or an accident.
- They come from Uber trips, and pairs with few trips were withheld for privacy. Test pairs are therefore ones people do travel by Uber. Errors on rarely travelled pairs may be higher.
- Pairs are hidden at random. A real survey would probably leave whole areas uncovered, which is closer to the test on wards with no data.
- Data ends in 2019 or earlier, before later road and metro changes.

## Roadmap

Planned steps and their status are in [ROADMAP.md](ROADMAP.md).

## Data and references

- **Uber Movement, Bengaluru**, (c) Uber Technologies. Uber released Movement data under a Creative Commons Attribution, Non-Commercial licence. Downloaded from [this mirror](https://github.com/syedmisbah/Uber-movement-bangalore-dataset).
- **[Uber Movement, five Indian cities](https://doi.org/10.5281/zenodo.10479336)**, archived by Akbar, Couture, Duranton and Storeygard for *Mobility and Congestion in Urban India*, American Economic Review 2023. CC BY-NC 4.0, so not for commercial use.
- **[New Delhi Traffic Probe & Analytics 2024](https://www.kaggle.com/datasets/rawsi18/new-delhi-traffic-probe-and-analytics-2024)** by Ryan Madhuwala and Parv Mittal, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [datasets/delhi_wide.npz](datasets/delhi_wide.npz) is a compact copy: the counts are unchanged, each road is reduced to its two end points, and other fields are left out. `scripts/prepare_delhi_wide.py` rebuilds it from the original. The 988 central segments come from [this repository](https://github.com/mehulCU/ml-pso-traffic-route-optimization).
- **Chronos-3**, forecasting model by Amazon, Apache 2.0 licence, from [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
- **Rain** in Delhi from the [Open-Meteo](https://open-meteo.com/) historical weather API
- **PEMS08**, from Caltrans PeMS, downloaded from the [ASTGNN repository](https://github.com/guoshnBJTU/ASTGNN).
- Guo et al., *Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting*, AAAI 2019
- Wu et al., *Graph WaveNet for Deep Spatial-Temporal Graph Modeling*, IJCAI 2019
- Vovk et al., *Algorithmic Learning in a Random World*, Springer 2005 (conformal prediction)
- Shao et al., *Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting*, CIKM 2022

Only the compact Delhi file is stored in this repository, under its own CC BY 4.0 licence. The other datasets are downloaded. The code is under the MIT licence.

To cite this work, use the "Cite this repository" button on GitHub or [CITATION.cff](CITATION.cff).
