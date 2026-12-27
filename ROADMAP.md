# Roadmap

One step at a time. A step is done when its code is tested and its result is written down, even if the result is "it did not help".

| Step | What | Tools | Status |
|---|---|---|---|
| 1 | Compare with a ready-made forecasting model | Chronos-3 | **Done** |
| 2 | Use Delhi's road connections | PyTorch | **Done** |
| 3 | Test which differences are statistically real | SciPy | **Done** |
| 4 | Rain and festivals | Open-Meteo, `holidays` | **Done** |
| 5 | Interactive map and public app | pydeck, Streamlit Community Cloud | **Done** |
| 6 | Prediction API | FastAPI, Docker | **Done** |
| 7 | Experiment tracking | MLflow | **Done** |
| 8 | Live-style data stream: replay Delhi hour by hour | Kafka | **Done** |
| 9 | Process the raw Bengaluru files in parallel | Spark | **Done** |
| 10 | Run the API with several copies | Kubernetes | **Done** |
| 11 | Extend Delhi from 988 to 24,938 road segments | PyTorch, scikit-learn | **Done** |
| 12 | Measure how far training roads must be spread | PyTorch, scikit-learn | **Done** |
| 13 | Repeat the spreading test in five Indian cities | scikit-learn | **Done** |

Steps 8–10 show how the project would run at a larger scale. The data fits on a laptop, so the basic install does not require them.

## Results so far

**Step 1, ready-made model: it wins.** In central Delhi, Chronos-3 tiny has the lowest error at every history length, from 17.6% with 2 days of data to 15.1% with 10. It beats every model built here on all 10 test days when averaged over history lengths.

**Step 2, road connections: did not help.** Error was 0.2 to 0.8 points higher with road links than without. Neighbouring segments carry almost the same counts, so they add little information.

**Step 3, significance: made the claims more careful.** In central Delhi, Chronos-3's lead is statistically significant, and so is the gain from California pre-training for the same network. The California model on its own has no proven advantage over simple methods.

**Step 4, festivals: treating them as weekends did not help.** Traffic fell to about 83% of usual on Independence Day and 89% on Janmashtami, but marking them as weekend days raised the average error from 17.7% to 18.0% with 10 days of history.

**Step 4, rain: did not help either.** Adding rainfall raised the error from 17.7% to 18.6% with 10 days of history, even with perfect knowledge of the coming rain. It rained on all 20 days, so this data can show little about dry against wet weather.

**Step 5, interactive maps: online.** The app runs at https://indian-traffic-prediction.streamlit.app/ on Streamlit Community Cloud, which updates it after every push to `main`.

**Step 6, prediction API: built.** FastAPI serves both models from two small files, so the container needs no datasets. GitHub builds the Docker image on every push and asks it for a prediction.

Checking the API's answers by hand exposed a flaw in the 90% ranges: they were far too narrow for short trips. That is fixed, and the ranges are now tested by distance.

**Step 7, experiment tracking: built.** All 29 saved results load into MLflow for side-by-side comparison, and new training runs can be recorded with `--track`.

**Step 8, Kafka: built.** A replay of the last 10 Delhi days, forecast hour by hour, reaches exactly the offline accuracy (15.7% error one hour ahead). GitHub starts the whole system on every push and checks that two days of forecasts are scored.

**Step 9, Spark: built, with a new finding.** All 9.8 million raw rows show no steady rise in Bengaluru travel times from 2016 to 2018. Late 2018 was about 8% faster than late 2016 for the same trips, at night as well as in the evening.

**Step 10, Kubernetes: built.** Three copies of the API share requests. GitHub deletes one and restarts all of them under steady traffic, and checks that at most 2 requests fail.

**Step 11, wider Delhi: confirmed the main result, corrected one, and added a new one.** Chronos-3 also wins on the larger area (13.1% error with 10 days of data). The gain from California pre-training, significant in central Delhi, is not significant there. New: 100 training roads spread over the area work better than 988 from one district. The API model is now trained on all roads for that reason.

**Step 12, how much spreading: about 30 places are enough.** With 990 training roads, error falls from 17.8% for one place to 16.3% for 30. The penalty for one place grows with distance from it.

**Step 13, five Indian cities: spreading out wins again.** With Uber travel times in Mumbai, Delhi, Bengaluru, Hyderabad and Kolkata, 10 spread-out survey areas gave lower errors than 10 adjacent ones when estimating unmeasured trips, in every city and every random draw. For forecasting the next hours the gain is small, and not significant in Hyderabad and Kolkata.

**Versions.** Everything runs on current releases: Python 3.15 (Spark on 3.14, the newest it supports), Kafka 4.4 and the latest libraries. GitHub tests both Python 3.12 and 3.15.
