# Regional Nectar-Flow Forecast

> 10-day forecast of the daily net hive-weight change for the Central-Swiss pre-Alps (HiveWatch region *Nordalpen*), built as a live FTI system for HSLU I.BA_MLOPS HS26.

**Video pitch:** submitted as a file in the ILIAS assignment "MS4 Submission". It is not published for privacy reasons, as agreed with the lecturers.

| | |
|---|---|
| **Live page** | [whalesharkking-nectarflow.static.hf.space](https://whalesharkking-nectarflow.static.hf.space), status and deployed model in [`health.json`](https://whalesharkking-nectarflow.static.hf.space/health.json) |
| **Milestone** | MS4, live system (due 10.01.2027). MS3 reviewers see tag `ms3` |
| **Proposal** | [docs/proposal.pdf](docs/proposal.pdf) |
| **MS2 summary & review response** | [docs/ms2_summary.pdf](docs/ms2_summary.pdf) |
| **MS3 summary & review response** | [docs/ms3_summary.pdf](docs/ms3_summary.pdf) |
| **MS4 summary & review response** | [docs/ms4_summary.pdf](docs/ms4_summary.pdf) |
| **Feature store** | [Whalesharkking/nectarflow-features](https://huggingface.co/datasets/Whalesharkking/nectarflow-features) (Hugging Face dataset) |
| **Experiments & model registry** | MLflow on DagsHub, [experiments](https://dagshub.com/Whalesharkking/mlops/experiments) `nectarflow` and [models](https://dagshub.com/Whalesharkking/mlops/models) `nectarflow-forecast` with alias `champion`, also readable through the [registry API](https://dagshub.com/Whalesharkking/mlops.mlflow/api/2.0/mlflow/registered-models/get?name=nectarflow-forecast) |

## What it predicts

Every morning the system forecasts the **net weight change in kg/day** of the monitored colonies in the *Nordalpen* region (roughly the cantons of Lucerne, Schwyz, Uri, Obwalden and Nidwalden), for today and the next nine days (horizon *h* = 1…10). The value is the regional average of about 364 scales (17.10.2026), with beekeeper interventions (feeding, honey removal, adding boxes) filtered out.

A positive value means the colonies collect more nectar than they consume. A negative value means they live on their stores.

The model must beat two baselines on per-horizon MAE:

- **Persistence.** Every coming day repeats the last final day (t0−2).
- **Climatology.** The median change for that date over 2019-2023 (±7 days).

The target is at least 10 % better than the better baseline for *h* = 1…5, and at least equal for *h* = 6…10. On 2026, climatology is the better baseline at every horizon (MAE 0.26 kg/day, 0.30 in March to September). The model reaches 0.19 to 0.23 and meets the target at every horizon (see [Training pipeline](#training-pipeline)).

## Architecture

```mermaid
flowchart LR
  subgraph src["Live data"]
    H["HiveWatch API<br/>regional weight, nightly"]
    T["TrachtNet Bayern<br/>fallback, not built"]
    O["Open-Meteo Single Runs<br/>ECMWF IFS, 10 days"]
  end
  H --> FP
  T -.->|"fallback"| FP
  O --> FP
  FP["Feature pipeline<br/>daily 08:30 UTC + backfill<br/>GitHub Actions"] -->|"features + labels"| FS[("Feature store<br/>Parquet on HF Hub")]
  FS -->|"read"| TP["Training pipeline<br/>weekly, LightGBM"]
  TP -->|"challenger"| MR[("Model registry<br/>MLflow on DagsHub")]
  MR -->|"load champion"| IP["Inference pipeline<br/>daily, after the features"]
  FS -.->|"features at t0"| IP
  IP -->|"forecasts, live MAE, drift"| FS
  IP -->|"metrics per day"| MR
  IP -->|"deploy + smoke test"| UI["Static page<br/>HF Static Space"]
```

| Component | Status |
|---|---|
| Feature pipeline (daily + backfill) | Done in MS2, see [`src/nectarflow/features/`](src/nectarflow/features/) |
| Feature store (Parquet on HF Hub) | Done in MS2, layout in [Feature store](#feature-store) |
| Training pipeline + MLflow registry | Done in MS3, see [`src/nectarflow/training/`](src/nectarflow/training/) |
| Inference pipeline, monitoring, live page | Done in MS4, see [`src/nectarflow/inference/`](src/nectarflow/inference/) and [Inference pipeline](#inference-pipeline-and-live-page) |

## Tools and alternatives

Everything runs on free plans, with no running costs.

| Tool | Used for | Why, and the alternative |
|---|---|---|
| HiveWatch API | Hive weight, the label | The only regional, intervention-filtered source, used with permission. Fallbacks in [Data sources](#data-sources--permission-to-use) |
| Open-Meteo Single Runs | Weather forecasts | Archived runs since 03/2024, so past features use the forecast of that morning, not the observed weather |
| Hugging Face dataset | Feature store | Versioned Parquet, every upload is a commit. Hopsworks or Feast would add an online store that a daily batch does not need |
| MLflow on DagsHub | Tracking and registry | Hosted for free. W&B from the proposal failed at sign-in |
| LightGBM, Optuna | Model and search | Fast on small tabular data, handles missing values. Optuna searches with a fixed seed |
| GitHub Actions, cron-job.org | Running the pipelines, CI | Next to the code. cron-job.org starts the runs because the GitHub cron started the first retrain 13 h late |
| Hugging Face Static Space | Live page | No compute and no cold start. Gradio from the proposal and Docker Spaces now need a paid plan |
| uv, Docker | Reproducible setup | Locked dependencies, the same uv version everywhere, a non-root image |
| pytest, ruff, Trivy | Quality | Tests, lint and an image scan on every push |

## Data sources & permission to use

### Hive weight from HiveWatch / BienenSchweiz (primary)

- **Source.** The public scale map on [bienen.ch](https://bienen.ch/imkerei/zucht/waagvoelker/), operated by BienenSchweiz with HiveWatch.
- **Endpoint.** `GET https://app.hivewatch.net/region/11/averages?sensorType=ext_weight&startdate=<epoch ms>&enddate=<epoch ms>`. It needs no login and returns hourly, intervention-filtered weight for region 11 ("Nordalpen").
- **Permission.** I asked HiveWatch and BienenSchweiz in writing on 15.10.2026. **HiveWatch granted permission on 19.10.2026** for this non-commercial project. The terms are listed below.
  - Daily polling of the regional averages and a download of the history from 2019 are allowed for the duration of the project and its grading (until 12.02.2027, extended from 10.01.2027). After that, the polling stops.
  - Derived regional daily values may be shown in this repository and on the demo page. The demo page may stay online after the project ends, without further polling.
  - Conditions are no raw data, no data of single scales, non-commercial use and the source credit "HiveWatch ([www.hivewatch.ch](https://www.hivewatch.ch))".

### Fallback options for the hive weight (tested 15.10.2026)

| Source | Result | Usable as fallback? |
|---|---|---|
| HiveWatch `public/region/11/midnightvalues` | Regional daily deltas, but only for the last 8 days and from the same provider | No, not independent. It is used to cross-check the label |
| [Hiveeyes](https://swarm.hiveeyes.org) | Open API (no key). There are 332 public dashboards, none in Switzerland, and the sampled nodes are inactive (e.g. last data May 2023). It serves raw single-hive weight that still includes interventions | No |
| [TrachtNet](https://www.bienenkunde.rlp.de) (DLR Rheinland-Pfalz & LWG Bayern) | Public web portal without login. It provides daily **corrected** weight change per region and the **number of scales per day**. Data runs from 2011 and is fresh up to the previous day. Bayern had about 127 scales in 2019, about 250 in 2025 and about 335 in 2026. Switzerland has only 1 to 4 scales | **Yes**, Bayern / Oberbayern |

TrachtNet was also asked on 15.10.2026 (no reply yet). Its adapter is only built if the HiveWatch access breaks. TrachtNet covers Bavaria, not the Nordalpen, so the model would then have to be retrained for the new region.

Switzerland has no other open hive-scale API. I checked the Romandie, Ticino, Agroscope and opendata.swiss.

### Weather forecasts from the Open-Meteo Single Runs API

- **Endpoint.** `https://single-runs-api.open-meteo.com/v1/forecast`. It serves every archived run of **ECMWF IFS HRES (9 km)** since 14.03.2024 and needs no key. The data comes from [Open-Meteo](https://open-meteo.com/) under CC BY 4.0.
- **Run used.** The 00 UTC run for four locations (Lucerne, Schwyz, Altdorf and Sarnen). The values are averaged and aggregated from hourly to daily.
- **Run completeness.** At 07:46 UTC the same day's 00 UTC run was only partly available (72 of 240 h). The pipeline therefore starts at 08:30 UTC, refuses to write a run with fewer than 240 hours, and polls again every 10 minutes for up to two hours (see [Schedule](#schedule)).
- **Rate limit.** One request with four locations counts as about four calls (the free tier allows 600 per minute and 5000 per hour). The backfill waits 1.5 s between runs and waits out HTTP 429.

## Label & features

One row per forecast day *t0* and horizon *h*. Each row stores **two dates**, the day the forecast was issued and the day it is for. Training therefore always uses real archived forecasts, never observed weather.

**Label**

- The label is the net weight change of one day, measured as the weight at midnight after the day minus the weight at midnight before it.
- Days without a midnight value stay empty and are not interpolated.
- Cross-checked against HiveWatch's own daily deltas (`public/region/11/midnightvalues`), the labels agree within 0.004 kg in September 2026 and within 0.018 kg (mean 0.007 kg) on 17.10.2026. HiveWatch computes those deltas slightly differently. The difference is small next to a daily change of 0.1 to 0.5 kg.
- A label counts as final only after 2 days, because scales can upload late. The as-of archive confirms this. From 17.10. to 29.11.2026 the label of the previous day was still missing at poll time on 39 of 44 days, and on every day since 22.10. The label of two days before was always there, and 0 of 72 labels changed after they first appeared. The daily run checks the label of two days before and fails if it is missing. [`quality.py`](src/nectarflow/features/quality.py) reports the weekly share of missing labels in every weekly training run.

**Features** (one row per issue date *t0* and horizon *h*, defined once in [`compute.py`](src/nectarflow/features/compute.py) and [`config.py`](src/nectarflow/common/config.py) for training and inference)

| Group | Columns |
|---|---|
| Weather forecast for the target day (run of *t0*, mean of the four locations, local calendar day) | `tmax`, `tmin` (°C), `precip_sum` (mm), `shortwave_sum` (MJ/m²), `wind_max` (km/h), `n_hours` (hours the day is built from) |
| Weight momentum | `mom_1d`, `mom_3d`, `mom_7d`, `mom_14d` with the net change over the last 1/3/7/14 days, **ending at t0−2** (final days only, review point A1). A window with a missing or flagged day is empty, never zero |
| Climatology | `clim_target` with the median change for the target day of year, 2019-2023, ±7 days, flagged days excluded |
| Calendar | `doy_sin`, `doy_cos` of the target date, horizon `h` |

**Data quality (review point A2)**

- `jump_flag` in the label table marks implausible daily changes, meaning more than 2.5 kg in April to July, more than 1.0 kg in the rest of the year. Real flow days reach about 1.7 kg. Larger changes come from snow load, frost or faulty scales. HiveWatch's filter (`filtered=true`) removes beekeeper interventions per scale, but not weather on the scale, so the flag catches what is left in the regional mean. In 2019 to 2026, 56 of 2813 days are flagged, none of them in the flow season (21 in January 2021 alone). Flagged days are removed from `label_clean`, the momentum and the climatology.
- **How HiveWatch averages.** HiveWatch sums the daily increases of all scales and divides them by the number of scales. A scale that joins or stops sending therefore does not shift the average. Scales that weigh less than 15 kg are left out. HiveWatch confirmed this by e-mail.
- `n_scales` is the number of scales in the region, read daily from `public/region/11` (`nofScales`, 364 on 17.10.2026) into `quality/n_scales.parquet`. HiveWatch keeps no history, so the series starts on the first polling day. For the years before, HiveWatch estimates about 50 scales in 2019 and a linear rise to 364 in 2026.

**Leakage controls**

- Every feature row is point-in-time correct. It carries its issue date and target date and uses only what was known and final on the morning of *t0*.
- Feature rows contain no label. Training joins `labels/labels.parquet` on `target_date` and keeps only rows with `is_final`.
- The backfill runs the same code as the daily job.
- The daily labels of the last 30 days are archived every day as computed on that day (`asof/labels/`), which measures how much the last days still change (review point A1). The hourly series is only used in memory and is not published, as agreed with HiveWatch.
- The climatology uses only 2019-2023, so no training or test year enters it.

**Split**

- **Training.** Forecast days from 14.03.2024 to 22.12.2025, so every training target lies in 2025 or earlier.
- **Test.** All forecast days of 2026. Only the baselines were looked at on 2026 before, the model is tested on it once.

## Feature store

A Hugging Face dataset repo with versioned Parquet files (“poor man's feature store”). The repo id is set by `HF_DATASET_REPO` ([Whalesharkking/nectarflow-features](https://huggingface.co/datasets/Whalesharkking/nectarflow-features)). The pipeline uploads a dataset card with sources, licences and the HiveWatch terms together with every upload.

| Path | Content | Key | Written |
|---|---|---|---|
| `features/issue_date=YYYY-MM-DD.parquet` | ten feature rows of one issue date | `issue_date`, `target_date` | once per issue date |
| `labels/labels.parquet` | `label`, `is_final`, `jump_flag`, `label_clean` per day since 2019 | `date` | every run (labels become final) |
| `climatology/climatology.parquet` | median change per day of year, number of values | `doy` | every run |
| `raw/openmeteo/run=YYYY-MM-DD.parquet` | the hourly 00 UTC run per location, as fetched | `location`, `time` | once per run |
| `asof/labels/poll_date=YYYY-MM-DD.parquet` | daily labels of the last 30 days as computed on the poll date | `poll_date`, `date` | every run |
| `quality/n_scales.parquet` | scale count per poll date | `poll_date` | every run |
| `predictions/issue_date=YYYY-MM-DD_model=vN.parquet` | the ten forecasts of one day with both baselines, model version, data revision and time | `issue_date`, `h` | once per day and model |
| `predictions/backfill_model=vN.parquet` | forecasts of a champion for the issue dates after its training data | `issue_date`, `h` | once (manual) |
| `monitoring/date=YYYY-MM-DD.parquet` | live MAE and drift of that day as `metric`, `key`, `value` | `date` | every inference run |

Every upload is one commit on the Hub, so every run creates a new dataset revision. That revision is the data version logged with each model in MS3. A run first writes to `DATA_DIR` and then uploads the written files. The backfill uploads every 100 issue dates and on errors, and a rerun skips issue dates already in the store.

## Training pipeline

The training pipeline reads the feature store at one pinned dataset revision, trains one LightGBM model for all ten horizons (*h* is a feature), evaluates it per horizon against both baselines, logs everything to MLflow and registers the model. Code is in [`src/nectarflow/training/`](src/nectarflow/training/).

| Step | Module | What it does |
|---|---|---|
| Read | [`data.py`](src/nectarflow/training/data.py) | Downloads features and labels of one Hub revision and returns its commit id. Joins the label on `target_date`, keeps only final labels |
| Split | [`cv.py`](src/nectarflow/training/cv.py) | Expanding-window folds over issue dates, one block per month April to September 2025, 10 days gap before each block, all ten rows of an issue date in one fold |
| Evaluate | [`evaluate.py`](src/nectarflow/training/evaluate.py) | MAE per horizon with row counts for persistence, climatology and the model, all on the same rows, plus the success criterion |
| Gate | [`gate.py`](src/nectarflow/training/gate.py) | Decides on promotion, see below |
| Register | [`registry.py`](src/nectarflow/training/registry.py) | Logs the model as artifact of its MLflow run and registers it as a new version of `nectarflow-forecast`. Only the gate moves the alias `champion` |
| Train | [`train.py`](src/nectarflow/training/train.py) | Entry point for both protocols |

**Two protocols**

- **Evaluation (`--mode eval`, manual).** An Optuna search (50 trials, seeded, with a time budget) runs on the CV of the training period. The model is then trained on the whole training period with a fixed number of rounds (median of the best CV iterations) and tested once on 2026. The chosen parameters go to [`configs/model.json`](configs/model.json). A run in Actions uploads this file as workflow artifact. The file is then committed by hand, and the weekly retrain only uses the committed version.
- **Weekly retrain (`--mode retrain`).** The model is trained from scratch (automated stateless retraining) with the frozen parameters of `configs/model.json` on the newest revision. The last eight weeks of issue dates with final labels are the holdout, the training data ends ten days before it.

**Promotion gate.** The gate compares challenger, champion and both baselines on the holdout rows whose target lies in March to September. A challenger becomes champion only if it is at least 0.01 kg/day better than the champion, the lower end of the bootstrap interval of that gain is above zero, and it is better than both baselines. Two season rules keep winter out (review point A3). The holdout must end in March to September, and it must hold at least 200 rows with a target in that window. So nothing is promoted from October to February, and in March the 200 rows are reached only towards the end of the month. Polling ends on 12.02.2027, so within this project the only champion is the first one. The gate refuses the comparison if the champion was trained on a holdout day. The first champion comes from the evaluation protocol, if it beats both baselines on the 2026 season.

**Replay on real data (MS3 review A1).** No weekly run can promote within the project, so `--as-of <day>` replays the weekly run of a past day. It cuts the data to what was known on that day: issue dates up to the day and only targets that were final then, two days before. A cut on the issue date alone would keep labels from the future. A replay registers nothing and leaves the champion alias alone, it logs the gate decision, the holdout table and the model with the MLflow run.

| Replay as of | Holdout (issue dates) | Season rows | Persistence | Climatology | Challenger | Champion v1 | Gain, 95 % interval | Gate |
|---|---|---|---|---|---|---|---|---|
| 15.07.2026 | 19.05. to 13.07. | 495 | 0.599 | 0.462 | 0.302 | 0.301 | −0.001 (−0.010 to +0.011) | refused, not 0.01 better |
| 30.09.2026 | 04.08. to 28.09. | 505 | 0.122 | 0.104 | 0.083 | 0.082 | −0.001 (−0.004 to +0.002) | refused, not 0.01 better |

Season MAE in kg/day, replayed on dataset revision `822b93c` (18.12.2026) with the live champion v1.

The challenger is trained on all targets before its holdout, so it knows 2026 up to 18.05. (July replay) and up to 03.08. (September replay). It is not better than v1, which was trained up to 2025. A refit on 2026 brings no measurable gain, so the live system keeps v1 (review A2). The gain is bootstrapped over blocks of seven issue dates, because the ten horizons of one day share one weather run and neighbouring days share the weather of the week (review A3). In September the interval is narrow and the margin of 0.01 kg/day lies above it. In the flow peak of July it reaches +0.011, so a gain of 0.01 can still be chance there. The gate therefore also needs the lower end of the interval above zero, which asks for a clear gain in a noisy summer and a small one in a calm autumn. A higher fixed margin would instead block the calm autumn, where the whole season MAE is about 0.08. The margin stays as the minimum size of a gain. With only eight blocks per holdout the interval covers less than 95 %. In a simulation with no true gain it held zero in 80 to 92 % of the runs, the less the more neighbouring days are correlated. So the rule is a minimum, not a strict test. The gate does not refit on all data after a promotion. The served model is the one the gate measured, and a refit would have seen seven of the eight holdout weeks of the next weekly run.

**Model artifact.** `model.txt` (LightGBM) and `model.json` with the feature columns, both targets, the training period, `train_end`, the dataset revision, the Git commit, the parameters and the scores. The inference pipeline (MS4) checks its input columns against this list.

**DagsHub wind-down.** DagsHub closes its platform in February 2027. Keeping it until the grading in January is agreed with the lecturer. As a backup, screenshots of the training runs and the model registry are in [`docs/backup/`](docs/backup/). A full export of all runs, the registry and every model version (09.12.2026) is kept outside the repository, because models do not belong in Git. If DagsHub closes before the polling ends on 12.02.2027, the daily inference can no longer load the champion and the page keeps the last forecast.

**Choices**

- The model is trained on `label_clean` and evaluated on the raw `label`, so a flagged day still counts as an error.
- LightGBM uses the L1 objective (the metric is MAE), a fixed seed and deterministic mode. Two runs on the same revision give the same model.
- Almost all of the gain over climatology comes from the weather forecast. `--mode ablation` retrains with the frozen config without each feature group. Without the weather the model reaches 0.249 (season 0.285), the level of climatology. Without the momentum it stays at 0.209. The momentum stays in the model all the same (MS3 review E4). The champion is trained with it, a model without it could not pass the gate before the code freeze, and one test year is little evidence for dropping it.
- The season window is March to September, not April to July as in the proposal. The gate needs the same window for its rule, and April to July would leave out March, August and September.
- `n_scales` is not a feature, because it would be a linear guess in training and a real count in serving. As a sample weight it made the CV worse (MAE 0.188 instead of 0.184), so it is not used (MS2 review E4).

**Result** (MLflow run `train-eval` of 29.11.2026, dataset revision `b3cb43f`, test on issue dates 01.01. to 27.11.2026, MAE in kg/day)

| *h* | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| rows | 324 | 323 | 322 | 321 | 320 | 319 | 318 | 317 | 316 | 315 |
| persistence | 0.271 | 0.296 | 0.300 | 0.302 | 0.325 | 0.326 | 0.345 | 0.372 | 0.381 | 0.375 |
| climatology | 0.251 | 0.256 | 0.257 | 0.257 | 0.258 | 0.259 | 0.257 | 0.259 | 0.256 | 0.250 |
| LightGBM | 0.193 | 0.198 | 0.203 | 0.199 | 0.200 | 0.205 | 0.214 | 0.221 | 0.225 | 0.229 |

The model meets the success criterion at every horizon. In March to September 2026 (2080 rows) it reaches 0.230 against 0.297 for climatology and 0.369 for persistence.

## Inference pipeline and live page

After every daily feature run the inference pipeline forecasts the next ten days with the champion, checks how the deployed models do, and publishes a static page. Code is in [`src/nectarflow/inference/`](src/nectarflow/inference/), the job is [`inference.yml`](.github/workflows/inference.yml).

| Step | Module | What it does |
|---|---|---|
| Forecast | [`predict.py`](src/nectarflow/inference/predict.py) | Loads the model with alias `champion` from the MLflow registry and today's ten feature rows from the newest dataset revision. Checks that all model columns are there, that h = 1…10 is complete and that the weather values are plausible. Stores the forecast with both baselines, model version, data revision and time |
| Monitor | [`monitor.py`](src/nectarflow/inference/monitor.py) | Live MAE per model version on forecasts whose day is final, next to both baselines on the same rows (one value is one day at one horizon). Drift per weather input and for the label, and the number of scales reporting (MS2 review E4) |
| Page | [`site.py`](src/nectarflow/inference/site.py) | Writes `index.html`, `health.json`, `predictions.json` and `monitoring.json`. The page shows the next ten days with the typical error, and the last 30 measured days next to the forecast made that morning. It follows the light or dark setting of the viewer's system |
| Deploy | [`deploy.py`](src/nectarflow/inference/deploy.py) | Uploads the folder to the Static Space in one commit, then polls the live `health.json` until it shows this deploy id and model version, otherwise the job fails |

**Serving shape: batch.** The features change once a day, so the forecast does too. A server that predicts on request would compute the same ten numbers again for every visitor. The pipeline computes them once and the page is static HTML, rendered with the data, with an inline SVG chart and no JavaScript. A Static Space is served without compute, so it has no cold start and answers the first request after a night without visitors at once.

**Health.** [`health.json`](https://whalesharkking-nectarflow.static.hf.space/health.json) holds `status` (`ok`, `stale` or `polling_ended`), `model_version`, `model_git_commit`, `feature_time` (issue date of the forecast), `predicted_at`, `data_revision`, `code_commit` and `deploy_id`. The page shows the status with the prediction time in its header, and the model version, its commit, the data revision and the deploy id in its footer. Every inference run is also logged to MLflow (experiment `nectarflow-inference`) with the deployed version, the live MAE and the drift values, so they form a time series.

**Stale data.** If today's features are missing or fail the input checks, nothing new is forecast. The page keeps the latest forecast and says so, and the job ends red. If the label of t0−2 is missing, the momentum inputs are empty, the model still forecasts and the page shows a note.

**Live error.** The first champion was trained up to 2025. Its forecasts for 2026 were made once afterwards (`--backfill`) and are out of sample. They are shown as `backfill`, apart from the forecasts made live each day, so the live error is not empty in the first weeks.

**Drift.** For each weather input and the label, the mean of the last 28 days is compared with the same calendar days in the champion's training years, in standard deviations. The weather inputs show covariate shift and the label shows label shift, while concept drift (the same weather bringing a different gain) shows only as a rising live MAE. Above 0.5 is shown as `watch`, above 1 as `warning`. PSI was tried first, but on 28 daily values it was above 0.25 in almost every week of 2026, so it would always warn. Neither drift nor the live error triggers a retrain. 28 days are few, a day is final only two days later, and the weekly retrain with its gate decides on new models.

**Rollback in two commands.**

```bash
uv run python -m nectarflow.training.registry set-champion v1   # move the alias back
gh workflow run inference.yml                                     # forecast and deploy again
```

Tested on 09.12.2026. `set-champion v4` and a new run put v4 live (deploy `48313338839-1`), then `set-champion v1` and another run brought v1 back (deploy `48313633917-1`). Both deploys passed the smoke test.

**After the project.** HiveWatch allows polling until 12.02.2027 (`POLLING_END`), after the grading. From then on the feature pipeline does nothing, and the inference writes nothing to the store or to MLflow. It only rebuilds the page with the last forecast and the status `polling_ended`. HiveWatch allows the page to stay online. Forecasts are scored as long as labels arrive. A day is measured two days later, so the live error covers target days up to two days before the last poll, and the forecasts for later days stay unscored. The evaluation of the live system is the backfill over 2026 plus the live weeks from December to February. After the last poll the inference is started once by hand, so the page switches to `polling_ended`. The live window runs from the first live forecast (04.12.2026) to the last poll. It is only monitored against both baselines and never used to choose or tune a model (review E5).

## Run it

```bash
git clone https://github.com/Whalesharkking/mlops.git && cd mlops
cp .env.example .env          # set HF_TOKEN and HF_DATASET_REPO
uv sync --locked              # pinned dependencies from uv.lock
set -a && . ./.env && set +a

# daily run (today), same as the scheduled job
uv run python -m nectarflow.features.pipeline

# backfill a date range with the same code (about 30 min from 14.03.2024)
uv run python -m nectarflow.features.pipeline --start 2024-03-14 --end 2026-10-31

# without a Hugging Face account: write to DATA_DIR only
uv run python -m nectarflow.features.pipeline --local --start 2024-03-14 --end 2024-03-20

# baselines per horizon up to a fixed date, at a pinned revision (review point B3)
uv run python -m nectarflow.training.evaluate --until 2026-11-27 --revision b3cb43fd9543d00304f448eb947d4af3509dac08

# training: evaluation protocol (search, test on 2026) and the weekly retrain
uv run python -m nectarflow.training.train --mode eval --revision b3cb43fd9543d00304f448eb947d4af3509dac08
uv run python -m nectarflow.training.train --mode retrain
# replay the weekly run of a past day, registers nothing (review A1)
uv run python -m nectarflow.training.train --mode retrain --as-of 2026-09-30
# feature ablation on 2026 with the frozen config (no MLflow needed)
uv run python -m nectarflow.training.train --mode ablation --revision b3cb43fd9543d00304f448eb947d4af3509dac08
# without a DagsHub account, MLflow file store with registry in DATA_DIR/mlruns
# (eval first, a retrain needs a champion)
uv run python -m nectarflow.training.train --mode eval --offline
uv run python -m nectarflow.training.train --mode retrain --offline

# label quality from the as-of archive
uv run python -m nectarflow.features.quality

# inference: today's forecast, monitoring and the page in site/ (--local: nothing is uploaded)
uv run python -m nectarflow.inference.run --local
uv run python -m nectarflow.inference.run --backfill   # once, forecasts after the champion's training data
uv run python -m nectarflow.inference.deploy site      # upload to the Static Space and smoke test

# registry: show the champion, or roll back to an older version
uv run python -m nectarflow.training.registry champion
uv run python -m nectarflow.training.registry set-champion v1

# or with Docker (non-root image, locked dependencies)
docker build -t nectarflow:dev .
docker run --rm --env-file .env nectarflow:dev
docker run --rm --env-file .env nectarflow:dev --start 2024-03-14
```

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | fine-grained token with write access to the feature-store dataset and the Space only (training only reads, the dataset is public) |
| `HF_SPACE_ID` | Static Space of the page, e.g. `user/nectarflow` |
| `MLFLOW_TRACKING_URI` | MLflow server for tracking and registry, `https://dagshub.com/<user>/<repo>.mlflow` (training and inference) |
| `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | DagsHub user and access token for MLflow |
| `HF_DATASET_REPO` | dataset repo id, e.g. `user/nectarflow-features` |
| `DATA_DIR` | local working directory (default `data/`, gitignored) |

Secrets live only in `.env` (gitignored) locally and in GitHub Secrets in CI. `HF_DATASET_REPO`, `HF_SPACE_ID`, `MLFLOW_TRACKING_URI` and `MLFLOW_TRACKING_USERNAME` are GitHub repository variables, the DagsHub token is the secret `MLFLOW_TRACKING_PASSWORD`.

## Schedule

| Workflow | Trigger | What it does |
|---|---|---|
| [`feature-daily.yml`](.github/workflows/feature-daily.yml) | daily 08:30 UTC by cron-job.org, or manual | Polls HiveWatch and Open-Meteo, waits up to 2 h for a complete run, writes features, labels and the raw weather run, pushes to the HF Hub. Fails if today's run never completes |
| [`train.yml`](.github/workflows/train.yml) | weekly Monday 12:00 UTC by cron-job.org, or manual with mode, revision and an optional replay day | Weekly retrain with the gate, then the label quality report (it never blocks the training). Manual `eval` reruns the evaluation protocol and uploads `configs/model.json` as artifact. With `as_of` it replays a past weekly run and registers nothing |
| [`inference.yml`](.github/workflows/inference.yml) | after every daily feature run (`workflow_run`), or manual with an optional backfill | Forecast with the champion, monitoring, page build, deploy to the Static Space and smoke test of the live `health.json`. Exits with an error if today's features are missing, the page then shows the latest forecast as stale |
| [`watchdog.yml`](.github/workflows/watchdog.yml) | daily 12:00 UTC (GitHub cron), or manual | Checks that today's features are on the Hub. If they are missing and no daily run is queued or running, it starts the daily run while it is still before 20:00 Zurich time and fails, so the missed trigger is reported by mail |
| [`backfill.yml`](.github/workflows/backfill.yml) | manual (`workflow_dispatch`) with start, end, force | Same module as the daily run, for a date range |
| [`ci.yml`](.github/workflows/ci.yml) | push / pull request | Lint (ruff), unit tests, builds and smoke-tests the Docker image, Trivy scan (fails on fixable critical CVEs) |
| [`render-pdf.yml`](.github/workflows/render-pdf.yml) | push to `docs/` | Renders the Typst docs to PDF |

The daily, backfill and inference jobs share the `concurrency` group `feature-store`, so they never write at the same time. GitHub keeps only one waiting run per group, so a manual start while another job waits replaces the waiting one.

**How the scheduled runs are started.** GitHub starts scheduled runs hours late, the first weekly retrain came 13 hours late. [cron-job.org](https://cron-job.org) therefore starts both scheduled workflows through the GitHub API, the daily run every day at 08:30 UTC and the retrain every Monday at 12:00 UTC, after the daily run and its inference. The inference needs no schedule of its own, it follows the daily run.

```
POST https://api.github.com/repos/Whalesharkking/mlops/actions/workflows/feature-daily.yml/dispatches
POST https://api.github.com/repos/Whalesharkking/mlops/actions/workflows/train.yml/dispatches
Authorization: Bearer <fine-grained token with Actions read/write on this repo only>
Body: {"ref": "main"}
```

The token is stored only at cron-job.org and is the same for both jobs. To set the triggers up again:

1. On GitHub, create a fine-grained token (Settings, Developer settings) for this repository only, with the permission Actions read and write.
2. On cron-job.org, create one job per URL above, method POST, schedule daily 08:30 UTC for `feature-daily.yml` and Monday 12:00 UTC for `train.yml`.
3. Add the headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json` and the body `{"ref": "main"}`.
4. Run each job once by hand and check that a run appears in the Actions tab.

If cron-job.org misses a day, the watchdog notices it (review E3). Every day at 12:00 UTC it checks for today's feature file on the Hub. If it is missing and no daily run is queued or running, it starts the daily run and fails, so GitHub sends a mail. That the inference then follows through `workflow_run`, as for any daily run, has not happened in practice yet. It never starts the daily run after 20:00 Zurich time, because a run that ends after midnight would meet the weather run of the next day. The watchdog stays on GitHub on purpose, a watchdog on cron-job.org would fail together with the trigger it watches. GitHub starts it late at times, once 13 hours. A run before 12:00 Zurich time is such a late run, it checks the day before and only reports, so it never starts a daily run at night. A missed day can also be filled later with the backfill.

## Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Tests, lint and format check run without network in CI on every push. Fake APIs and synthetic data replace HiveWatch, Open-Meteo, the Hub and the MLflow server.

| File | Checks |
|---|---|
| [`test_hivewatch.py`](tests/test_hivewatch.py) | Retry on outages, immediate failure on client errors |
| [`test_weather.py`](tests/test_weather.py) | Incomplete or missing runs are rejected. Local calendar days, mean over the locations, unit conversion, the first hour does not count as zero |
| [`test_labels.py`](tests/test_labels.py) | Midnight to midnight, the noon dip is ignored. Half-hour timestamps of 2019-2020, a missing midnight, the daylight-saving change, `is_final` after two days, the seasonal `jump_flag` |
| [`test_compute.py`](tests/test_compute.py) | Momentum ends at t0−2, never sees non-final days, a gap makes a window empty. Climatology only from 2019-2023 and wraps around new year. Ten rows per issue date without a label |
| [`test_quality.py`](tests/test_quality.py) | Missing-label shares and label changes from as-of snapshots |
| [`test_store.py`](tests/test_store.py) | Written files and the dataset card go up in one commit, files already on the Hub are skipped, local mode never uploads |
| [`test_pipeline.py`](tests/test_pipeline.py) | The whole pipeline. Store layout, an incomplete run is skipped, a rerun changes nothing, the as-of archive holds daily labels only. A failed scale count leaves an empty value. A missing label of t0−2 is flagged, the features are still written and the job exits with an error. The run uploads what it has even if HiveWatch fails |
| [`test_training.py`](tests/test_training.py) | Join on `target_date` with final labels only, the pinned revision, CV folds never share a target and keep issue dates whole, all predictors scored on the same rows, every branch of the gate, the refusal of a champion that saw the holdout. Both protocols end to end against a local MLflow store with the real registry code. The alias follows the gate, a second evaluation never replaces the champion, a retrain without champion stops, two fits give the same predictions. Only a missing model or alias counts as no champion, a server error is raised, one run holds at most one model. A replay sees only what was final on its day and never touches the registry, and the bootstrap resamples whole issue dates |
| [`test_watchdog.py`](tests/test_watchdog.py) | Present features start nothing, missing ones start the daily run and fail, a queued or running daily run is not started twice, nothing is started after 20:00, a late run at night checks the day before and starts nothing, nothing is watched after the polling end |
| [`test_inference.py`](tests/test_inference.py) | A forecast carries model version, revision and both baselines. Input checks, the backfill stays out of sample, live MAE on final labels and the same rows only, drift warning on a shifted window, page status ok, stale and polling ended, the daily run end to end, the feature pipeline stops after the polling end, the smoke test accepts only this build, the rollback, the inference and registry CLI against a local MLflow store |

## Repository layout

```
src/nectarflow/
  common/config.py      constants, feature definitions, settings from the environment
  features/
    hivewatch.py        ingest: regional weight series and scale count
    weather.py          ingest: archived ECMWF runs, completeness check, daily aggregation
    labels.py           label, is_final, jump_flag
    compute.py          climatology, momentum, feature rows
    store.py            feature store on the Hugging Face Hub
    pipeline.py         entry point for the daily run and the backfill
    quality.py          label availability and changes from the as-of archive
    watchdog.py         starts the daily run if the external trigger missed it
  training/
    data.py             read features and final labels at a pinned revision
    cv.py               expanding-window folds and gate holdout over issue dates
    evaluate.py         MAE per horizon for baselines and model, success criterion
    gate.py             champion/challenger gate
    registry.py         MLflow model registry (plus a folder registry as test double)
    train.py            entry point for evaluation and weekly retrain
  inference/
    predict.py          champion forecast with input checks, prediction log
    monitor.py          live MAE per model version, drift per input
    site.py, page.html  static page, health.json
    deploy.py           upload to the Static Space and smoke test
    run.py              entry point for the daily inference and the backfill
configs/model.json      frozen model parameters from the evaluation protocol
tests/                  unit tests (run in CI)
docs/                   proposal, milestone summaries (Typst → PDF via CI)
  backup/               DagsHub screenshots of the training runs and the model registry
.github/workflows/      scheduled pipelines and CI
Dockerfile              multi-stage, uv, non-root
pyproject.toml + uv.lock
.env.example
```

Milestones are tagged in Git (`ms2`, `ms3`, `ms4`).

## Credits

- **Hive data.** HiveWatch ([www.hivewatch.ch](https://www.hivewatch.ch)), regional averages of the BienenSchweiz scale network ([bienen.ch](https://bienen.ch)), used with permission of 19.10.2026.
- **Weather forecasts.** [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), ECMWF IFS HRES.
- **Fallback hive data.** TrachtNet Deutschland (DLR Rheinland-Pfalz, LWG Bayern).
