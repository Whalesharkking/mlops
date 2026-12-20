#set page(paper: "a4", margin: (x: 1.8cm, y: 1.6cm))
#set text(font: "Libertinus Serif", size: 10pt)
#set heading(numbering: "1.")
#set par(justify: true)
#show heading: set block(above: 0.9em, below: 0.6em)

#let status(s) = {
  let c = if s == "Changed" { rgb("#1a7f37") } else if s == "Partly" { rgb("#9a6700") } else if s == "Rejected" { rgb("#cf222e") } else { rgb("#57606a") }
  box(inset: (x: 3pt, y: 1pt), radius: 2pt, stroke: 0.5pt + c, text(fill: c, size: 8.5pt, weight: "bold")[#s])
}

// One entry per review point with label, title, status and file, then the answer.
#let entry(label, title, st, where, body) = block(spacing: 0.75em)[
  *#label · #title* · #status(st) #if where != none [(#raw(where))] \
  #body
]

#align(center)[
  #text(size: 15pt, weight: "bold")[MS4 Summary · Regional Nectar-Flow Forecast]
  #v(0.05em)
  #text(size: 9.5pt)[Elias Christen · I.BA_MLOPS HS26 · #link("https://github.com/Whalesharkking/mlops") · tag `ms4` · live at #link("https://whalesharkking-nectarflow.static.hf.space")[whalesharkking-nectarflow.static.hf.space]]
]

= What changed since MS3

- *What works now.* Every morning after the feature pipeline, the inference pipeline loads the model with the alias `champion` from the MLflow registry, forecasts the next ten days next to both baselines, keeps the forecast in the feature store and publishes a page on a Hugging Face Static Space. All three FTI pipelines are scheduled and run in the cloud, so the page updates itself every day.
- *Observability.* Every forecast carries the model version, the dataset revision and the time, in the page, in `health.json` and in the store. Each inference run is logged to MLflow, so the deployed version, the live error and the drift form a time series. The live error compares the model with both baselines on days that are measured and final. The number of scales reporting is kept as a monitoring signal, as promised in the MS3 summary (MS2 review E4).
- *Key decisions:*
  - Batch serving. The features change once a day, so a server that predicts on request would add nothing. The page is static HTML rendered by the pipeline, with no cold start and no JavaScript.
  - A Static Space instead of the Gradio Space from the proposal. Gradio and Docker Spaces now need a paid plan, Static Spaces are free and are served without compute. CI builds and tests the Docker image, the page needs none. The whole system runs on free plans.
  - Every deploy is checked. After the upload the job polls the live `health.json` until it shows the deploy id and model version of this build, otherwise it fails.
  - Drift as a shift of the mean, not PSI. On 28 daily values the PSI was above 0.25 in almost every week of 2026, so it would always warn. The shift compares the last 28 days with the same days in the training years and passes one standard deviation only in clearly unusual weeks, such as the hot July of 2026. Neither drift nor the live error triggers a retrain, the weekly retrain with its gate decides.
  - The live error would be empty for weeks, because a day is final only two days later. So the first champion, trained up to 2025, forecast all of 2026 once. These rows are out of sample and shown as past forecasts, separate from the live rows.
  - Both scheduled pipelines are started by cron-job.org, now also the weekly retrain, because GitHub started the first scheduled retrain 13 hours late.
  - Rollback is two commands, `set-champion vN` in the registry and a new run of the inference workflow. Tested on 09.12.2026, from v1 to v4 and back.
- *What it cost:*
  - The live weeks fall into winter, where the error is small for every model and says little about the flow season. The backfill over 2026 covers the season.
  - DagsHub winds down its platform in February 2027. The lecturer agreed to keep it until the grading, and runs, registry and model versions were exported on 09.12.2026 as a backup. If it closes before 12.02.2027, the page keeps the last forecast.
  - HiveWatch allows polling until 12.02.2027, extended from 10.01.2027 for the grading. After that the page keeps the last forecast with the status `polling_ended`.
- *Look at first.* The live page and its `health.json`, `src/nectarflow/inference/run.py`, `.github/workflows/inference.yml`, the replay table in the README (MS3 A1), `tests/test_inference.py`.

= Response to MS3 reviews

All labels are from the MS3 editorial summary, which covers every point of both reviews. The editorial reviewed tag `ms3`, before the inference pipeline existed.

#entry("E1", "What the live system serves when polling stops", "Changed", "117e2f5, 03bc0a9, README.md")[
  HiveWatch extended the permission to 12.02.2027, after the grading. From then on the feature pipeline stops and the inference writes nothing more. The first daily run after that day switches the page to the last forecast with its date and the status `polling_ended`, then the jobs on cron-job.org are deleted. A day is measured two days later, so the live error covers targets up to two days before the last poll and later forecasts stay unscored. The live system is judged on the backfill over 2026 plus the live weeks from December to February. This is in the README, paragraph "After the project".
]

#entry("E2", "No inference path yet", "Changed", "ea247a2, b2cb4d1, inference/run.py")[
  The daily inference loads `nectarflow-forecast@champion`, checks the input against the stored `feature_columns` and plausible ranges, and stores every forecast with model version, model commit, dataset revision and time. The dataset revision is logged, not checked against the training revision, because serving is meant to read newer data than training did.
]

#entry("A1", "The promotion path never runs on real data (also B1)", "Changed", "59d8e92, training/train.py")[
  `--mode retrain --as-of <day>` replays a past weekly run. It cuts to issue dates up to the day *and* to targets that were final then, two days before. A cut on the issue date alone, as suggested, would keep labels from the future in the holdout. A replay registers nothing and logs the decision and the model with the run. Replayed in Actions on dataset revision `822b93c` with the live champion v1 (MLflow runs `train-replay-*`), for 15.07.2026 (495 season rows) and 30.09.2026 (505) every season rule passed, both baselines were beaten and the gate refused on the champion rule. The challenger reached 0.302 and 0.083 against 0.301 and 0.082 for v1.
]

#entry("A2", "The served model never sees 2026 (also B2)", "Changed", "59d8e92, README.md")[
  The replay gives the number. A challenger that knows 2026 up to 18.05. or 03.08. brings no measurable gain over v1 (−0.001 kg/day in both replays), so the live system keeps v1, as the README and the video say. The refit on all data after the gate proposed by MS3 reviewer B is #status("Rejected"). The served model is the one the gate measured, and a refit would have seen seven of the eight holdout weeks of the next weekly run, so `check_unseen()` would stop the next seven weekly runs. Serving the refit while the gate keeps comparing against the measured model would avoid this, but then the live model is one no gate has seen, and no promotion can happen before the polling ends in February anyway.
]

#entry("A3", "The 0.01 kg/day margin may be inside the noise", "Changed", "e13ae00, training/gate.py")[
  Confirmed for the flow peak. Every retrain bootstraps the gain over blocks of seven issue dates, since the horizons of a day share one weather run and neighbouring days share the week's weather. The 95 % intervals are −0.010 to +0.011 (15.07.) and −0.004 to +0.002 (30.09.). In July 0.01 lies inside, so the gate now also needs the lower end of the interval above zero. A higher fixed margin would block the calm autumn, while the interval scales with the noise of the season. The margin stays as the minimum size of a gain. With eight blocks the interval covers somewhat less than 95 %.
]

#entry("E3", "One external trigger for the daily feature run", "Rejected", "README.md")[
  No GitHub cron as fallback. GitHub starts scheduled runs hours late, the first weekly retrain 13 hours, which is why both runs moved to cron-job.org, and a late fallback could start the daily run at night before the day's weather run exists. cron-job.org notifies when a call fails and GitHub mails when a started run fails. If the account itself stops, only the forecast date on the page shows it, and a check on a GitHub cron would report it hours later at best. A missed day loses no training data, because every run reloads the full HiveWatch history and a manual backfill recomputes the features.
]

#entry("E4", "Momentum features", "Changed", "03bc0a9, README.md")[
  Decided to keep them. The champion is trained with them, a model without them could not pass the gate before the freeze, and one test year is little evidence for dropping them.
]

#entry("E5", "Test window", "Changed", "03bc0a9, README.md")[
  There is no test on 2027. The live window, from the first live forecast on 04.12.2026 to the last poll, is only monitored against both baselines and never used to choose or tune a model. The replays reuse 2026, on which v1 was already tested, so they show the gate, not a new test score.
]
