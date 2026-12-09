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

// DRAFT. Before the deadline: video link, MS3 review responses (from 10.12.), commit hashes, live numbers.

= What changed since MS3

- *What works now.* Every morning after the feature pipeline, the inference pipeline loads the model with the alias `champion` from the MLflow registry, forecasts the next ten days next to both baselines, keeps the forecast in the feature store and publishes a page on a Hugging Face Static Space. All three FTI pipelines are scheduled, so the page is updated without my laptop.
- *Observability.* Every forecast carries the model version, the dataset revision and the time, in the page, in `health.json` and in the store. Each inference run is logged to MLflow, so the deployed version, the live error and the drift form a time series. The live error compares the model with both baselines on days that are measured and final. The number of scales reporting is kept as a monitoring signal, as promised for MS3 review E4.
- *Key decisions:*
  - Batch serving. The features change once a day, so a server that predicts on request would add nothing. The page is static HTML rendered by the pipeline, with no cold start and no JavaScript.
  - A Static Space instead of the Gradio Space from the proposal. Gradio and Docker Spaces now need a paid plan, Static Spaces are free and are served without compute. CI builds and tests the Docker image, the page needs none. The whole system runs on free plans.
  - Every deploy is checked. After the upload the job polls the live `health.json` until it shows the deploy id and model version of this build, otherwise it fails.
  - Drift as a shift of the mean, not PSI. On 28 daily values the PSI was above 0.25 in almost every week of 2026, so it would always warn. The shift compares the last 28 days with the same days in the training years and passes one standard deviation only in clearly unusual weeks, such as the hot July of 2026. Neither drift nor the live error triggers a retrain, the weekly retrain with its gate decides.
  - The live error would be empty for weeks, because a day is final only two days later. So the first champion, trained up to 2025, forecast all of 2026 once. These rows are out of sample and shown as `backfill`, apart from the live rows.
  - Every scheduled run is started by cron-job.org, now also the weekly retrain. GitHub started the first scheduled retrain 13 hours late.
  - Rollback is two commands, `set-champion vN` in the registry and a new run of the inference workflow. Tested on 09.12.2026, from v1 to v4 and back, each live within two minutes.
- *What it cost:*
  - The live weeks fall into winter, where the error is small for every model and says little about the flow season. The backfill over 2026 covers the season.
  - DagsHub winds down its platform in February 2027. Keeping it until the grading is agreed with the lecturer, and all runs, the registry and every model version are exported as a backup.
  - HiveWatch allows polling until 12.02.2027, extended from 10.01.2027 for the grading. After that the page keeps the last forecast with the status `polling_ended`.
- *Look at first.* The live page and its `health.json`, `src/nectarflow/inference/run.py`, `.github/workflows/inference.yml`, `tests/test_inference.py`.

= Response to MS3 reviews

// Fill in from 10.12.2026: one entry per label of the editorial summary, with status and commit.
The MS3 reviews are due on 10.12.2026. Every point will be answered here with its label, status and commit.
