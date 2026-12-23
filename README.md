# Slipstream

Slipstream predicts four things before a Formula 1 race: finishing order, pit windows, safety car and rain risk, and a simple finish estimate.

**Predictions are estimates from past public data. Results are not guaranteed.**

It uses public data from FastF1, Jolpica and OpenF1. It shares the practical approach of [Isobar AI](https://github.com/Bamaboy101/isobar-ai): start with a strong baseline, add useful evidence, and report honest errors.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/architecture-dark.svg"><img src="docs/diagrams/architecture-light.svg" alt="Architecture of Slipstream: loaders fetch public race data into local tables, predict_race reads them and runs four predictors for finishing order, pit windows, risk rates and finish time, and their results form a text or JSON report"></picture>

[Explore interactively](https://bamaboy101.github.io/slipstream/architecture.html)

## Contents

1. [What it does](#what-it-does)
2. [Quick start](#quick-start)
3. [How it works](#how-it-works)
4. [Honest backtest results](#honest-backtest-results)
5. [Data and limitations](#data-and-limitations)
6. [Project layout](#project-layout)
7. [Status and next steps](#status-and-next-steps)

## What it does

| Output | What you get | Method |
|---|---|---|
| Finishing order | Predicted and expected position, win and podium probability for each driver | Grid anchored Plackett Luce model |
| Pit windows | A first stop lap and a window for each driver | Circuit and driver medians |
| Race risks | Safety car and rain probability | Past rates, adjusted for small samples |
| Finish estimate | Expected finish in UTC and local time | Scheduled start plus the circuit median duration |

It works for **completed rounds only**. The target race needs official results and timing, so a race that has not been run stops with an error.

## Quick start

You need [uv](https://docs.astral.sh/uv/), Python 3.12 and network access. No API key or account is used. On the Intel Mac used to check these steps, the `cryptography` package (required by FastF1) was built from source, which needed a working Rust toolchain.

### Install and test

```bash
git clone https://github.com/Bamaboy101/slipstream.git
cd slipstream
bash scripts/setup.sh
```

The setup command creates a virtual environment, installs the package, and runs the tests.

In a fresh clone the package installs, then **setup exits with code 1**: 34 tests pass and 1 fails. `tests/models/test_predict.py` reads prepared data from a fixed folder under `/tmp/slipstream_pro`, which a new machine does not have. The `.venv` folder is still ready to use.

### Predict a race

```bash
.venv/bin/python predict_race.py 2026 23
```

The first run downloads public data and took about 21 minutes when checked. Downloads go to `data/` and `fastf1_cache/`. The command prints four sections:

1. Finishing order with win and podium probabilities for every driver
2. A first pit window for every driver
3. Safety car and rain probabilities
4. An expected finish time in UTC and local time

The finishing order rows are not sorted by predicted place, so read the `predicted_position` column. For machine readable output, add `--json`.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/workflow-dark.svg"><img src="docs/diagrams/workflow-light.svg" alt="Workflow of one prediction run: predict_race.py checks results tables and timing tables, fetches them if missing, loads the target race and runs four predictors, then reports. A missing download raises RuntimeError and a race without an official result raises DataContractError"></picture>

[Explore interactively](https://bamaboy101.github.io/slipstream/workflow.html)

<details>
<summary><strong>Data loaders</strong></summary>

`src/slipstream/data/bootstrap.py` downloads only when the requested round is missing locally.

1. Results, grids, qualifying, laps and pit stops for 2018 to 2026 come from the delayed Jolpica CSV dump. Rounds that the dump lacks or holds incompletely are fetched through FastF1.
2. Timing and race control messages for 2023 to 2026 come from OpenF1, with lap counts from Jolpica. Rainfall is fetched from OpenF1 for earlier races.
3. Rate limited requests are retried with a growing delay.
4. A round that fails during a bulk download is recorded and the batch continues. The run stops if the requested round is still missing.

The loaders check only the requested round. If it is already on disk, missing history is not downloaded again.

</details>

<details>
<summary><strong>Finishing order</strong></summary>

A grid anchored Plackett Luce model starts with grid position. Qualifying gaps and recent driver and team form adjust the ranking. It was tuned on 2024, then retrained on races from 2018 to 2024.

The command draws 4000 samples by default to turn scores into position probabilities. The code is in `src/slipstream/models/finishing_order.py`.

</details>

<details>
<summary><strong>Pit windows</strong></summary>

A circuit median is blended with each driver's recent first stop median. The public predictor uses the last three stops, equal circuit and driver weight, and a window of five laps on either side.

The code is in `src/slipstream/models/pit_window.py`.

</details>

<details>
<summary><strong>Safety car and rain risk</strong></summary>

Safety car probability uses past deployment rates. Rain probability uses past rainfall rates. Circuit rates are shrunk toward the global rate to handle small samples. These are pre race frequencies, not guarantees.

History starts in 2023 and includes only races before the requested round. The code is in `src/slipstream/models/pre_race_risk.py`.

</details>

<details>
<summary><strong>Finish estimate</strong></summary>

The simple estimate adds the circuit's median race duration to the scheduled start. It is a baseline, not a live update or an uncertainty range.

The code is in `src/slipstream/models/pre_race_finish.py`.

</details>

## Honest backtest results

Training used 2018 to 2024. Testing used 2025 and 2026 with walk forward history. The 2026 set contains 22 available rounds. Settings were chosen on 2024 only.

The figures below match the checked in `backtests/summary.json`, which covers 46 races.

**The backtest is not the same as the command.** The backtest adds each finished race to driver, team and pit history before predicting the next one. `predict_race.py` does not: its form and pit history stop at the end of 2024. The finishing order and pit figures therefore do not measure the exact output of the command.

### Finishing order versus grid position

```text
Metric                         Slipstream     Finish equals grid
Mean absolute position error   3.441          3.458
Mean Spearman correlation      0.659          0.648
Winner accuracy                65.2%          67.4%
Podium overlap                 68.1%          68.1%
```

The model has a small advantage in position error and rank correlation. Grid position is slightly better at picking the winner. Podium overlap is identical.

### Pit window baseline

```text
Metric                         Result
Mean absolute first stop error 9.505 laps
Median absolute error          7 laps
Window coverage                38.5%
Mean window width              10.00 laps
```

The pit baseline is weak and should be read as a starting point, not as a strategy promise. It was not tuned after seeing the test results.

### Run the backtests

After the first prediction has downloaded the data:

```bash
.venv/bin/slipstream-tune-finish
.venv/bin/slipstream-backtest-finish
.venv/bin/slipstream-tune-pit-window
.venv/bin/slipstream-backtest-pit-window
```

A run on 23 December 2026 covered 47 races. Position error was 3.427 against 3.440 for grid order, winner accuracy was 63.8% against 66.0%, and pit window coverage was 39.2%. Public data can change, so your figures may differ. The commands write reports to `backtests/`, `models/` and `artifacts/`.

## Data and limitations

Results depend on public historical data and may change as new data arrives. Frequencies and medians describe the past, not certainty. Rain is based on observations, not a weather guarantee.

1. Only seasons 2018 to 2026 are accepted, and timing data starts in 2023.
2. The finishing order model and the pit history always use 2018 to 2024. A prediction for a race in those years has therefore seen that race and later ones, so it is not a fair pre race test.

The code and results follow the same practical principle as [Isobar AI](https://github.com/Bamaboy101/isobar-ai): make the baseline explicit, compare against it, and keep the limitations visible.

## Project layout

| Path | Contents |
|---|---|
| `predict_race.py` | Command line entry point |
| `src/slipstream/predict.py` | Joins the four predictors into one report |
| `src/slipstream/data/` | Public data loaders |
| `src/slipstream/models/` | The four predictors |
| `src/slipstream/backtests/` | Tuning and testing for finishing order and pit windows |
| `backtests/summary.json` | Checked in backtest figures |
| `scripts/setup.sh` | Environment setup and tests |
| `tests/` | Test suite |
| `docs/diagrams/` | Diagram sources and images |

## Status and next steps

The four predictors run for completed rounds, and the finishing order and pit window backtests run from the command line. Known gaps, with the natural next step for each:

1. Upcoming races are not supported. Loading qualifying and grid without official results would allow a real forecast.
2. The command does not use form or pit stops from 2025 onward. It should build history up to the requested round, as the backtest does.
3. One test needs local data. It should use a fixture or skip when the data is absent.
4. Season 2027 and later are rejected by the fixed season range.
5. The safety car, rain and finish estimates have no published backtest.
6. The repository has no license file and no continuous integration workflow.
