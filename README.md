# Slipstream

Slipstream predicts four things before a Formula 1 race: finishing order, pit windows, safety car and rain risk, and a simple finish estimate.

It uses public data from FastF1, Jolpica and OpenF1. It shares the practical approach of [Isobar AI](https://github.com/Bamaboy101/isobar-ai): start with a strong baseline, add useful evidence, and report honest errors.

## Install and test

```bash
git clone https://github.com/Bamaboy101/slipstream.git
cd slipstream
bash scripts/setup.sh
```

The setup command creates a virtual environment, installs the package, and runs the tests.

## Predict a race

```bash
.venv/bin/python predict_race.py 2026 23
```

The script downloads public data when it is missing, trains from earlier races, and prints four sections:

1. Finishing order with win and podium probabilities for every driver
2. A first pit window for every driver
3. Safety car and rain probabilities
4. An expected finish time in UTC and local time

For machine readable output, add `--json`.

## Models

### Finishing order

A grid anchored Plackett Luce model starts with grid position. Qualifying gaps and recent driver and team form adjust the ranking. It was tuned on 2024, then retrained on races from 2018 to 2024.

### Pit windows

A circuit median is blended with each driver's recent first stop median. The public predictor uses the last three stops, equal circuit and driver weight, and a window of five laps on either side.

### Safety car and rain risk

Safety car probability uses past deployment rates. Rain probability uses past rainfall rates. Circuit rates are shrunk toward the global rate to handle small samples. These are pre race frequencies, not guarantees.

### Finish estimate

The simple estimate adds the circuit's median race duration to the scheduled start. It is a baseline, not a live update or an uncertainty range.

## Honest backtest results

Training used 2018 to 2024. Testing used 2025 and 2026 with walk forward history. The 2026 set contains 22 available rounds. Settings were chosen on 2024 only.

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

## Data and limitations

Results depend on public historical data and may change as new data arrives. Frequencies and medians describe the past, not certainty. Rain is based on observations, not a weather guarantee.

The code and results follow the same practical principle as [Isobar AI](https://github.com/Bamaboy101/isobar-ai): make the baseline explicit, compare against it, and keep the limitations visible.
