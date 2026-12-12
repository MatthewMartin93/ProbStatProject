# NHL Draft Analysis

Python analysis scripts and generated results for NHL draft and rookie-season data.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```sh
python scripts/calculate.py
python scripts/predict_2026.py
python scripts/rookie_year_graphs.py
```

The first two scripts use the CSV files in `data/` and write results under `results/draft_analysis/`. The rookie-year script queries the NHL Stats API and writes under `results/rookie_years/`.
