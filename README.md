# GA-ANFIS Research

This project implements a GA-ANFIS pipeline for heart failure prediction using cross-validation and comparison with baseline machine learning models.

## Repository contents

- `main.py`: main training and evaluation entry point
- `recover_partial_run.py`: resume or inspect interrupted runs
- `src/`: ANFIS engine, genetic algorithm, data loading, and utility modules
- `data/heart_failure.csv`: dataset used by the pipeline
- `requirements.txt`: Python dependencies

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

If a run stops partway through:

```bash
python recover_partial_run.py
```

## Notes for GitHub

Keep the repository focused on source code and required data. Do not upload:

- virtual environments such as `venv/` or `.venv/`
- generated outputs in `history/`
- cache folders like `__pycache__/`
- logs, pickled models, and generated plots

## Recommended structure

```text
GA-ANFIS-Research/
  main.py
  recover_partial_run.py
  requirements.txt
  setup_env.sh
  README.md
  data/
    heart_failure.csv
  src/
    __init__.py
    anfis_engine.py
    data_loader.py
    genetic_algorithm.py
    utils.py
```
