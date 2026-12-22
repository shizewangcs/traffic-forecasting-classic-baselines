# Traffic Forecasting Classic Baselines

Code, experiment scripts, and recorded result logs for the aligned evaluation of classical and deep baselines on PEMS traffic forecasting benchmarks (`PEMS04`, `PEMS08`, `PEMS03`, `PEMS07`).

## Repository Structure

- `classic_baselines/`: Core benchmark runner (`run_study.py`), feature engineering and model implementations (`cl/`), analysis (`analyze.py`), and official baseline results (`results/results.jsonl`, 204 runs).
- `revision_experiments/`: Supplementary experiments including strong deep baselines (`run_strong_baselines.py`), feature-aligned deep model checks (`run_deep_align.py`, `deep_align_results.jsonl`), extended PEMS03/PEMS07 runs (`run_pems0307.py`, `pems0307_results.jsonl`), Ridge penalty boundary checks (`ridge_boundary_check.py`), and 1-day moving-block bootstrap significance analyses (`block_bootstrap.py`, `bootstrap_vs_deep_dec14.py`).
- `make_paper_materials.py`: Script to generate paper tables and figures from the recorded result logs.

## Requirements

See `classic_baselines/requirements.txt` for Python dependencies (Python 3.10+, NumPy, SciPy, scikit-learn, LightGBM, PyTorch).

## Datasets

Public PEMS traffic flow benchmarks (`PEMS04`, `PEMS08`, `PEMS03`, `PEMS07`) can be obtained from standard public traffic-forecasting benchmark releases and placed under `classic_baselines/data/`.
