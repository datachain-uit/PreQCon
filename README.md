# Intra-question label leakage in knowledge tracing (code and results)

Code, configurations, run logs and aggregated results for the paper
"Intra-Question Label Leakage in Knowledge Tracing with Multi-KC Questions:
A Controlled Study on XES3G5M" (under review). The manuscript itself is not included.

## Data

XES3G5M is not redistributed here. Download it from the official repository
(https://github.com/ai4ed/XES3G5M) under its license, and preprocess it with pyKT
(https://github.com/pykt-team/pykt-toolkit), commit `eec087e`, which produces
`train_valid_sequences.csv` and `test_question_window_sequences.csv`.

## Layout

| Path | Content |
|---|---|
| `src/models/custom-pyKT/DKT/` | DKT and the PQC variants (DKT-ML, DKT-ML-PQC, DKT-PQC, DKT-Fuse) |
| `results/new-kaggle/` | Notebooks that trained each run (outputs cleared) |
| `kaggle/` | pyKT patches and run scripts: question mask for simpleKT-PQC and its tests, device fix for QIKT, prediction and registry scripts |
| `results/runs/` | One folder per run (`config.json`, `env.json`, `history.csv`, `metrics.json`, logs); `registry/registry.csv` lists all runs, `registry/approved.csv` the reviewed ones |
| `tests/bootstrap/` | Paired bootstrap over students, KC-position and question-group analyses, and their outputs (`out/`, `out_skt/`, `summary/`, `summary_skt/`) |
| `tests/overfit/`, `tests/sanity_check/` | Overfitting, shuffled-label and intervention checks (Table 5) |
| `paper/scripts/`, `paper/tables/`, `paper/figures/` | Scripts that produce Tables 2–4 and Fig. 1 from the CSV files |

Prediction files (`preds.parquet`) and checkpoints are not included; the bootstrap
scripts need them and read them from a copy of the run folders (`--runs_root`).

## Reproducing the tables

```bash
# Table 2 (main results); ACC recomputed with threshold >= 0.5 when --runs_root is given
python paper/scripts/make_table2.py --approved results/runs/registry/approved.csv \
    --runs_root <runs copy> --out paper/tables/table2
# Bootstrap, DKT variants (seeds 42, 43, 44) and simpleKT-PQC vs simpleKT (seed 42)
python tests/bootstrap/run_boot.py --runs_root <runs copy> --seed 42 \
    --approved results/runs/registry/approved.csv --out tests/bootstrap/out/boot_s42
python tests/bootstrap/summarize_boot.py --boot_dir tests/bootstrap/out --seeds 42 43 44 \
    --approved results/runs/registry/approved.csv --out tests/bootstrap/summary
# Table 3, Table 4, Fig. 1
python paper/scripts/make_table3.py tests/bootstrap/summary/pairs.csv \
    paper/tables/table3.tex
python paper/scripts/make_table4.py \
    --repeat_folds tests/bootstrap/out_skt/repeat_kc_folds.csv
python paper/scripts/make_fig2.py
```

## License

See `LICENSE`. pyKT and XES3G5M keep their own licenses.
