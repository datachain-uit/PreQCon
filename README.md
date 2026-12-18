# Intra-question label leakage in knowledge tracing (code and results)

Code, configurations, run logs and aggregated results for the paper
"Intra-Question Label Leakage in Knowledge Tracing with Multi-KC Questions:
A Controlled Study on XES3G5M" (under review). The manuscript itself is not included.

## Data

XES3G5M is not redistributed here. Download it from the official repository
(https://github.com/ai4ed/XES3G5M) under its license, and preprocess it with pyKT
(https://github.com/pykt-team/pykt-toolkit), commit `eec087e`, which produces
`train_valid_sequences.csv` and `test_question_window_sequences.csv`.

## Models and where their code is

Run folders use short codes. The DKT variants are defined in the notebooks that
trained them.

| Name in the paper | Run code | Notebooks | Model code (training) |
|---|---|---|---|
| DKT | `DKT_A` | `results/new-kaggle/cusDKT/dkt-a-*.ipynb` | class `DKT`, `group_by_question=False` |
| DKT, leak-free selection | `DKT_B` | `results/new-kaggle/cusDKT/dkt-b-*.ipynb` | as DKT; checkpoint chosen with the validation criterion of DKT-PQC |
| DKT-PQC | `DKT_C` | `results/new-kaggle/cusDKT/dkt-c-*.ipynb` | class `DKT`, `group_by_question=True` |
| DKT-ML | `DKT_ML` | `results/new-kaggle/cusDKT/dkt-ml-5f-*.ipynb` | class `DKTML`, `group_by_question=False` |
| DKT-ML-PQC | `DKT_ML_cus` | `results/new-kaggle/cusDKT/dkt-ml-cus-5f-*.ipynb` | class `DKTML`, `group_by_question=True` |
| DKT-Fuse | `DKT_Fuse` | `results/new-kaggle/cusDKT/dkt-fuse-5f-*.ipynb` | class `DKTFuse` |
| DKT, AKT, simpleKT, QIKT (pyKT) | `*_pyKT` | `results/new-kaggle/pyKT/` | pyKT `eec087e`, default configuration |
| simpleKT-PQC | `SIMPLEKT_C` | `results/new-kaggle/pyKT/simplekt_c-*.ipynb` | pyKT simpleKT with `emb_type=qid_qmask` (`kaggle/simplekt_qmask_patch.py`) |

## Layout

| Path | Content |
|---|---|
| `kaggle/` | Files of the Kaggle Datasets read by the pyKT notebooks: question mask for simpleKT-PQC (`simplekt_qmask_patch.py`) and its checks (`test_simplekt_qmask.py`, `qrun_check.py`), device fix for QIKT (`pykt_qlevel_device_patch.sh`), prediction (`predict_sharded.py`, `predict_quelevel.py`), metrics and registry scripts |
| `results/runs/` | One folder per run: `config.json`, `env.json`, `history.csv` (per epoch), `metrics.json`; most pyKT runs also have training, prediction and memory logs. `registry/registry.csv` lists all runs, `registry/approved.csv` the reviewed runs used in the paper (IEKT fold 0 is listed but not used) |
| `tests/bootstrap/` | Paired bootstrap over students, KC-position and question-group analyses, and their outputs (`out/`, `out_skt/`, `summary/`, `summary_skt/`) |
| `tests/overfit/`, `tests/sanity_check/` | Overfitting, shuffled-label and intervention checks (Table 5) |
| `paper/scripts/`, `paper/tables/`, `paper/figures/` | Scripts that produce Tables 2–4 and Fig. 1 from the CSV files, and their outputs |
| `src/`, `notebooks/`, `results/new-kaggle/DKT/`, `results/new-kaggle/DKVMN/`, `results/new-kaggle/cusDKT/cus-dkt-kc-level.ipynb`, `tests/test_*.ipynb` | Early experiments and copies of pyKT models, not used in the paper |
|`results/assist2009/out/*.csv`| Data for Section 6.6 and Table 6: bootstrap results on ASSIST2009 for the full test set, by question group, and by KC position.|
|`results/xes3g5m/out/*.csv`| Data for bootstrap KC position results on XES3G5M.|
|`results/exact_boundary/out/*.csv`| Data for simpleKT-PQC-exact and simpleKT-PQC-grouping (Table 5, Sect. 6.5)|
|`results/exact_boundary/make_table_exact_group.py`| Make Table 5|
|`results/val_minus_test/*.csv`| Data for "Validation in pyKT”: 0.046–0.052 and −0.003 to −0.002|
|`scripts/val_minus_test.py`| Script to generate the CSV files in `results/val_minus_test/*.csv`.|


## Reproducing the tables and the figure

From the CSV files in this repository (CPU, no data needed):

```bash
python paper/scripts/make_table2.py --approved results/runs/registry/approved.csv \
    --out paper/tables/table2
python paper/scripts/make_table3.py tests/bootstrap/summary/pairs.csv \
    paper/tables/table3.tex
python paper/scripts/make_table4.py \
    --repeat_folds tests/bootstrap/out_skt/repeat_kc_folds.csv
python paper/scripts/make_fig2.py
```

The three tables are rewritten byte for byte; Fig. 1 is redrawn with the same values.

The CSV files themselves come from `tests/bootstrap/run_boot.py`, `summarize_boot.py`,
`kcpos_models.py` and `repeat_diag.py` (usage at the top of each script). These scripts
read the prediction files (`preds.parquet`, `preds_raw.parquet`) of each run, which are
not included; pass a copy of the run folders with `--runs_root`.

## License

See `LICENSE`. pyKT and XES3G5M keep their own licenses.
