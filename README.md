# When is there enough evidence to stop trusting a sensor?

STAT 841 / CM 763, Fall 2026, Project 2. Group 13: Kush Bhandari, Anurag Bhoyar, Jinpeng Cai,
Jalin Solankee.

Our method, EABR (Evidence-Adaptive Balanced Reliability), is the `weights()` function in
`project2_sensor_drift/student.py`. Everything else that produces predictions (the 16 per-sensor
classifiers, the baselines, the audit protocol and the controls) is the course starter code,
unchanged. This README lists every command needed to reproduce the results in the report.

## 1. Setup

Tested on Windows with Python 3.13.14, numpy 2.2.4, scipy 1.15.2, scikit-learn 1.6.1,
pandas 2.2.3 and matplotlib 3.10.1, CPU only. Other versions allowed by `requirements.txt`
may give small numerical differences.

Open a terminal in this folder (the one containing `run.py`), then install the packages.
`pandas` is not in the starter `requirements.txt`, but our analysis scripts need it.

```
python -m pip install -r requirements.txt pandas
```

## 2. Check the data

```
python verify_p2.py
```

It should print `PASS: 11 data checksums, batch shapes, audit streams and both controls.`
It checks the Project 2 data against the checksums in `MANIFEST.json`, the audit streams and
both development controls. Use it instead of the starter `verify.py`, which stops with
`FileNotFoundError` because this folder only contains the Project 2 data.

## 3. Reproduce all results

Run the blocks below in order, from this folder. The full sequence takes a few minutes. Each
`run.py` call also runs every starter baseline (uniform, source-weighted, audited loss, fixed
all-sensor, updated all-sensor) alongside EABR, over the three required seeds 841, 842 and 843.
A rerun overwrites the files in its output folder.

### Windows (PowerShell)

```powershell
# Main runs: development controls and the chronological test (batches 3-10)
python run.py --project 2 --split development --include-student --output results/dev_eabr
python run.py --project 2 --split test --include-student --output results/test_eabr

# Prior strength m held fixed instead of chosen by empirical Bayes (development, then test)
foreach ($m in 1,2,5,10,20,50) { $env:P2_FIXED_M=$m; python run.py --project 2 --split development --include-student --output "results/dev_fixedm_$m" }
foreach ($m in 1,2,5,20) { $env:P2_FIXED_M=$m; python run.py --project 2 --split test --include-student --output "results/test_fixedm$m" }
Remove-Item Env:P2_FIXED_M

# Further ablations on the test sequence
$env:P2_DISCOUNT='1'; python run.py --project 2 --split test --include-student --output results/test_nodiscount; Remove-Item Env:P2_DISCOUNT
$env:P2_NO_BORROW='1'; python run.py --project 2 --split test --include-student --output results/test_noborrow; Remove-Item Env:P2_NO_BORROW
$env:P2_MAPPING='softmax3'; python run.py --project 2 --split test --include-student --output results/test_softmax3; Remove-Item Env:P2_MAPPING

# Diagnostics, figures and tables
python analysis_p2.py
python make_report_figures.py
python make_report_tables.py | Out-File -Encoding utf8 results/report_tables.txt
```

### macOS, Linux or Google Colab (bash)

```bash
# Main runs: development controls and the chronological test (batches 3-10)
python run.py --project 2 --split development --include-student --output results/dev_eabr
python run.py --project 2 --split test --include-student --output results/test_eabr

# Prior strength m held fixed instead of chosen by empirical Bayes (development, then test)
for m in 1 2 5 10 20 50; do P2_FIXED_M=$m python run.py --project 2 --split development --include-student --output results/dev_fixedm_$m; done
for m in 1 2 5 20; do P2_FIXED_M=$m python run.py --project 2 --split test --include-student --output results/test_fixedm$m; done

# Further ablations on the test sequence
P2_DISCOUNT=1 python run.py --project 2 --split test --include-student --output results/test_nodiscount
P2_NO_BORROW=1 python run.py --project 2 --split test --include-student --output results/test_noborrow
P2_MAPPING=softmax3 python run.py --project 2 --split test --include-student --output results/test_softmax3

# Diagnostics, figures and tables
python analysis_p2.py
python make_report_figures.py
python make_report_tables.py > results/report_tables.txt
```

### What each run is for

| Output folder | Setting | Used in the report for |
|---|---|---|
| `results/dev_eabr` | EABR as submitted | class-mix and sensor-permutation controls |
| `results/test_eabr` | EABR as submitted | chronological comparison, batches 3–10, and all baselines |
| `results/dev_fixedm_{1,2,5,10,20,50}` | `P2_FIXED_M` = fixed prior strength | development grid for the prior strength |
| `results/test_fixedm{1,2,5,20}` | `P2_FIXED_M` = fixed prior strength | focused ablation: does adapting m help? |
| `results/test_nodiscount` | `P2_DISCOUNT=1` (old audits not down-weighted) | ablation |
| `results/test_noborrow` | `P2_NO_BORROW=1` (no borrowing for unaudited classes) | ablation |
| `results/test_softmax3` | `P2_MAPPING=softmax3` (alternative error-to-weight map) | ablation |

The switches are read only by `student.py`. With none set, `weights()` runs EABR exactly as
described in the report.

## 4. Outputs

| File | Contents |
|---|---|
| `results/*/metrics.csv` | accuracy, balanced accuracy and per-class recall for every method, seed and batch (or control) |
| `results/*/sensor_weights.csv` | the 16 sensor weights chosen by every method, seed and batch (or control) |
| `results/*/run.json` | settings, seeds, run time and package versions |
| `results/*/audit_*.npz`, `results/dev_eabr/control_*.npz` | records written by the starter runner of what was revealed; `analysis_p2.py` reads the control files |
| `results/analysis/` | diagnostics from `analysis_p2.py` |
| `results/report_tables.txt` | every number used in the report's tables |
| `report/figures/` | the five report figures |
| `report/predictions.md` | the control predictions, as first written |

Some files in `results/analysis/` (true per-sensor errors, oracle weights, rank correlations)
use the true labels of each batch. They are evaluation-only: no part of `weights()` reads them.

## 5. Build the report

The report source is `report/main.tex`, which includes the cover sheet. Build it with pdfLaTeX,
either by uploading the `report/` folder to Overleaf or locally (run it twice so the
cross-references update):

```
cd report
pdflatex main.tex
pdflatex main.tex
```

## 6. Files

| File | Origin | Purpose |
|---|---|---|
| `project2_sensor_drift/student.py` | ours | EABR weighting rule |
| `analysis_p2.py`, `make_report_figures.py`, `make_report_tables.py`, `verify_p2.py` | ours | diagnostics, figures, tables and data check |
| `report/` | ours | report source, figures and PDF |
| `project2_sensor_drift/data/` | starter kit | the 10 gas-sensor batches and the fixed audit streams |
| `run.py`, `p2.py`, `common.py` | starter kit | classifiers, baselines, audit protocol and controls |
| `requirements.txt`, `MANIFEST.json`, `SPECIFICATIONS.txt`, `DATA_SOURCES.txt`, `data_provenance.json`, `environment_tested.txt`, `release_checks.json` | starter kit | dependencies, checksums, fixed settings and data attribution |
| `verify.py`, `prepare_data.py`, `make_figures.py`, `START_HERE.ipynb` | starter kit | not needed to reproduce our results |

Data: Gas Sensor Array Drift at Different Concentrations (A. Vergara, UCI Machine Learning
Repository, https://doi.org/10.24432/C5MK6M), as prepared by the course; see `DATA_SOURCES.txt`
for attribution and the papers to cite.
