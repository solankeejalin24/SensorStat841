# Project 2: reproducing the results

The method is `weights()` in `project2_sensor_drift/student.py`. The report source is
`report/main.tex`. `README.txt` is the original starter-kit README.

Tested with Python 3.13.14, numpy 2.2.4, scipy 1.15.2, scikit-learn 1.6.1 (CPU only).
The whole sequence takes a few minutes.

```
python -m pip install -r requirements.txt pandas
python verify_p2.py
```

`verify_p2.py` covers the Project 2 checks. The supplied `verify.py` stops early here because
this folder does not include the data for Projects 1, 3, 4 and 5.

## Run everything

PowerShell (Windows):
```powershell
python run.py --project 2 --split development --include-student --output results/dev_eabr
python run.py --project 2 --split test --include-student --output results/test_eabr
foreach ($m in 1,2,5,10,20,50) { $env:P2_FIXED_M=$m; python run.py --project 2 --split development --include-student --output "results/dev_fixedm_$m" }
foreach ($m in 1,2,5,20) { $env:P2_FIXED_M=$m; python run.py --project 2 --split test --include-student --output "results/test_fixedm$m" }
Remove-Item Env:P2_FIXED_M
$env:P2_DISCOUNT='1'; python run.py --project 2 --split test --include-student --output results/test_nodiscount; Remove-Item Env:P2_DISCOUNT
$env:P2_NO_BORROW='1'; python run.py --project 2 --split test --include-student --output results/test_noborrow; Remove-Item Env:P2_NO_BORROW
$env:P2_MAPPING='softmax3'; python run.py --project 2 --split test --include-student --output results/test_softmax3; Remove-Item Env:P2_MAPPING
python analysis_p2.py
python make_report_figures.py
python make_report_tables.py
```

bash (macOS, Linux, Colab):
```bash
python run.py --project 2 --split development --include-student --output results/dev_eabr
python run.py --project 2 --split test --include-student --output results/test_eabr
for m in 1 2 5 10 20 50; do P2_FIXED_M=$m python run.py --project 2 --split development --include-student --output results/dev_fixedm_$m; done
for m in 1 2 5 20; do P2_FIXED_M=$m python run.py --project 2 --split test --include-student --output results/test_fixedm$m; done
P2_DISCOUNT=1 python run.py --project 2 --split test --include-student --output results/test_nodiscount
P2_NO_BORROW=1 python run.py --project 2 --split test --include-student --output results/test_noborrow
P2_MAPPING=softmax3 python run.py --project 2 --split test --include-student --output results/test_softmax3
python analysis_p2.py && python make_report_figures.py && python make_report_tables.py
```

## Where results go

| Output | Contents |
|---|---|
| `results/*/metrics.csv` | accuracy, balanced accuracy and per-class recall |
| `results/*/sensor_weights.csv` | weights for every method, seed and batch or control |
| `results/analysis/` | diagnostics; files using true batch errors are evaluation-only |
| `results/report_tables.txt` | saved output of `make_report_tables.py` |
| `report/figures/` | report figures |
| `report/predictions.md` | control predictions, as first written (see Section 3.4 of the report for what had been seen) |

## Building the report

Upload the `report/` folder to Overleaf with `main.tex` as the main document (pdfLaTeX),
or run `pdflatex main.tex` twice inside `report/`.
