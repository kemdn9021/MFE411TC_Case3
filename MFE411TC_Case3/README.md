# MFE411TC Case 3: E-SD damage analysis

This repository reproduces the analysis in the MFE411TC Case 3 report. It
models the continuous E-SD damage count (`Y`) from 90 etch-process measurements,
compares a reference baseline with non-linear regressors, explains conditional
signal influence, evaluates high-damage screening and tests transfer to unseen
equipment.

The repository contains code and aggregated results only. It does not contain
the supplied CSV or row-level prediction files.

## Research question

Can routine dry-etch measurements rank E-SD damage risk, and which process
signal families have the greatest conditional influence on `Y`?

The operational threshold is `Y > 400` (NG). The intended decision is which
runs deserve earlier human review, not automatic wafer disposition.

## Data

- Authorised file: `Etch.csv`
- Rows: 2,358
- Process predictors: 90 numeric columns
- Identifiers retained for auditing only: `Chamber ID`, `EQP_ID`
- Missing cells: 0
- NG observations (`Y > 400`): 272 (11.5%)

Do not upload the source data. Place it in `data/Etch.csv` locally, or set
`DATA_PATH` to the authorised local file.

## Method

1. Audit data types, missingness, duplicates, target shape, equipment imbalance
   and overlapping process signals.
2. Exclude `Y`, `Chamber ID` and `EQP_ID` from model inputs.
3. Keep repeated process vectors in the same group during splitting.
4. Build an outer 5-fold stratified group split; reserve one fold as hold-out.
5. Compare median reference, ridge regression, raw-feature random forest,
   engineered-feature random forest and histogram gradient boosting inside the
   training set.
6. Model `log(1 + Y)` during fitting and convert predictions back to damage
   counts for evaluation.
7. Report RMSE, MAE, R-squared, Spearman correlation and bootstrap intervals.
8. Explain the selected model with individual and whole-family permutation
   importance and partial dependence.
9. Evaluate NG screening with ROC AUC, precision-recall AUC and a recall-based
   operating threshold selected on training out-of-fold predictions.
10. Test noise sensitivity and leave-one-equipment-out transfer.

The seed is `20261124`. The run is deterministic apart from parallel floating
point execution order.

## Reproduce

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DATA_PATH = "C:\path\to\Etch.csv"
$env:OUTPUT_DIR = "outputs\case3_etch_analysis"
python run_analysis.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export DATA_PATH="/path/to/Etch.csv"
export OUTPUT_DIR="outputs/case3_etch_analysis"
python run_analysis.py
```

The full run is computationally modest but can take several minutes on a
desktop because of repeated random-forest cross-validation and permutation
importance.

## Principal results

| Model | CV RMSE | CV MAE | CV R-squared |
|---|---:|---:|---:|
| Random forest, raw | 120.87 | 79.73 | 0.308 |
| Random forest, engineered | 121.21 | 79.95 | 0.305 |
| Histogram gradient boosting | 123.82 | 82.30 | 0.276 |
| Ridge regression | 133.03 | 89.39 | 0.164 |
| Median reference | 158.56 | 104.05 | -0.185 |

Selected hold-out results:

- RMSE: 124.43
- MAE: 80.60
- R-squared: 0.275
- Spearman correlation: 0.559
- NG ROC AUC: 0.766
- NG precision-recall AUC: 0.382
- Leave-one-equipment-out R-squared: 0.062

The CF4/O2 recipe pair is the leading jointly permuted signal family. RF bias,
BC gas flow and pressure, bottom temperature PT and atmosphere queue time add
secondary information. These are conditional predictive associations, not
causal effects.

## Outputs

Running the script creates:

- `analysis_results.json`
- `model_comparison.csv`
- `feature_importance.csv`
- `group_importance.csv`
- `holdout_predictions.csv`
- `equipment_leave_one_out_predictions.csv`
- figures in `figures/`

The row-level prediction files are for local verification and are excluded from
version control by `.gitignore`. The `results/` directory contains only
aggregated or non-row-level evidence suitable for the submitted report.

## Responsible use

- Use the data only for the approved module assessment.
- Do not publish the source CSV, scenario documents, credentials, private paths
  or row-level predictions.
- Do not attempt re-identification or external linkage.
- Treat the model as decision support for human review.
- Do not interpret permutation importance as proof of a controllable causal
  effect.
- Revalidate before use on a new tool, recipe or time period.

## Report alignment

The report's principal figures correspond to:

- `results/figures/fig_model_comparison.png`
- `results/figures/fig_group_importance.png`
- `results/figures/fig_observed_vs_predicted.png`

The full audit and robustness outputs are generated locally by
`run_analysis.py`.

