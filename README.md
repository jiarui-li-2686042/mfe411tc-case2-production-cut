# MFE411TC Case 2 Production Cut Analysis

This package reproduces the aggregate analysis reported in the coursework.
The confidential source data is deliberately excluded.

## Data preparation

Place the approved `Cut.csv` in a local `data/` directory. The script reads the
column named `Y` as the binary target and all other numeric columns as process
inputs. Do not commit the CSV to a public repository.

## Environment

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce

Run from the package root:

```bash
python src/analysis.py \
  --data data/Cut.csv \
  --output-dir results \
  --seed 42 \
  --bootstrap-rounds 2000
```

The workflow performs:

1. schema and target validation;
2. exact-duplicate removal and constant-feature screening;
3. univariate AUC screening;
4. repeated group-aware holdout comparison;
5. expanding-window row-order stress testing;
6. logistic coefficient and permutation-importance analysis;
7. bootstrap intervals and aggregate diagnostic plots.

## Expected outputs

- `metrics.json`: principal metrics, split protocol details, and software versions.
- `data_audit.csv`: aggregate variable ranges and univariate outlier counts.
- `univariate_associations.csv`: univariate AUC and row-order correlation.
- `logistic_coefficients.csv`: standardised logistic coefficients.
- `permutation_importance.csv`: holdout permutation importance.
- `fig_target_drift.png`, `fig_roc.png`, `fig_importance.png`,
  `fig_wear_risk.png`, and `fig_confusion.png`.

## Interpretation guardrails

The file has no timestamp, equipment identifier, product identifier, or label
definition. Row order is therefore used only as a diagnostic proxy for drift.
An association in this dataset is not evidence of a causal process mechanism.
Any warning threshold should be validated prospectively before deployment.
