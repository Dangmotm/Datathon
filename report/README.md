# Datathon 2026 — Round 1: The Conversion Collapse

A diagnostic and forecasting study of a Vietnamese fashion
e-commerce platform, 2012-07-04 to 2024-07-01. Daily revenue and
COGS forecasts for the 18-month test horizon
(2023-01-01 to 2024-07-01) are produced by a two-stage LightGBM
pipeline with year-mean--normalised targets and a global multiplier.

## Headline findings

The headline insight is a structural break that no single table
exposes: between 2018 and 2022, sessions grew $+63\%$ and signups
grew $+606\%$, yet conversion rate halved from 0.74\% to 0.33\%.
The break is in the funnel, not in acquisition or pricing. Two
further patterns are unusual for an e-commerce platform: revenue
peaks in Q2 (April--June) and dips at Tet (logistics shock, not
sale lift); and unit gross margin collapses from 20.8\% on no-promo
lines to 1.6\% on with-promo lines (a 19.3pp gap), without any
measurable cancellation-rate benefit. See `report/main.tex` for the
full argument and `eda/eda_notebook.py` for every supporting
calculation.

## Repository layout

```
.
├── main.py                 # one-command entry point: build -> train -> predict
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/                    # forecasting pipeline (Section 6 of report)
│   ├── __init__.py
│   ├── config.py           # paths, constants, LGB hyperparameters, calendar tables
│   ├── features.py         # calendar / event / promo feature builders
│   ├── build_master.py     # raw CSVs -> master_full.parquet
│   ├── model_shape.py      # LightGBM Revenue + COGS shape models
│   ├── model_multiplier.py # global scale correction submodel
│   └── predict.py          # writes submission CSVs
│
├── eda/                    # EDA notebook (Sections 2-5 of report)
│   ├── eda_notebook.py     # generates every figure and number cited in the report
│   └── figures/            # output: figures + values.tex + eda_summary.txt
│
├── report/                 # NeurIPS 2025 report
│   ├── main.tex
│   ├── references.bib
│   └── README.md
│
├── dataset/                # raw competition CSVs (gitignored)
└── output/                 # generated artifacts (created on first run)
```

## Reproducing the submission

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Place the 14 raw CSVs into `./dataset/`.

   ```
   dataset/
   ├── customers.csv         ├── orders.csv          ├── reviews.csv
   ├── geography.csv         ├── payments.csv        ├── sales.csv
   ├── inventory.csv         ├── products.csv        ├── sample_submission.csv
   ├── order_items.csv       ├── promotions.csv      ├── shipments.csv
   ├── returns.csv           └── web_traffic.csv
   ```

3. Train the model and write the submission:

   ```bash
   python main.py
   ```

   Output is written to `./output/`:

   | File | Purpose |
   | --- | --- |
   | `submission.csv` | Final Kaggle submission (with multiplier). |
   | `submission_with_multiplier.csv` | Identical to `submission.csv`, kept for traceability. |
   | `submission_B1b.csv` | Shape-only baseline (multiplier off). |
   | `master_full.parquet`, `master_train.parquet`, `master_test.parquet` | Cached feature frames. |
   | `b1b_oof_revenue.csv`, `b1b_oof_cogs.csv` | Out-of-fold predictions on the 2022 holdout. |
   | `b1b_shap_revenue.csv`, `b1b_shap_cogs.csv` | SHAP, gain and split importances. |
   | `b1b_lgb_revenue.txt`, `b1b_lgb_cogs.txt` | Saved LightGBM models. |

   `seed=42` is pinned in `LGB_PARAMS` and the SHAP sample uses
   `random_state=0`, so results are bit-for-bit reproducible.

## Reproducing the report

1. Run the EDA notebook to regenerate every figure and number:

   ```bash
   python eda/eda_notebook.py
   ```

   This writes:
   - `eda/figures/fig_macro_trajectory.pdf` (Section 2 of report)
   - `eda/figures/fig_seasonal.pdf`         (Section 3)
   - `eda/figures/fig_promo.pdf`            (Section 4)
   - `eda/figures/fig_diagnostics.pdf`      (Section 5)
   - `eda/figures/fig_shap_revenue.pdf`     (Section 6, requires `output/b1b_shap_revenue.csv`)
   - `eda/figures/values.tex`               (LaTeX macros for every cited number)
   - `eda/figures/eda_summary.txt`          (plain-text dump of every cited number)

2. Open `report/main.tex` and replace the `\newcommand{...}` block
   in the preamble with the contents of `eda/figures/values.tex`
   (each `\renewcommand` overrides the corresponding placeholder).
   Model metrics (`\ModelMAE`, `\ModelRMSE`, `\ModelRsq`,
   `\MultiplierRev`, `\MultiplierCogs`) are read from the run logs
   of `main.py` and pasted in manually.

3. Compile:

   ```bash
   cd report
   latexmk -pdf main.tex
   ```

   `neurips_2025.sty` from the
   [NeurIPS 2025 style pack](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip)
   must sit next to `main.tex`.

## Compliance with competition constraints

- **No external data.** Every feature comes from the supplied CSVs.
  Tet and fixed-holiday dates are calendar facts encoded in
  `src/config.py`, not external datasets.
- **No test-period Revenue or COGS as input.** Lag features have a
  minimum lag of 365 days; raw daily operational features are kept
  with a `_raw` suffix and explicitly dropped in `src/model_shape.py`
  before training; the target-mean scaler for 2023 and 2024 uses a
  log-linear projection fit on 2020--2022 only.
- **Reproducibility.** Random seeds are pinned and the entire
  pipeline is one command.
- **Explainability.** SHAP values together with gain and split
  importances are exported per target and visualised in the report.
