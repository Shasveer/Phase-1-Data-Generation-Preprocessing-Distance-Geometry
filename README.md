# Phase 1: Data Generation, Preprocessing & Distance Geometry

This project generates a synthetic South African customer dataset and
preprocesses it into a scaled feature space for distance-based analysis. The
pipeline compares Euclidean and Manhattan geometry and removes low-variance or
redundant features before the data is passed to a modeling step.

## Requirements

- Python 3.9 or newer
- Dependencies listed in [`requirements.txt`](./requirements.txt)

Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

## Quick start

Generate the CSV first, then execute the pipeline:

```bash
python generate_mzansi_data.py
python mzansi_data_pipeline.py
```

The generator writes `mzansi_customers.csv` to the current working directory.
The pipeline reads that file from the same directory. To use a different input
path from Python, pass it to `run_pipeline`:

```python
from mzansi_data_pipeline import run_pipeline

model_ready_df, distance_matrices, retained_features = run_pipeline(
    "path/to/mzansi_customers.csv"
)
```

## Generated dataset

`generate_mzansi_data.py` creates 5,000 customer profiles by default, with a
reproducible random seed of `42`. Call `generate_mzansi_data` with different
`n_samples` or `random_state` values to change the sample count or seed.

The CSV includes:

| Column | Description |
| --- | --- |
| `customer_id` | Synthetic customer identifier |
| `province` | Province category |
| `area_type` | Urban, Township, Rural, or Suburban |
| `age` | Customer age |
| `income_zar` | Income in South African rand |
| `stokvel_contribution_zar` | Stokvel contribution in rand |
| `mobile_money_txns` | Mobile money transaction count, including injected high-usage anomalies |
| `avg_txn_value_zar` | Average transaction value in rand |
| `credit_proxy_score` | Synthetic credit proxy; includes intentionally injected missing values |
| `account_balance_zar` | Account balance in rand |
| `product_holdings` | Number of products held |

## Preprocessing and geometry

`MzansiPreprocessor` in `mzansi_data_pipeline.py` provides three operations:

1. **`filter_redundancy(features, var_threshold=0.01, corr_threshold=0.95)`**
   uses `VarianceThreshold` to remove low-variance columns, then computes an
   absolute correlation matrix and removes one column from each pair whose
   correlation is greater than the threshold. It returns the retained column
   names.
2. **`handle_scale_dominance(features, method="standard")`** scales the
   selected columns and returns a copy of the preprocessor dataframe with those
   columns replaced by scaled values. Choose `"standard"` for `StandardScaler`
   (the default) or `"minmax"` for `MinMaxScaler`. The selected features are
   also stored in the preprocessor dataframe for subsequent operations.
3. **`evaluate_distance_metrics(features)`** computes and returns full
   pairwise distance matrices in a dictionary with `"euclidean"` and
   `"manhattan"` keys. It expects non-null feature values.

The runnable pipeline selects numeric data, imputes missing numeric values with
their column medians, one-hot encodes categorical columns, and excludes the
customer identifier. It filters on the unscaled values so the variance
threshold can identify genuinely low-variance features; it then scales the
retained features before computing distances. It checks for remaining nulls,
validates the final feature dataframe shape, and verifies that both distance
matrices match the number of input rows.

On success, the script prints the input shape, feature counts, model-ready
shape, and both distance matrix shapes. When called as a Python function,
`run_pipeline` returns the model-ready dataframe, the distance-matrix
dictionary, and the retained feature-name list. It does not write these
processed outputs to disk.

> **Memory note:** Pairwise distances contain one value for every pair of
> customers. For 5,000 rows, the two full matrices together require
> approximately 400 MB when stored as 64-bit floats, in addition to the data
> and runtime memory.

## Repository layout

```text
.
├── generate_mzansi_data.py
├── mzansi_customers.csv
├── mzansi_data_pipeline.py
├── README.md
└── requirements.txt
```

The generated CSV is included in the repository. Regenerate it with
`python generate_mzansi_data.py` before running the pipeline if it is missing
or you want a fresh dataset.
