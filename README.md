# Comparative Analysis of Model Selection Criteria for Symbolic Regression Using Genetic Programming

This is the validation framework used in the article "Comparative Analysis of Model Selection Criteria for Symbolic Regression Using Genetic Programming". The main idea is to calculate and compare different model selection metrics (MSE, RMSE, AIC, BIC, MDL, and PSM) on both training and validation sets to see how they differ and which ones actually help with model selection.

## What This Does

The framework runs PySR (PySymbolic Regression) models and calculates metrics separately for training and validation data. The whole point is to see how these metrics compare, and whether they behave the same on training vs validation? Which ones actually predict validation performance well?

For the data splitting part, Kernel Density Estimation (KDE) is used to separate the dataset into high and low density regions. This is really just a way to create train/validation/test splits that make sense. The actual focus is on the metrics themselves, not the splitting method.

## Files

- `main.py`: Main script that runs everything. Does parallel processing for multiple datasets.
- `kde_analysis.py`: Does the KDE stuff to split data into inside/outside regions
- `data_splitter.py`: Handles train/validation/test splitting
- `model_trainer.py`: Sets up PySR configuration
- `m1_evaluation.py`: Where all the metric calculations happen

## How Metrics Are Calculated

Each metric is computed separately for training and validation. Here's the breakdown:

**MSE and RMSE**: calculate mean squared error and root mean squared error on training predictions vs targets, then do the same for validation. The difference between them shows how well the model generalises.

**AIC**: The formula is `-2 * log_likelihood + 2 * k` where `k` is the number of parameters (basically constants in the equation). It's calculated separately using training log-likelihood and validation log-likelihood. The log-likelihood assumes a Gaussian distribution, with sigma estimated from the residuals.

**BIC**: Similar to AIC but penalises complexity more: `-2 * log_likelihood + log(n) * k` where `n` is sample size. Also computed separately for train and validation.

**MDL**: This one's a bit more involved. It combines negative log-likelihood with complexity penalties based on the equation structure, things like the number of symbols, distinct symbols, and it uses the Fisher Information Matrix. Computed separately for train and validation using the appropriate log-likelihood and sigma for each.

**PSM**: This is PySR's own scoring metric. For training, it's just read from PySR's `equations_df['score']` column. For validation, it's calculated manually using the same formula PySR uses: `score = -log(loss_i / loss_{i-1}) / (complexity_i - complexity_{i-1})`. This compares each equation to the previous one in the Pareto front. The validation version uses validation MSE instead of training MSE.

The interesting bit is comparing these metrics between train and validation. If a training metric correlates well with validation performance, that's useful for model selection. The framework also computes Spearman correlations between training metrics and validation MSE to see which ones are most predictive.

## Data Splitting

The KDE splitting is just a method to create the splits, the real focus is on how the metrics behave on these different sets. KDE is used to split the dataset:
- "Inside" region: about 80% of data, high density
- "Outside" region: remaining 20%, low density

Then depending on whether validation is used:
- **With validation** (`USE_VALIDATION=True`): Inside region → 80% Train, 20% Validation; Outside region → 100% Test
- **Without validation** (`USE_VALIDATION=False`): Inside region → 100% Train; Outside region → 100% Test

## Setup

Need Python 3.8 or later. Required packages:
- NumPy, Pandas, Scikit-learn, Matplotlib
- PySR (PySymbolic Regression) needs Julia installed first, then `pip install pysr`. The rest are straightforward with pip.
- JAX, SymPy, SciPy

## Running Experiments

Configuration is in `main.py`. Need to set:
- Which datasets to process (`DATASETS` list)
- KDE bandwidth values (usually 0.3 works)
- Number of runs (default 30)
- Whether to use validation
- Data file paths and output directory

Run with:
```bash
python main.py --workers 4 --start-run 1 --end-run 30
```

The `--workers` flag sets how many datasets to process in parallel. More workers = faster if you have multiple cores. The `--start-run` and `--end-run` flags let you run a subset of runs.

## Output Files

For each dataset, the code generates:

**Per-run files**:
- `gp_model_evaluation_results_run_{N}.csv`: RMSE for train, validation, test
- `gp_model_selection_criteria_run_{N}.csv`: All metrics (MSE, AIC, BIC, MDL, PSM) for that run, separate columns for train and validation
- `pysr_equations_run_{N}.csv`: All equations in the Pareto front
- `yhat_gpe_run_{N}.csv`: Best equation predictions on synthetic data
- `Residuals_vs_Distance_{model}_Run{N}.pdf` and `.png`: Residual plots

**Combined files** (all runs):
- `gp_model_evaluation_results.csv`: All runs combined
- `gp_model_selection_criteria.csv`: All metrics from all runs
- `pysr_equations_all_runs.csv` - Every equation from every run
- `spearman_correlations_vs_val_mse.csv`: Correlation analysis (only if validation enabled)
- `plot_run_last.png` and `.pdf`: Data distribution visualisation

**Diagnostic files**:
- `nan_statistics_report.txt`: NaN values found
- `skipped_equations_run_{N}.csv`: Equations skipped due to NaN predictions
- `worker.log`: Execution log

## Reproducibility

Each run uses a deterministic seed based on run number, run 1 uses seed 0, run 2 uses seed 1, etc. So running the same experiment twice gives the same results (assuming same data and config).

## Data Format

Input datasets should be NumPy arrays (`.npy` files) with shape `(n_samples, n_features + 1)`. Last column is the target variable, other columns are features.

## Notes

The code uses multiprocessing with spawn method. All numerical libraries are set to use single threads to avoid oversubscription when running in parallel.

There's also extensive NaN checking, if NaN values are found in data or predictions, they're logged and problematic equations are skipped. This is to help catch issues early.
