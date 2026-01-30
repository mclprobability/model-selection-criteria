import numpy as np
import math
import pandas as pd
import os
from sklearn.metrics import mean_squared_error
from data_splitter import split_data
from model_trainer import get_models
from sklearn.neighbors import KernelDensity
from sklearn.linear_model import LinearRegression
import time
import matplotlib.pyplot as plt
import re
from collections import Counter
import jax.numpy as jnp
import jax
# Configure JAX to use CPU only to avoid GPU/CUDA initialisation issues in multiprocessing
jax.config.update('jax_platform_name', 'cpu')
import sympy as sp
from scipy.stats import spearmanr
from interval import interval, inf, imath
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*overflow encountered.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*invalid value encountered.*')

import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42           # TrueType fonts
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']


class ModelEvaluator:
    def __init__(self):
        self.start_time = time.time()

    def sqrt(self, value):
        return np.sqrt(np.maximum(value, 0))

    def calculate_sigma_err(self, y_true, y_pred):
        sigma_err = np.std(y_true - y_pred)
        return sigma_err

    def calculate_mse(self, y_true, y_pred):
        mse = np.mean((y_true - y_pred) ** 2)
        return mse

    def gaussian_likelihood(self, y_true, y_pred):
        """Calculate gaussian likelihood"""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        resid = y_true - y_pred
        sigma = float(np.std(resid))
        
        # Edge case: perfect fit or constant prediction
        # Avoid division by zero
        if sigma <= 0:
            sigma = 1e-8
        
        n = len(y_true)
        ll = (-(n / 2) * jnp.log(2 * jnp.pi * sigma ** 2)) - ((1 / (2 * sigma ** 2)) * jnp.sum((y_true - y_pred) ** 2))
        
        return float(ll), sigma

    def gaussian_likelihood_with_sigma(self, y_true, y_pred, sigma_err):
        """Compute Gaussian log-likelihood with provided sigma for Fisher Information calculations"""
        y_true = jnp.array(y_true)
        y_pred = jnp.array(y_pred)
        n = len(y_true)
        log_likelihood = (-(n / 2) * jnp.log(2 * jnp.pi * sigma_err ** 2)) - (
                (1 / (2 * sigma_err ** 2)) * (jnp.sum((y_true - y_pred) ** 2)))
        return log_likelihood

    def count_constants(self, equation):
        """Extract and count numerical constants in symbolic expression"""
        if not isinstance(equation, str):
            equation = str(equation)
        constants = re.findall(r'\b\d+\.\d+\b', equation)
        constants_count = Counter(constants)
        return constants_count, sum(constants_count.values())

    def calculate_aic(self, log_likelihood, k):
        """Calculate AIC"""
        return (-2 * log_likelihood) + (2 * k)

    def calculate_aicc(self, log_likelihood, k, n):
        aic = (-2 * log_likelihood) + (2 * k)
        adjusted = (2 * k * (k + 1)) / (n - k - 1)
        return aic + adjusted

    def calculate_bic(self, log_likelihood, k, n):
        """Calculate BIC"""
        return (-2 * log_likelihood) + (jnp.log(n) * k)

    def fisher_information_matrix(self, log_likelihood_func, params):
        """Compute Fisher Information Matrix"""
        hessian = jax.hessian(log_likelihood_func)(params)
        return -hessian

    def calculate_mdl(self, log_likelihood, fisher_info_matrix, params, equation):
        """Calculate MDL"""
        k = len(params)
        _, u = self.count_distinct_symbols(equation)
        w, _ = self.count_total_symbols(equation)
        mdl = -log_likelihood + (w * np.log(u)) - ((k / 2) * np.log(3)) + np.sum(
            [0.5 * np.log(fisher_info_matrix[i, i]) + np.log(np.abs(params[i])) for i in range(k)])
        return mdl

    def count_distinct_symbols(self, equation):
        """Count unique symbols (variables, constants, operators) in expression"""
        if not isinstance(equation, str):
            equation = str(equation)
        pattern = r'[a-zA-Z_]\w*|\d+\.\d+|\d+|[-+*/^]'
        tokens = re.findall(pattern, equation)
        unique_symbols = set(tokens)
        return unique_symbols, len(unique_symbols)

    def count_total_symbols(self, equation):
        """Count total symbols (with repetition) in expression."""
        if not isinstance(equation, str):
            equation = str(equation)
        pattern = r'[a-zA-Z_]\w*|\d+\.\d+|\d+|[-+*/^]'
        tokens = re.findall(pattern, equation)
        return len(tokens), tokens

    def ensure_column_lengths_consistent(self, results):
        """Validate that all result columns have consistent lengths (for DataFrame creation)"""
        lengths = {key: len(values) for key, values in results.items()}
        unique_lengths = set(lengths.values())
        if len(unique_lengths) > 1:
            raise ValueError(f"Inconsistent column lengths detected: {lengths}. All columns must have the same length.")



std_epsilon = 0.3

fit_values = []
X_synth_values, y_synth_values = {}, {}
equations_list = []
complexity_values = []
yhat_gpe_values = []


def save_synthetic_data(X_synth, y_synth, feature_names, filename, output_dir):
    if X_synth.shape[0] == y_synth.shape[0] and X_synth.shape[0] > 0:
        df = pd.DataFrame(X_synth, columns=feature_names)
        df["target"] = y_synth
        df.to_csv(os.path.join(output_dir, filename), index=False)
        print(f"{filename} saved.")
    else:
        print(f"Skipping {filename}: X_synth ({X_synth.shape[0]}) & y_synth ({y_synth.shape[0]}) length mismatch.")


def save_run_results_cv(gp_results, model_selection_criteria, run_num, output_dir):
    """Save results for a specific run in CV mode"""
    # Filter results for current run
    run_gp_results = [r for r in gp_results if r[0] == run_num]
    run_model_selection = [r for r in model_selection_criteria if r[0] == run_num]
    
    # Save GP results
    if run_gp_results:
        gp_results_df = pd.DataFrame(run_gp_results, columns=[
            "Run", "Fold", "Equation_Index",
            "RMSE_Train", "RMSE_Val", "RMSE_Test"
        ])
        gp_results_df.to_csv(os.path.join(output_dir, f"gp_model_evaluation_results_cv_run_{run_num}.csv"), index=False)
        print(f"Saved: gp_model_evaluation_results_cv_run_{run_num}.csv")
    
    # Save model selection criteria
    if run_model_selection:
        model_selection_df = pd.DataFrame(run_model_selection, columns=[
            "Run", "Fold", "Equation_Index", "Complexity", "Constant_Num", "Total_Symbols", "Distinct_Symbols",
            "MSE_Train", "MSE_Val", "MSE_Test",
            "Sigma_Train", "Sigma_Val", "Log_likelihood_Train", "Log_likelihood_Val",
            "AIC_Train", "AIC_Val",
            "BIC_Train", "BIC_Val", "MDL_Train", "MDL_Val",
            "PSM_Train", "PSM_Val"
        ])
        model_selection_df.to_csv(os.path.join(output_dir, f"gp_model_selection_criteria_cv_run_{run_num}.csv"), index=False)
        print(f"Saved: gp_model_selection_criteria_cv_run_{run_num}.csv")


def save_run_results(gp_results, model_selection_criteria, run_num, output_dir):
    """Save results for a specific run"""
    # Filter results for current run
    run_gp_results = [r for r in gp_results if r[0] == run_num]
    run_model_selection = [r for r in model_selection_criteria if r[0] == run_num]
    
    # Save GP results
    if run_gp_results:
        gp_results_df = pd.DataFrame(run_gp_results, columns=[
            "Run", "Equation_Index",
            "RMSE_Train", "RMSE_Val", "RMSE_Test"
        ])
        gp_results_df.to_csv(os.path.join(output_dir, f"gp_model_evaluation_results_run_{run_num}.csv"), index=False)
        print(f"Saved: gp_model_evaluation_results_run_{run_num}.csv")
    
    # Save model selection criteria
    if run_model_selection:
        model_selection_df = pd.DataFrame(run_model_selection, columns=[
            "Run", "Equation_Index", "Complexity", "Constant_Num", "Total_Symbols", "Distinct_Symbols",
            "MSE_Train", "MSE_Val", "MSE_Test",
            "Sigma_Train", "Sigma_Val", "Log_likelihood_Train", "Log_likelihood_Val",
            "AIC_Train", "AIC_Val",
            "BIC_Train", "BIC_Val", "MDL_Train", "MDL_Val",
            "PSM_Train", "PSM_Val"
        ])
        model_selection_df.to_csv(os.path.join(output_dir, f"gp_model_selection_criteria_run_{run_num}.csv"), index=False)
        print(f"Saved: gp_model_selection_criteria_run_{run_num}.csv")


def check_predictions_for_nan(predictions_dict, equation_index, equation_str, output_dir, run=None, fold=None):
    """
    Check if any predictions contain NaN or infinity values.
    
    Parameters:
    -----------
    predictions_dict : dict
        Dictionary with keys like 'train', 'val', 'test', 'synthetic'
        and values as numpy arrays of predictions
    equation_index : int
        Index of the equation being evaluated
    equation_str : str
        String representation of the equation
    output_dir : str
        Directory to save NaN/infinity reports
    run : int, optional
        Run number
    fold : int, optional
        Fold number (for CV mode)
    
    Returns:
    --------
    bool : True if NaN or infinity detected, False otherwise
    dict : Dictionary with invalid counts per prediction type
    """
    has_invalid = False
    invalid_counts = {}
    
    for pred_type, pred_array in predictions_dict.items():
        if pred_array is not None and len(pred_array) > 0:
            # Check for both NaN and infinity
            invalid_count = np.sum(~np.isfinite(pred_array))
            invalid_counts[pred_type] = invalid_count
            if invalid_count > 0:
                has_invalid = True
    
    if has_invalid:
        # Log which predictions have NaN
        run_str = f"_run{run}" if run is not None else ""
        fold_str = f"_fold{fold}" if fold is not None else ""
        safe_name = f"equation_{equation_index}{run_str}{fold_str}".replace(' ', '_')
        
        # Save invalid values report
        invalid_report = []
        invalid_report.append(f"NaN/Infinity DETECTED in predictions for equation {equation_index}")
        invalid_report.append(f"Equation: {equation_str}")
        invalid_report.append(f"Run: {run if run is not None else 'N/A'}")
        invalid_report.append(f"Fold: {fold if fold is not None else 'N/A'}")
        invalid_report.append("\nInvalid (NaN/infinity) counts per prediction type:")
        
        invalid_csv_rows = []
        for pred_type, invalid_count in invalid_counts.items():
            if invalid_count > 0:
                pred_array = predictions_dict[pred_type]
                nan_count = np.sum(np.isnan(pred_array))
                inf_count = np.sum(np.isinf(pred_array))
                invalid_report.append(f"  {pred_type}: {invalid_count} invalid values (NaN: {nan_count}, Infinity: {inf_count}) out of {len(pred_array)}")
                # Find which indices have NaN or infinity
                invalid_indices = np.where(~np.isfinite(pred_array))[0]
                nan_indices = np.where(np.isnan(pred_array))[0]
                inf_indices = np.where(np.isinf(pred_array))[0]
                invalid_report.append(f"    NaN at indices: {list(nan_indices)}")
                invalid_report.append(f"    Infinity at indices: {list(inf_indices)}")
                
                # Add to CSV
                for idx in invalid_indices:
                    is_nan = np.isnan(pred_array[idx])
                    is_inf = np.isinf(pred_array[idx])
                    invalid_csv_rows.append({
                        'equation_index': equation_index,
                        'equation': equation_str,
                        'run': run if run is not None else None,
                        'fold': fold if fold is not None else None,
                        'prediction_type': pred_type,
                        'row_index': int(idx),
                        'is_nan': is_nan,
                        'is_inf': is_inf,
                        'total_predictions': len(pred_array),
                        'invalid_count': invalid_count
                    })
        
        # Save report
        txt_file = os.path.join(output_dir, f"invalid_predictions_{safe_name}.txt")
        with open(txt_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write("NaN/INFINITY PREDICTIONS REPORT\n")
            f.write("="*80 + "\n\n")
            f.write("\n".join(invalid_report))
            f.write("\n" + "="*80 + "\n")
        
        if invalid_csv_rows:
            csv_file = os.path.join(output_dir, f"invalid_predictions_{safe_name}.csv")
            pd.DataFrame(invalid_csv_rows).to_csv(csv_file, index=False)
        
        print(f"\n[WARNING] Equation {equation_index} produces NaN/infinity predictions - SKIPPING")
        print(f"  Equation: {equation_str}")
        for pred_type, invalid_count in invalid_counts.items():
            if invalid_count > 0:
                pred_array = predictions_dict[pred_type]
                nan_count = np.sum(np.isnan(pred_array))
                inf_count = np.sum(np.isinf(pred_array))
                print(f"  {pred_type}: {invalid_count}/{len(pred_array)} invalid (NaN: {nan_count}, Infinity: {inf_count})")
        print(f"  Reports saved to: {txt_file}")
        if invalid_csv_rows:
            print(f"  Details saved to: {csv_file}")
    
    return has_invalid, invalid_counts


def evaluate_models(bandwidths, feature_names, output_dir, num_runs=2, use_validation=True, start_run=1, end_run=None):
    # Determine run range
    if end_run is None:
        end_run = num_runs
    start_run = max(1, start_run)
    end_run = min(num_runs, end_run)
    
    gp_results = []
    model_selection_criteria = []
    
    yhat_gpe_values = []
    
    # List to collect all equations across all runs (one Pareto front per run/fold)
    all_equations_list = []
    
    # Track skipped equations due to NaN
    skipped_equations = []

    def to_float(x):
        """handling SymPy expressions"""
        try:
            return float(x)
        except Exception:
            try:
                if hasattr(x, 'evalf'):
                    x = x.evalf()
                return float(x)
            except Exception:
                try:
                    return float(sp.N(x).evalf())
                except Exception:
                    return float('nan')

    for bandwidth in bandwidths:
        # Unified mode: use_validation controls whether to split inside region
        num_features = None
        models = get_models()
        evaluator = ModelEvaluator()

        # for run in range(num_runs):
        for run in range(start_run - 1, end_run):
            start_time = time.time()
            print(f"Run {run + 1}/{num_runs} - Bandwidth: {bandwidth:.3f} - Validation: {use_validation}")
            
            # Use run as random_state to get different train/val/test splits for each run
            data_split = split_data(bandwidth, feature_names, output_dir, random_state=run, use_validation=use_validation)
            if data_split is None:
                print(f"No split data for bandwidth={bandwidth:.2f} in run {run + 1}. Skipping.")
                continue

            (X_train, y_train,
             X_val, y_val,
             X_test, y_test) = data_split
            
            if num_features is None:
                num_features = X_train.shape[1]

            # per-run synthetic stores
            X_synth_values, y_synth_values = {}, {}

            for model_name, model in models.items():
                model.set_params(random_state=run)
                
                # Check for NaN before fitting
                if np.any(np.isnan(X_train)):
                    print(f"\n[ERROR] NaN detected in X_train before fitting {model_name}")
                    print(f"  Shape: {X_train.shape}")
                    nan_rows = np.where(np.any(np.isnan(X_train), axis=1))[0]
                    nan_cols = np.where(np.any(np.isnan(X_train), axis=0))[0]
                    print(f"  Rows with NaN: {nan_rows}")
                    print(f"  Columns with NaN: {nan_cols}")
                    
                    # Save NaN details to file
                    nan_csv_rows = []
                    for col_idx in nan_cols:
                        col_nan_rows = np.where(np.isnan(X_train[:, col_idx]))[0]
                        col_name = feature_names[col_idx] if col_idx < len(feature_names) else f"col_{col_idx}"
                        print(f"    Column {col_idx} ({col_name}): NaN at rows {col_nan_rows}")
                        for row_idx in col_nan_rows:
                            nan_csv_rows.append({
                                'data_name': f'X_train_{model_name}_run{run+1}',
                                'row_index': int(row_idx),
                                'column_name': col_name,
                                'column_index': int(col_idx),
                                'value': None
                            })
                    
                    if nan_csv_rows:
                        safe_name = f"X_train_{model_name}_run{run+1}".replace(' ', '_')
                        csv_file = os.path.join(output_dir, f"nan_detection_{safe_name}.csv")
                        pd.DataFrame(nan_csv_rows).to_csv(csv_file, index=False)
                        print(f"  Saved NaN details to: {csv_file}")
                    
                    raise ValueError(f"NaN values found in X_train for {model_name}")
                
                if np.any(np.isnan(y_train)):
                    print(f"\n[ERROR] NaN detected in y_train before fitting {model_name}")
                    print(f"  Shape: {y_train.shape}")
                    nan_indices = np.where(np.isnan(y_train))[0]
                    print(f"  NaN at indices: {nan_indices}")
                    
                    # Save NaN details to file
                    nan_csv_rows = [{
                        'data_name': f'y_train_{model_name}_run{run+1}',
                        'row_index': int(idx),
                        'column_name': 'target',
                        'column_index': None,
                        'value': None
                    } for idx in nan_indices]
                    
                    if nan_csv_rows:
                        safe_name = f"y_train_{model_name}_run{run+1}".replace(' ', '_')
                        csv_file = os.path.join(output_dir, f"nan_detection_{safe_name}.csv")
                        pd.DataFrame(nan_csv_rows).to_csv(csv_file, index=False)
                        print(f"  Saved NaN details to: {csv_file}")
                    
                    raise ValueError(f"NaN values found in y_train for {model_name}")
                
                fit = model.fit(X_train, y_train)
                fit_values.append(fit)

                yhat_train = model.predict(X_train)
                yhat_val = model.predict(X_val) if X_val.shape[0] > 0 else np.array([])
                yhat_test = model.predict(X_test) if X_test.shape[0] > 0 else np.array([])

                # distances & residuals
                centroid = np.mean(X_train, axis=0)
                train_distances = np.linalg.norm(X_train - centroid, axis=1)
                val_distances = np.linalg.norm(X_val - centroid, axis=1) if X_val.shape[0] > 0 else np.array([])
                test_distances = np.linalg.norm(X_test - centroid, axis=1) if X_test.shape[0] > 0 else np.array([])

                y_train_residuals = y_train.flatten() - yhat_train
                y_val_residuals = y_val.flatten() - yhat_val if X_val.shape[0] > 0 else np.array([])
                y_test_residuals = y_test.flatten() - yhat_test if X_test.shape[0] > 0 else np.array([])

                all_distances = np.concatenate([train_distances, val_distances, test_distances])
                all_residuals = np.concatenate([np.abs(y_train_residuals), np.abs(y_val_residuals), np.abs(y_test_residuals)])

                if np.any(np.isnan(all_residuals)) or np.any(np.isnan(all_distances)):
                    print("Found NaNs in inputs to LinearRegression")
                    continue

                reg = LinearRegression().fit(all_distances.reshape(-1, 1), all_residuals)
                line_x = np.linspace(all_distances.min(), all_distances.max(), 1000)
                line_y = reg.predict(line_x.reshape(-1, 1))

                plt.figure(figsize=(10, 8))
                plt.scatter(train_distances, np.abs(y_train_residuals), alpha=0.5, label='Train Residuals', color='red', edgecolors='none')
                if X_val.shape[0] > 0:
                    plt.scatter(val_distances, np.abs(y_val_residuals), alpha=0.5, label='Val Residuals', color='blue', edgecolors='none')
                if X_test.shape[0] > 0:
                    plt.scatter(test_distances, np.abs(y_test_residuals), alpha=0.5, label='Test Residuals', color='green', edgecolors='none')
                plt.plot(line_x, line_y, color='black', label='Fit Line')
                plt.xlabel('Distance from Centroid', fontsize=16)
                plt.ylabel('Absolute Residuals', fontsize=16)
                plt.title(f'Residuals vs. Distance\nModel: {model_name}, Run: {run + 1}', fontsize=18)
                plt.legend(fontsize=12)
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"Residuals_vs_Distance_{model_name}_Run{run + 1}.pdf"))
                plt.savefig(os.path.join(output_dir, f"Residuals_vs_Distance_{model_name}_Run{run + 1}.png"))
                plt.close()

                # synthetic generation from low-density training region
                kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
                kde.fit(X_train)
                log_scores = kde.score_samples(X_train)
                num_required = max(10, int(0.1 * len(X_train)))
                lowest_density_indices = np.argsort(log_scores)[:num_required]
                X_outside_kde = X_train[lowest_density_indices]

                X_synth = []
                y_synth = []
                if X_outside_kde.shape[0] > 0:
                    num_generated = 0
                    
                    num_synthetic_samples = max(10, int(0.2 * len(X_train)))  # 20% of original dataset
                    while num_generated < num_synthetic_samples:
                        synthetic_sample = X_outside_kde[num_generated % X_outside_kde.shape[0]] + np.random.normal(0, std_epsilon, size=num_features)
                        X_synth.append(synthetic_sample)
                        y_synth.append(model.predict(synthetic_sample.reshape(1, -1))[0])
                        num_generated += 1

                    X_synth_values[model_name] = np.array(X_synth)
                    y_synth_values[model_name] = np.array(y_synth)
                    
                    if model_name == "PySR":  # Only print once
                        print(f"    Synthetic data: {len(X_synth_values[model_name])} samples generated (20% of train size)")

                    save_synthetic_data(
                        X_synth_values[model_name], y_synth_values[model_name], feature_names,
                        f"X_synth_{model_name.lower()}_{run + 1}.csv", output_dir
                    )

            # PySR per-equation metrics
            if "PySR" in models:
                gp_model = models["PySR"]
                yhat_gpe = None
                min_rmse = float("inf")
                
                # Track previous equation's values for PSM calculation
                prev_mse_train = None
                prev_mse_val = None
                prev_complexity = None

                for j in range(gp_model.equations_.shape[0]):
                    equations_df = gp_model.equations_
                    equation = gp_model.sympy(j)
                    complexity = equations_df.iloc[j, 0]
                    _, k = evaluator.count_constants(equation)
                    w, _ = evaluator.count_total_symbols(equation)
                    _, u = evaluator.count_distinct_symbols(equation)

                    # predictions
                    yhat_train_pysr = gp_model.predict(X_train, index=j)
                    yhat_val_pysr = gp_model.predict(X_val, index=j) if X_val.shape[0] > 0 else np.array([])
                    yhat_test_pysr = (gp_model.predict(X_test, index=j)
                                     if X_test is not None and X_test.shape[0] > 0
                                     else np.array([]))

                    # synthetic for PySR
                    if "PySR" not in X_synth_values or X_synth_values["PySR"] is None or X_synth_values["PySR"].size == 0:
                        if len(X_synth_values) > 0:
                            first_model = next(iter(X_synth_values))
                            X_synth = X_synth_values[first_model]
                            y_synth = y_synth_values[first_model]
                        else:
                            # Skip this equation if no synthetic data is available
                            continue
                    else:
                        X_synth = X_synth_values["PySR"]
                        y_synth = y_synth_values["PySR"]

                    yhat_train_ext_pysr = gp_model.predict(X_synth, index=j)
                    
                    # Check for NaN in predictions - skip this equation if found
                    equation_str = str(equation)
                    predictions_dict = {
                        'train': yhat_train_pysr,
                        'val': yhat_val_pysr if len(yhat_val_pysr) > 0 else None,
                        'test': yhat_test_pysr if len(yhat_test_pysr) > 0 else None,
                        'synthetic': yhat_train_ext_pysr
                    }
                    
                    has_invalid, invalid_counts = check_predictions_for_nan(
                        predictions_dict, j, equation_str, output_dir, run=run+1
                    )
                    
                    if has_invalid:
                        skipped_equations.append({
                            'run': run + 1,
                            'fold': None,
                            'equation_index': j,
                            'equation': equation_str,
                            'nan_counts': invalid_counts  # Keep name for backward compatibility
                        })
                        continue  # Skip this equation

                    # Calculate metrics (with NaN filtering)
                    mse_train = mean_squared_error(y_train, yhat_train_pysr)
                    mse_val = mean_squared_error(y_val, yhat_val_pysr) if X_val.shape[0] > 0 else np.nan
                    mse_test = mean_squared_error(y_test, yhat_test_pysr) if len(yhat_test_pysr) > 0 else np.nan
                    
                    loglike_train, sigma_train = evaluator.gaussian_likelihood(y_train, yhat_train_pysr)
                    loglike_val, sigma_val = (evaluator.gaussian_likelihood(y_val, yhat_val_pysr) 
                                             if X_val.shape[0] > 0 else (np.nan, np.nan))
                    
                    aic_train = evaluator.calculate_aic(loglike_train, k)
                    aic_val = evaluator.calculate_aic(loglike_val, k) if not np.isnan(loglike_val) else np.nan
                    bic_train = evaluator.calculate_bic(loglike_train, k, len(y_train))
                    bic_val = evaluator.calculate_bic(loglike_val, k, len(y_val)) if X_val.shape[0] > 0 and not np.isnan(loglike_val) else np.nan
                    fim_train = evaluator.fisher_information_matrix(
                        lambda p: evaluator.gaussian_likelihood_with_sigma(y_train, yhat_train_pysr, p[0]),
                        jnp.array([sigma_train], dtype=jnp.float32))
                    mdl_train = evaluator.calculate_mdl(loglike_train, fim_train, [sigma_train], equation)
                    fim_val = (evaluator.fisher_information_matrix(
                        lambda p: evaluator.gaussian_likelihood_with_sigma(y_val, yhat_val_pysr, p[0]),
                        jnp.array([sigma_val], dtype=jnp.float32)) 
                        if X_val.shape[0] > 0 and not np.isnan(sigma_val) else None)
                    mdl_val = (evaluator.calculate_mdl(loglike_val, fim_val, [sigma_val], equation) 
                              if fim_val is not None else np.nan)
                    
                    # PSM (PySR Score Metric) - read from PySR equations CSV file (score column)
                    # PySR's score formula: score = -log(loss_i / loss_{i-1}) / (complexity_i - complexity_{i-1})
                    # This compares equation i to the previous equation i-1 in the Pareto front
                    equations_df = gp_model.equations_
                    try:
                        if 'score' in equations_df.columns:
                            pysr_score = to_float(equations_df.iloc[j]['score'])
                            
                            # Compute validation-specific PSM score using the same formula with validation MSE
                            # score_val = -log(mse_val_i / mse_val_{i-1}) / (complexity_i - complexity_{i-1})
                            if (X_val.shape[0] > 0 and not np.isnan(mse_val) and not np.isnan(mse_train) and
                                prev_mse_val is not None and prev_complexity is not None and
                                prev_mse_val > 0 and mse_val > 0 and complexity != prev_complexity):
                                # Compute validation PSM using PySR's formula
                                loss_ratio = mse_val / prev_mse_val
                                complexity_diff = complexity - prev_complexity
                                if loss_ratio > 0 and complexity_diff != 0:
                                    pysr_score_val = -np.log(loss_ratio) / complexity_diff
                                else:
                                    pysr_score_val = np.nan
                            else:
                                # First equation or missing data - cannot compute relative score
                                pysr_score_val = np.nan
                        else:
                            # Fallback if score column doesn't exist
                            pysr_score = np.nan
                            pysr_score_val = np.nan
                            print(f"WARNING: 'score' column not found in equations_df for equation {j}")
                    except (KeyError, IndexError, ValueError) as e:
                        # Fallback if score cannot be read
                        pysr_score = np.nan
                        pysr_score_val = np.nan
                        print(f"WARNING: Could not read score from equations_df for equation {j}: {type(e).__name__}: {str(e)}")
                    
                    # Update previous values for next iteration
                    prev_mse_train = mse_train
                    prev_mse_val = mse_val if X_val.shape[0] > 0 and not np.isnan(mse_val) else None
                    prev_complexity = complexity

                    rmse_train = np.sqrt(mse_train)
                    rmse_val = np.sqrt(mse_val) if not np.isnan(mse_val) else np.nan
                    rmse_test = np.sqrt(mse_test) if not np.isnan(mse_test) else np.nan
                    
                    gp_results.append([run + 1, j, rmse_train, rmse_val, rmse_test])

                    model_selection_criteria.append([
                        run + 1, j, complexity, k, w, u,
                        mse_train, mse_val, mse_test,
                        sigma_train, sigma_val, float(loglike_train), float(loglike_val) if not np.isnan(loglike_val) else np.nan, aic_train, aic_val,
                        bic_train, bic_val, mdl_train, mdl_val, pysr_score, pysr_score_val
                    ])

                    if not np.isnan(rmse_train) and rmse_train < min_rmse:
                        min_rmse = rmse_train
                        yhat_gpe = yhat_train_ext_pysr

                # Save yhat_gpe values into CSV file
                if yhat_gpe is not None:
                    yhat_gpe_df = pd.DataFrame(yhat_gpe, columns=["yhat_gpe"])
                    yhat_gpe_filename = os.path.join(output_dir, f"yhat_gpe_run_{run + 1}.csv")
                    yhat_gpe_df.to_csv(yhat_gpe_filename, index=False)
                    print(f"Saved yhat_gpe values for Run {run + 1} to {yhat_gpe_filename}")

                # Save PySR Pareto front equations for this run
                equations_df = gp_model.equations_.copy()
                equations_df['run'] = run + 1
                equations_df['equation_index'] = range(len(equations_df))
                
                # Add equation strings
                equation_strings = []
                for j in range(len(equations_df)):
                    try:
                        equation_str = str(gp_model.sympy(j))
                        equation_strings.append(equation_str)
                    except:
                        equation_strings.append("Error parsing equation")
                equations_df['equation_string'] = equation_strings
                
                # Save individual run file
                pysr_equations_filename = os.path.join(output_dir, f"pysr_equations_run_{run + 1}.csv")
                equations_df.to_csv(pysr_equations_filename, index=False)
                print(f"Saved PySR Pareto front equations for Run {run + 1} to {pysr_equations_filename}")
                
                # Append to combined list
                all_equations_list.append(equations_df)

            end_time = time.time()
            print("ETA: ", end_time - start_time)
            
            # Save results for this run
            save_run_results(gp_results, model_selection_criteria, run + 1, output_dir)
            print(f"Saved results for Run {run + 1}.")
            
            # Save summary of skipped equations for this run
            run_skipped = [eq for eq in skipped_equations if eq['run'] == run + 1]
            if run_skipped:
                # Flatten nan_counts for CSV
                skipped_rows = []
                for eq in run_skipped:
                    row = {
                        'run': eq['run'],
                        'fold': eq['fold'],
                        'equation_index': eq['equation_index'],
                        'equation': eq['equation']
                    }
                    # Add NaN counts per prediction type
                    for pred_type, count in eq['nan_counts'].items():
                        row[f'nan_count_{pred_type}'] = count
                    skipped_rows.append(row)
                
                skipped_df = pd.DataFrame(skipped_rows)
                skipped_file = os.path.join(output_dir, f"skipped_equations_run_{run + 1}.csv")
                skipped_df.to_csv(skipped_file, index=False)
                print(f"  Skipped {len(run_skipped)} equations due to NaN predictions (saved to {skipped_file})")

        # Distribution figure (last run)
        plt.figure(figsize=(10, 6))
        plt.scatter(X_train[:, 0], X_train[:, 1], c='red', label="Train Data", alpha=0.7)
        if X_val.shape[0] > 0:
            plt.scatter(X_val[:, 0], X_val[:, 1], c='blue', label="Validation Data", alpha=0.7)
        if X_test.shape[0] > 0:
            plt.scatter(X_test[:, 0], X_test[:, 1], c='green', label="Test", alpha=0.7)
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.title("Distribution Dataset")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(output_dir, f"plot_run_last.png"))
        plt.savefig(os.path.join(output_dir, f"plot_run_last.pdf"))
        plt.close()

        # SAVE RESULTS
        gp_results_df = pd.DataFrame(gp_results, columns=[
            "Run", "Equation_Index",
            "RMSE_Train", "RMSE_Val", "RMSE_Test"
        ])
        gp_results_df.to_csv(os.path.join(output_dir, "gp_model_evaluation_results.csv"), index=False)

        model_selection_df = pd.DataFrame(model_selection_criteria, columns=[
            "Run", "Equation_Index", "Complexity", "Constant_Num", "Total_Symbols", "Distinct_Symbols",
            "MSE_Train", "MSE_Val", "MSE_Test",
            "Sigma_Train", "Sigma_Val", "Log_likelihood_Train", "Log_likelihood_Val",
            "AIC_Train", "AIC_Val",
            "BIC_Train", "BIC_Val", "MDL_Train", "MDL_Val",
            "PSM_Train", "PSM_Val"
        ])
        model_selection_df.to_csv(os.path.join(output_dir, "gp_model_selection_criteria.csv"), index=False)
        print("Saved: gp_model_selection_criteria.csv")

        # Spearman correlation vs. Validation MSE per run (only if validation is used)
        if use_validation:
            metrics_to_compare = ["AIC_Train", "BIC_Train", "MDL_Train", "MSE_Train", "PSM_Train"]
            correlation_results = []
            for run, group in model_selection_df.groupby("Run"):
                correlations = {"Run": run}
                for metric in metrics_to_compare:
                    try:
                        x = pd.to_numeric(group[metric], errors='coerce')
                        y = pd.to_numeric(group["MSE_Val"], errors='coerce')
                        valid = ~(x.isna() | y.isna())
                        rho, _ = spearmanr(x[valid], y[valid]) if valid.sum() > 1 else (np.nan, None)
                    except Exception:
                        rho = np.nan
                    correlations[metric + "_vs_MSE_Val"] = rho
                correlation_results.append(correlations)
            pd.DataFrame(correlation_results).to_csv(os.path.join(output_dir, "spearman_correlations_vs_val_mse.csv"), index=False)
            print("Saved: spearman_correlations_vs_val_mse.csv")
        
        # Save all equations from all runs in one file
        if all_equations_list:
            all_equations_df = pd.concat(all_equations_list, ignore_index=True)
            combined_equations_filename = os.path.join(output_dir, "pysr_equations_all_runs.csv")
            all_equations_df.to_csv(combined_equations_filename, index=False)
            print(f"Saved: {combined_equations_filename} ({len(all_equations_list)} runs combined)")
        
        if use_validation:
            print("Saved results with validation.")
        else:
            print("Saved results without validation.")
