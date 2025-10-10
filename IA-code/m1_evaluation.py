import numpy as np
import math
import pandas as pd
import os
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score as _r2
from data_splitter import split_data, split_data_kfold
from model_trainer import get_models
from sklearn.neighbors import KernelDensity
from sklearn.linear_model import LinearRegression
import time
import matplotlib.pyplot as plt
import re
from collections import Counter
import jax.numpy as jnp
import jax
import sympy as sp
from scipy.stats import spearmanr
from interval import interval, inf, imath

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

    def mse(self, y_true, y_pred):
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        mse = np.mean((y_true - y_pred) ** 2)
        return float(mse)

    def rmse(self, y_true, y_pred):
        mse_val = self.mse(y_true, y_pred)
        return float(np.sqrt(mse_val))

    def r2(self, y_true, y_pred):        
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        return float(_r2(y_true, y_pred))

    def gaussian_likelihood(self, y_true, y_pred):
        """Calculate gaussian likelihood"""
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        
        resid = y_true - y_pred
        sigma = float(np.std(resid))
        
        # Edge case: perfect fit or constant prediction
        if sigma <= 0:
            sigma = 1e-8
        
        n = len(y_true)
        ll = (-(n / 2) * jnp.log(2 * jnp.pi * sigma ** 2)) - ((1 / (2 * sigma ** 2)) * jnp.sum((y_true - y_pred) ** 2))
        
        return float(ll), sigma

    def calculate_sigma_err(self, y_true, y_pred):
        """Calculate standard deviation of residuals"""
        return np.std(y_true - y_pred)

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

    def calculate_bic(self, log_likelihood, k, n):
        """Calculate BIC"""
        return (-2 * log_likelihood) + (jnp.log(n) * k)

    def fisher_information_matrix(self, log_likelihood_func, params):
        """Compute Fisher Information Matrix"""
        hessian = jax.hessian(log_likelihood_func)(params)
        return -hessian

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

    def calculate_mdl(self, log_likelihood, fisher_info_matrix, params, equation):
        """Calculate MDL"""
        k = len(params)
        _, u = self.count_distinct_symbols(equation)
        w, _ = self.count_total_symbols(equation)
        mdl = -log_likelihood + (w * np.log(u)) - ((k / 2) * np.log(3)) + np.sum(
            [0.5 * np.log(fisher_info_matrix[i, i]) + np.log(np.abs(params[i])) for i in range(k)])
        return mdl

    def ensure_column_lengths_consistent(self, results):
        """Validate that all result columns have consistent lengths (for DataFrame creation)"""
        lengths = {key: len(values) for key, values in results.items()}
        unique_lengths = set(lengths.values())
        if len(unique_lengths) > 1:
            raise ValueError(f"Inconsistent column lengths detected: {lengths}. All columns must have the same length.")

    def compute_extrapolation_divergence(self, yhat_int, yhat_ext):
        """
        Calculate extrapolation divergence ratio.
        
        Returns the ratio of prediction range in extrapolation region
        to prediction range in interpolation region.
        """
        yhat_int = np.asarray(yhat_int)
        yhat_ext = np.asarray(yhat_ext)
        
        range_interp = np.max(yhat_int) - np.min(yhat_int)
        range_extrap = np.max(yhat_ext) - np.min(yhat_ext)
        
        if range_interp == 0:
            return 0.0
        
        return float(range_extrap / range_interp)

    def compute_prediction_variance_mc(self, expr, X, perturb_percent=0.03):
        """Compute prediction variance via Multiple Constants Perturbation"""
        expr = expr.replace(lambda x: isinstance(x, float), lambda x: sp.Float(x))
        constants = sorted(expr.atoms(sp.Float), key=lambda x: float(x))
        if not constants:
            return 0.0
        symbols = sorted(expr.free_symbols, key=lambda s: str(s))
        symbol_names = [str(s) for s in symbols]
        symbol_indices = [int(name[1:]) - 1 for name in symbol_names]
        X_sub = X[:, symbol_indices]
        expr_up = expr
        expr_down = expr
        for const in constants:
            const_up = sp.Float(float(const) * (1 + perturb_percent))
            const_down = sp.Float(float(const) * (1 - perturb_percent))
            expr_up = expr_up.subs(const, const_up)
            expr_down = expr_down.subs(const, const_down)
        predictions = []
        for e in [expr_up, expr_down]:
            try:
                f = sp.lambdify(symbols, e, modules='numpy')
                y_pred = f(*X_sub.T)
                predictions.append(y_pred)
            except Exception:
                pass
        if len(predictions) < 2:
            return 0.0
        pred_matrix = np.vstack(predictions)
        variance = np.mean(np.var(pred_matrix, axis=0))
        return variance

    def compute_prediction_variance_sc(self, expr, X, perturb_percent=0.03):
        """Compute prediction variance via Single Constant Perturbation"""
        expr = expr.replace(lambda x: isinstance(x, float), lambda x: sp.Float(x))
        constants = sorted(expr.atoms(sp.Float), key=lambda x: float(x))
        if not constants:
            return 0.0
        symbols = sorted(expr.free_symbols, key=lambda s: str(s))
        symbol_names = [str(s) for s in symbols]
        symbol_indices = [int(name[1:]) - 1 for name in symbol_names]
        X_sub = X[:, symbol_indices]
        perturbed_exprs = []
        for const in constants:
            const_up = sp.Float(float(const) * (1 + perturb_percent))
            const_down = sp.Float(float(const) * (1 - perturb_percent))
            perturbed_exprs.extend([expr.subs(const, const_up), expr.subs(const, const_down)])
        predictions = []
        for e in perturbed_exprs:
            try:
                f = sp.lambdify(symbols, e, modules='numpy')
                y_pred = f(*X_sub.T)
                predictions.append(y_pred)
            except Exception:
                pass
        if len(predictions) < 2:
            return 0.0
        pred_matrix = np.vstack(predictions)
        variance = np.mean(np.var(pred_matrix, axis=0))
        return variance

    def compute_prediction_variance_interval(self, expr, X, param_uncertainty=0.03):
        """
        Compute prediction variance using intervals for constants only.
        Variables use actual data point values.
        """
        try:
            # find the expression that replace the float with the SymPy Float
            expr = expr.replace(lambda x: isinstance(x, float), lambda x: sp.Float(x))
            constants = sorted(expr.atoms(sp.Float), key=lambda x: float(x))
            if not constants:
                return 0.0
                
            # find the symbols that are not in the constants
            symbols = sorted(expr.free_symbols, key=lambda s: str(s))
            symbol_names = [str(s) for s in symbols]
            symbol_indices = [int(name[1:]) - 1 for name in symbol_names]
            X_sub = X[:, symbol_indices]  # find the data points that are used to substitute the symbols
            
            # find the interval expression that replace the constants with the interval
            interval_expr = expr
            for const in constants:
                const_val = float(const)
                interval_lower = sp.Float(const_val * (1 - param_uncertainty))
                interval_upper = sp.Float(const_val * (1 + param_uncertainty))
                interval_expr = interval_expr.subs(const, (interval_lower, interval_upper))
            
            prediction_intervals = []
            # find the data points that are used to substitute the symbols
            for x in X_sub:
                try:
                    substituted_expr = interval_expr
                    for i, sym in enumerate(symbols):
                        substituted_expr = substituted_expr.subs(sym, x[i])
                    
                    # find the lower and upper bounds that are used to calculate the interval width
                    if hasattr(substituted_expr, '__iter__') and len(substituted_expr) == 2:
                        lower_bound, upper_bound = substituted_expr
                        interval_width = float(upper_bound - lower_bound)
                    else:
                        expr_lower = expr
                        expr_upper = expr
                        for const in constants:
                            const_val = float(const)
                            expr_lower = expr_lower.subs(const, sp.Float(const_val * (1 - param_uncertainty)))
                            expr_upper = expr_upper.subs(const, sp.Float(const_val * (1 + param_uncertainty)))
                        
                        for i, sym in enumerate(symbols):
                            expr_lower = expr_lower.subs(sym, x[i])
                            expr_upper = expr_upper.subs(sym, x[i])
                        
                        lower_val = float(expr_lower.evalf())
                        upper_val = float(expr_upper.evalf())
                        interval_width = abs(upper_val - lower_val)
                    
                    prediction_intervals.append(interval_width)
                    
                except Exception:
                    prediction_intervals.append(0.0)
            
            return float(np.mean(prediction_intervals)) if prediction_intervals else 0.0
            
        except Exception:
            return 0.0

    def evaluate_with_interval_arithmetic(self, expr, X, extrap_percent=0.0, const_uncertainty=0.03):
        """
        Evaluate expression using interval arithmetic for both constants and variables.
        
        Detects potential issues like division by zero, sqrt of negative numbers,
        and other NaN/Inf cases that might not appear in training data.
        """
        try:
            expr = expr.replace(lambda x: isinstance(x, float), lambda x: sp.Float(x))
            
            symbols = sorted(expr.free_symbols, key=lambda s: str(s))
            constants = sorted(expr.atoms(sp.Float), key=lambda x: float(x))
            
            symbol_names = [str(s) for s in symbols]
            symbol_indices = [int(name[1:]) - 1 for name in symbol_names]
            
            var_intervals = {}
            for i, sym in enumerate(symbols):  # find the symbols
                col_idx = symbol_indices[i]
                x_min = float(np.min(X[:, col_idx]))
                x_max = float(np.max(X[:, col_idx]))
                
                if extrap_percent > 0:  # find the extrapolation percentage
                    range_val = x_max - x_min
                    x_min -= range_val * extrap_percent
                    x_max += range_val * extrap_percent
                
                var_intervals[sym] = interval[x_min, x_max]  # find the interval
            
            const_intervals = {}
            for const in constants:
                const_val = float(const)
                if const_val == 0:
                    const_intervals[const] = interval[0]
                else:
                    c_low = const_val * (1 - const_uncertainty)
                    c_high = const_val * (1 + const_uncertainty)
                    const_intervals[const] = interval[c_low, c_high]
            
            const_substitutions = {}
            for const in constants:
                const_substitutions[const] = float(const)
            
            expr_for_eval = expr
            
            if symbols:
                # find the function that is used to substitute the symbols
                f = sp.lambdify(symbols, expr_for_eval, modules=['numpy'])
                interval_args = [var_intervals[sym] for sym in symbols]
                result = self._evaluate_interval_expression(expr, var_intervals, const_intervals)
            else:
                result = self._evaluate_interval_expression(expr, {}, const_intervals)
            
            # find the empty interval that is used to calculate the interval width
            if result is None or len(result) == 0:
                return {
                    'is_valid': False,
                    'result_interval': None,
                    'has_zero': False,
                    'width': float('inf'),
                    'error_type': 'empty_interval'
                }
            
            has_inf = False
            for component in result:
                if np.isinf(component.inf) or np.isinf(component.sup):
                    has_inf = True
                    break
            
            if has_inf:  # find the infinity that is used to calculate the interval width
                return {
                    'is_valid': False,
                    'result_interval': result,
                    'has_zero': 0 in result,
                    'width': float('inf'),
                    'error_type': 'division_by_zero_or_overflow'
                }
            
            if len(result) > 0:  # find the minimum and maximum values
                min_val = min(component.inf for component in result)
                max_val = max(component.sup for component in result)
                width = max_val - min_val
            else:
                width = 0.0
            
            return {
                'is_valid': True,
                'result_interval': result,
                'has_zero': 0 in result,
                'width': float(width),
                'error_type': None
            }
            
        except Exception as e:
            # Catch any errors during interval evaluation
            error_type = 'unknown' # find the error type
            if 'zero' in str(e).lower():
                error_type = 'division_by_zero' # find the error type
            elif 'sqrt' in str(e).lower() or 'negative' in str(e).lower():
                error_type = 'sqrt_negative' # find the error type
            
            return {
                'is_valid': False,
                'result_interval': None,
                'has_zero': False,
                'width': float('inf'),
                'error_type': error_type
            }
    
    def _evaluate_interval_expression(self, expr, var_intervals, const_intervals):
        """
        Helper function to evaluate a SymPy expression with interval arithmetic.
        expr: SymPy expression
        var_intervals: dict mapping SymPy symbols to interval objects
        const_intervals: dict mapping SymPy Float constants to interval objects
        """
        # Create substitution dictionary for all intervals
        substitutions = {}
        substitutions.update(var_intervals)
        substitutions.update(const_intervals)
        
        result = self._interval_eval_recursive(expr, substitutions)
        return result
    
    def _interval_eval_recursive(self, expr, substitutions):
        """Recursively evaluate a SymPy expression with interval arithmetic."""
        if expr in substitutions:
            return substitutions[expr]
        
        if isinstance(expr, sp.Float):
            return interval[float(expr)]
        
        if isinstance(expr, (int, float)):
            return interval[float(expr)]
        
        if isinstance(expr, sp.Integer):
            return interval[float(expr)]
        
        if isinstance(expr, sp.Rational):
            return interval[float(expr)]
        
        if isinstance(expr, sp.Add):
            result = interval[0]
            for arg in expr.args:
                result = result + self._interval_eval_recursive(arg, substitutions)
            return result
        
        if isinstance(expr, sp.Mul):
            result = interval[1]
            for arg in expr.args:
                result = result * self._interval_eval_recursive(arg, substitutions)
            return result
        
        if isinstance(expr, sp.Pow):
            base = self._interval_eval_recursive(expr.args[0], substitutions)
            exponent = expr.args[1]
            
            if isinstance(exponent, (sp.Integer, int)):
                exp_val = int(exponent)
                return base ** exp_val
            elif isinstance(exponent, (sp.Float, float)):
                exp_val = float(exponent)
                if exp_val == 0.5:
                    return self._interval_sqrt(base)
                else:
                    try:
                        return self._interval_power(base, exp_val)
                    except:
                        return interval[-inf, inf]
            else:
                exp_interval = self._interval_eval_recursive(exponent, substitutions)
                return interval[-inf, inf]
        
        if isinstance(expr, sp.sqrt):
            arg = self._interval_eval_recursive(expr.args[0], substitutions)
            return self._interval_sqrt(arg)
        
        if isinstance(expr, sp.exp):
            arg = self._interval_eval_recursive(expr.args[0], substitutions)
            return self._interval_exp(arg)
        
        if isinstance(expr, sp.log):
            arg = self._interval_eval_recursive(expr.args[0], substitutions)
            return self._interval_log(arg)
        
        if isinstance(expr, sp.sin):
            arg = self._interval_eval_recursive(expr.args[0], substitutions)
            return self._interval_sin(arg)
        
        if isinstance(expr, sp.cos):
            arg = self._interval_eval_recursive(expr.args[0], substitutions)
            return self._interval_cos(arg)
        
        return interval[-inf, inf]
    
    def _interval_sqrt(self, x):
        """Compute sqrt of interval, checking for negative values."""
        has_negative = any(component.inf < 0 for component in x)
        if has_negative:
            raise ValueError("Square root of negative number in interval")
        
        result_components = []
        for component in x:
            low = max(0, component.inf)
            high = component.sup
            if high >= 0:
                result_components.append((np.sqrt(low), np.sqrt(high)))
        
        if result_components:
            return interval(*result_components)
        return interval()
    
    def _interval_exp(self, x):
        """Compute exp of interval."""
        result_components = []
        for component in x:
            result_components.append((np.exp(component.inf), np.exp(component.sup)))
        return interval(*result_components)
    
    def _interval_log(self, x):
        """Compute log of interval, checking for non-positive values."""
        has_nonpositive = any(component.inf <= 0 for component in x)
        if has_nonpositive:
            raise ValueError("Log of non-positive number in interval")
        
        result_components = []
        for component in x:
            if component.inf > 0:
                result_components.append((np.log(component.inf), np.log(component.sup)))
        
        if result_components:
            return interval(*result_components)
        return interval()
    
    def _interval_sin(self, x):
        """Safe approximation: sin is in [-1, 1]."""
        return interval[-1, 1]
    
    def _interval_cos(self, x):
        """Safe approximation: cos is in [-1, 1]."""
        return interval[-1, 1]
    
    def _interval_power(self, base, exponent):
        """Compute base^exponent for interval."""
        result_components = []
        for component in base:
            low = component.inf
            high = component.sup
            
            if exponent > 0:
                if low >= 0:
                    result_components.append((low ** exponent, high ** exponent))
                elif high <= 0:
                    if exponent == int(exponent) and int(exponent) % 2 == 1:
                        result_components.append((low ** exponent, high ** exponent))
                    else:
                        raise ValueError("Power of negative number")
                else:
                    if exponent == int(exponent) and int(exponent) % 2 == 0:
                        result_components.append((0, max(abs(low), abs(high)) ** exponent))
                    else:
                        result_components.append((low ** exponent, high ** exponent))
            else:
                if 0 in interval[low, high]:
                    return interval[-inf, inf]
                if low > 0:
                    result_components.append((high ** exponent, low ** exponent))
                else:
                    return interval[-inf, inf]
        
        if result_components:
            return interval(*result_components)
        return interval()

    def evaluate_expression_interval_ratio(self, expr, X_train, X_extrapolation, param_uncertainty=0.03):
        """
        Evaluate interval uncertainty ratio between extrapolation and interpolation.
        param_uncertainty: Parameter uncertainty percentage
        Interval ratio (higher = more sensitive to extrapolation)
        """
        try:
            train_uncertainty = self.compute_prediction_variance_interval(expr, X_train, param_uncertainty)
            extrap_uncertainty = self.compute_prediction_variance_interval(expr, X_extrapolation, param_uncertainty)
            
            if train_uncertainty > 0:
                interval_ratio = extrap_uncertainty / train_uncertainty
            else:
                interval_ratio = extrap_uncertainty if extrap_uncertainty > 0 else 0.0
                
            return float(interval_ratio)
            
        except Exception:
            return float('inf')

    def calculate_hybrid_score(self, base_metric, extrap_div, sens_interp, sens_extrap, lambda1=0.5, lambda2=0.5, lambda3=0.5, interval_uncertainty=None, lambda4=0.3):
        """
        Calculate hybrid score combining base metric with extrapolation measures.
        base_metric: The base metric value (AIC, BIC, MDL, PSM, or MSE)
        extrap_div: Extrapolation diversity measure
        sens_interp: Sensitivity for interpolation
        sens_extrap: Sensitivity for extrapolation
        lambda1, lambda2, lambda3: Weighting parameters
        interval_uncertainty: Interval uncertainty (optional)
        lambda4: Weight for interval uncertainty (default 0.3)
        
        Returns:
            Hybrid score value
        """
        score = base_metric + lambda1 * extrap_div + lambda2 * sens_interp + lambda3 * sens_extrap
        
        if interval_uncertainty is not None:
            score += lambda4 * interval_uncertainty
            
        return score
    
    def get_weight_combinations(self):
        """Generate weight combinations for lambda parameters (excluding 0.0)."""
        weights = [0.1, 0.3, 0.5, 0.7, 1.0]
        
        combinations = []
        for w1 in weights:
            for w2 in weights:
                for w3 in weights:
                    combinations.append((w1, w2, w3))
        
        special_combinations = [
            (0.5, 0.5, 0.5),
            (1.0, 1.0, 1.0),
            (0.2, 0.4, 0.8),
            (0.8, 0.4, 0.2),
            (1.0, 0.5, 0.5),
            (0.5, 1.0, 0.5),
            (0.5, 0.5, 1.0),
            (0.3, 0.7, 0.7),
            (0.7, 0.3, 0.7),
            (0.7, 0.7, 0.3),
        ]
        
        all_combinations = list(set(combinations + special_combinations))
        return sorted(all_combinations)
    
    def calculate_all_hybrid_scores(self, base_metric, extrap_div, sens_interp, sens_extrap):
        """Calculate hybrid scores for all weight combinations."""
        weight_combinations = self.get_weight_combinations()
        results = {}
        
        for lambda1, lambda2, lambda3 in weight_combinations:
            score = self.calculate_hybrid_score(base_metric, extrap_div, sens_interp, sens_extrap, lambda1, lambda2, lambda3)
            results[(lambda1, lambda2, lambda3)] = score
        
        return results

    def calculate_hybrid_scores_with_interval(self, base_metric, extrap_div, sens_interp, sens_extrap, 
                                            interval_uncertainty, interval_ratio):
        """Calculate hybrid scores with interval uncertainty for all weight combinations."""
        weight_combinations = self.get_weight_combinations()
        results = {}
        
        for lambda1, lambda2, lambda3 in weight_combinations:
            lambda4 = 0.3
            
            score = self.calculate_hybrid_score(
                base_metric, extrap_div, sens_interp, sens_extrap, 
                lambda1, lambda2, lambda3, interval_uncertainty, lambda4
            )
            
            results[(lambda1, lambda2, lambda3, lambda4)] = score
        
        return results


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


def evaluate_models(bandwidths, feature_names, output_dir, num_runs=2, use_cv=True, n_splits=3):
    gp_results = []
    model_selection_criteria = []
    hybrid_scores_sc = []
    hybrid_scores_mc = []
    hybrid_scores_interval = []
    
    weight_combination_results = {}
    yhat_gpe_values = []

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
        if use_cv:
            # CV mode
            any_fold = False
            for (fold_idx,
                 X_train, y_train,
                 X_val, y_val,
                 X_test_interpolation, y_test_interpolation,
                 X_test_extrapolation, y_test_extrapolation) in split_data_kfold(
                    bandwidth, feature_names, output_dir, n_splits=n_splits
            ):  # find the data split
                any_fold = True
                num_features = X_train.shape[1]
                models = get_models()
                evaluator = ModelEvaluator()

                for run in range(num_runs):
                    start_time = time.time()
                    print(f"Run {run + 1}/{num_runs} - BW: {bandwidth:.3f} - Fold: {fold_idx}/{n_splits}")

                    # per-run, per-fold synthetic stores
                    X_synth_values, y_synth_values = {}, {}

                    for model_name, model in models.items():   # find the model
                        model.set_params(random_state=run)
                        fit = model.fit(X_train, y_train)
                        fit_values.append(fit)

                        # predictions
                        yhat_train = model.predict(X_train)
                        yhat_val = model.predict(X_val)
                        yhat_test_int = model.predict(X_test_interpolation)
                        yhat_test_ext = (model.predict(X_test_extrapolation)
                                    if X_test_extrapolation is not None and X_test_extrapolation.shape[0] > 0
                                    else np.array([]))

                        # distances & residuals
                        centroid = np.mean(X_train, axis=0)  # find the centroid
                        dist_train = np.linalg.norm(X_train - centroid, axis=1)
                        dist_val = np.linalg.norm(X_val - centroid, axis=1)
                        dist_test_int = np.linalg.norm(X_test_interpolation - centroid, axis=1)
                        dist_ext = (np.linalg.norm(X_test_extrapolation - centroid, axis=1)
                                    if X_test_extrapolation is not None and X_test_extrapolation.shape[0] > 0
                                    else np.array([]))

                        res_train = y_train.flatten() - yhat_train
                        res_val = y_val.flatten() - yhat_val
                        res_test_int = y_test_interpolation.flatten() - yhat_test_int
                        res_ext = ((y_test_extrapolation.flatten() - yhat_test_ext)
                                   if X_test_extrapolation is not None and X_test_extrapolation.shape[0] > 0
                                   else np.array([]))

                        all_distances = np.concatenate([dist_train, dist_val, dist_test_int, dist_ext])
                        all_residuals = np.concatenate([np.abs(res_train), np.abs(res_val), np.abs(res_test_int), np.abs(res_ext)])

                        if np.any(np.isnan(all_residuals)) or np.any(np.isnan(all_distances)):
                            print("Found NaNs in inputs to LinearRegression; skipping this model/run")
                            continue

                        reg = LinearRegression().fit(all_distances.reshape(-1, 1), all_residuals)
                        line_x = np.linspace(all_distances.min(), all_distances.max(), 1000)
                        line_y = reg.predict(line_x.reshape(-1, 1))

                        plt.figure(figsize=(10, 8))
                        plt.scatter(dist_train, np.abs(res_train), alpha=0.5, label='Train Residuals', color='red', edgecolors='none')
                        plt.scatter(dist_val, np.abs(res_val), alpha=0.5, label='Val Residuals', color='blue', edgecolors='none')
                        plt.scatter(dist_test_int, np.abs(res_test_int), alpha=0.5, label='Test Interp Residuals', color='orange', edgecolors='none')
                        if dist_ext.size > 0:
                            plt.scatter(dist_ext, np.abs(res_ext), alpha=0.5, label='Extrap Residuals', color='green', edgecolors='none')
                        plt.plot(line_x, line_y, color='black', label='Fit Line')
                        plt.xlabel('Distance from Centroid', fontsize=16)
                        plt.ylabel('Absolute Residuals', fontsize=16)
                        plt.title(f'Residuals vs. Distance | {model_name} | Run {run + 1} | Fold {fold_idx}', fontsize=18)
                        plt.legend(fontsize=12)
                        plt.grid(True)
                        plt.tight_layout()
                        plt.savefig(os.path.join(output_dir, f"Residuals_vs_Distance_{model_name}_Run{run + 1}_Fold{fold_idx}.pdf"))  # save the figure
                        plt.savefig(os.path.join(output_dir, f"Residuals_vs_Distance_{model_name}_Run{run + 1}_Fold{fold_idx}.png"))  # save the figure
                        plt.close()

                        # synthetic generation from low-density training area
                        kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(X_train)
                        log_scores = kde.score_samples(X_train)
                        num_required = max(10, int(0.1 * len(X_train)))
                        lowest_density_indices = np.argsort(log_scores)[:num_required]
                        X_outside_kde = X_train[lowest_density_indices]

                        X_synth, y_synth = [], []
                        if X_outside_kde.shape[0] > 0:
                            num_generated = 0
                            # while num_generated < 20% of original dataset
                            num_synthetic_samples = max(10, int(0.2 * len(X_train)))  # 20% of original dataset
                            while num_generated < num_synthetic_samples:
                                s = X_outside_kde[num_generated % X_outside_kde.shape[0]] + np.random.normal(0, std_epsilon, size=num_features)
                                X_synth.append(s)
                                y_synth.append(model.predict(s.reshape(1, -1))[0])
                                num_generated += 1

                            X_synth_values[model_name] = np.array(X_synth)
                            y_synth_values[model_name] = np.array(y_synth)

                            save_synthetic_data(
                                X_synth_values[model_name], y_synth_values[model_name], feature_names,
                                f"X_synth_{model_name.lower()}_run{run + 1}_fold{fold_idx}.csv", output_dir
                            )

                    # PySR metrics per equation (with VAL/EXT)
                    if "PySR" in models:
                        gp_model = models["PySR"]
                        yhat_gpe = None
                        min_rmse = float("inf")
                        prev_mse, prev_complexity = None, None
                        prev_mse_val, prev_complexity_val = None, None
                        prev_mse_train_ext, prev_complexity_train_ext = None, None

                        for j in range(gp_model.equations_.shape[0]):
                            equations_df = gp_model.equations_
                            equation = gp_model.sympy(j)
                            complexity = equations_df.iloc[j, 0]
                            # constants count (k)
                            _, k = evaluator.count_constants(equation)
                            w, _ = evaluator.count_total_symbols(equation)
                            _, u = evaluator.count_distinct_symbols(equation)

                            # predictions
                            yhat_train_pysr = np.asarray(gp_model.predict(X_train, index=j), dtype=float)
                            yhat_val_pysr = np.asarray(gp_model.predict(X_val, index=j), dtype=float)
                            yhat_test_int_pysr = np.asarray(gp_model.predict(X_test_interpolation, index=j), dtype=float)
                            yhat_test_ext_pysr = (np.asarray(gp_model.predict(X_test_extrapolation, index=j), dtype=float)
                                             if X_test_extrapolation is not None and X_test_extrapolation.shape[0] > 0
                                             else np.array([]))
                            # synthetic for PySR
                            if "PySR" not in X_synth_values or X_synth_values["PySR"] is None or X_synth_values["PySR"].size == 0:
                                if len(X_synth_values) > 0:
                                    first_model = next(iter(X_synth_values))
                                    X_synth = X_synth_values[first_model]
                                    y_synth = y_synth_values[first_model]
                                else:
                                    X_synth = np.zeros((1, len(feature_names)))
                                    y_synth = np.zeros((1,))
                            else:
                                X_synth = X_synth_values["PySR"]
                                y_synth = y_synth_values["PySR"]
                            yhat_train_ext_pysr = np.asarray(gp_model.predict(X_synth, index=j), dtype=float)

                            # Check for NaN/Inf in predictions (detects invalid expressions like log(x-1) when x<=1)
                            n_train_invalid = np.sum(~np.isfinite(yhat_train_pysr))
                            n_val_invalid = np.sum(~np.isfinite(yhat_val_pysr))
                            n_test_int_invalid = np.sum(~np.isfinite(yhat_test_int_pysr))
                            n_test_ext_invalid = np.sum(~np.isfinite(yhat_test_ext_pysr)) if len(yhat_test_ext_pysr) > 0 else 0
                            
                            if n_train_invalid > 0 or n_val_invalid > 0 or n_test_int_invalid > 0:
                                print(f"  Equation {j} has NaN/Inf predictions!")
                                print(f"    Train: {n_train_invalid}/{len(yhat_train_pysr)}, Val: {n_val_invalid}/{len(yhat_val_pysr)}, "
                                      f"Test_Int: {n_test_int_invalid}/{len(yhat_test_int_pysr)}, Test_Ext: {n_test_ext_invalid}/{len(yhat_test_ext_pysr)}")

                            # Align lengths for ext metrics by generating missing predictions
                            y_len = len(y_test_extrapolation) if y_test_extrapolation is not None else 0
                            yhat_len = len(yhat_test_ext_pysr)
                            
                            if y_len > 0 and yhat_len > 0 and y_len != yhat_len:
                                print(f"  Length mismatch in extrapolation data for equation {j}!")
                                print(f"    y_test_extrapolation: {y_len}, yhat_test_ext_pysr: {yhat_len}")
                                
                                if yhat_len < y_len and X_test_extrapolation is not None:
                                    # Predictions are might be shorter, so we generate missing predictions
                                    print(f"    Generating {y_len - yhat_len} missing predictions...")
                                    try:
                                        # Predict on all X_test_extrapolation samples to ensure complete coverage
                                        yhat_test_ext_pysr = np.asarray(gp_model.predict(X_test_extrapolation, index=j), dtype=float)
                                        print(f"    Regenerated predictions: {len(yhat_test_ext_pysr)} samples")
                                    except Exception as e:
                                        print(f"    Failed to generate missing predictions: {e}")
                                        # Fall back to using available data only if the generation fails
                                        y_len = min(y_len, yhat_len)
                                elif y_len < yhat_len:
                                    # True values are shorter, this indicates a data issue
                                    print(f"    More predictions than true values, possible data split issue")
                            
                            # Use the aligned data (or original if no mismatch)
                            y_ext_trim = y_test_extrapolation
                            yhat_test_ext_trim = yhat_test_ext_pysr
                            
                            # Final length check after alignment attempt, to ensure the lengths are consistent
                            final_min_length = min(len(y_ext_trim) if y_ext_trim is not None else 0,
                                                   len(yhat_test_ext_trim))

                            # Calculate metrics
                            mse_train = evaluator.mse(y_train, yhat_train_pysr)
                            mse_val = evaluator.mse(y_val, yhat_val_pysr)
                            mse_test_int = evaluator.mse(y_test_interpolation, yhat_test_int_pysr)
                            mse_test_ext = evaluator.mse(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                            mse_train_ext = evaluator.mse(y_synth, yhat_train_ext_pysr)

                            loglike_train, sigma_train = evaluator.gaussian_likelihood(y_train, yhat_train_pysr)
                            loglike_val, sigma_val = evaluator.gaussian_likelihood(y_val, yhat_val_pysr)
                            loglike_train_ext, sigma_train_ext = evaluator.gaussian_likelihood(y_synth, yhat_train_ext_pysr)

                            aic_train = evaluator.calculate_aic(loglike_train, k)
                            aic_val = evaluator.calculate_aic(loglike_val, k)
                            aic_train_ext = evaluator.calculate_aic(loglike_train_ext, k)
                            bic_train = evaluator.calculate_bic(loglike_train, k, len(y_train))
                            bic_val = evaluator.calculate_bic(loglike_val, k, len(y_val))
                            bic_train_ext = evaluator.calculate_bic(loglike_train_ext, k, len(y_synth))
                            fim = evaluator.fisher_information_matrix(
                                lambda p: evaluator.gaussian_likelihood_with_sigma(y_train, yhat_train_pysr, p[0]),
                                jnp.array([sigma_train], dtype=jnp.float32))
                            mdl_train = evaluator.calculate_mdl(loglike_train, fim, [sigma_train], equation)
                            fim_val = evaluator.fisher_information_matrix(
                                lambda p: evaluator.gaussian_likelihood_with_sigma(y_val, yhat_val_pysr, p[0]),
                                jnp.array([sigma_val], dtype=jnp.float32))
                            mdl_val = evaluator.calculate_mdl(loglike_val, fim_val, [sigma_val], equation)
                            fim_train_ext = evaluator.fisher_information_matrix(
                                lambda p: evaluator.gaussian_likelihood_with_sigma(y_synth, yhat_train_ext_pysr, p[0]),
                                jnp.array([sigma_train_ext], dtype=jnp.float32))
                            mdl_train_ext = evaluator.calculate_mdl(loglike_train_ext, fim_train_ext, [sigma_train_ext], equation)

                            # PSM (PySR Score Metric)
                            pysr_score = np.nan
                            pysr_score_val = np.nan
                            pysr_score_train_ext = np.nan
                            
                            if j == 0 or prev_mse is None or prev_complexity is None:
                                pysr_score = -np.log(mse_train) if mse_train > 0 else np.nan
                                pysr_score_val = -np.log(mse_val) if mse_val > 0 else np.nan
                                pysr_score_train_ext = -np.log(mse_train_ext) if mse_train_ext > 0 else np.nan
                            else:
                                if complexity != prev_complexity and prev_mse > 0:
                                    ratio = mse_train / prev_mse
                                    complexity_diff = complexity - prev_complexity
                                    if ratio > 0 and complexity_diff > 0:
                                        pysr_score = -np.log(ratio / complexity_diff)
                                    else:
                                        pysr_score = np.nan
                                else:
                                    pysr_score = np.nan
                                
                                if complexity != prev_complexity_val and prev_mse_val > 0:
                                    ratio_val = mse_val / prev_mse_val
                                    complexity_diff_val = complexity - prev_complexity_val
                                    if ratio_val > 0 and complexity_diff_val > 0:
                                        pysr_score_val = -np.log(ratio_val / complexity_diff_val)
                                    else:
                                        pysr_score_val = np.nan
                                else:
                                    pysr_score_val = np.nan
                                
                                if complexity != prev_complexity_train_ext and prev_mse_train_ext > 0:
                                    ratio_train_ext = mse_train_ext / prev_mse_train_ext
                                    complexity_diff_train_ext = complexity - prev_complexity_train_ext
                                    if ratio_train_ext > 0 and complexity_diff_train_ext > 0:
                                        pysr_score_train_ext = -np.log(ratio_train_ext / complexity_diff_train_ext)
                                    else:
                                        pysr_score_train_ext = np.nan
                                else:
                                    pysr_score_train_ext = np.nan
                            prev_mse, prev_complexity = mse_train, complexity
                            prev_mse_val, prev_complexity_val = mse_val, complexity
                            prev_mse_train_ext, prev_complexity_train_ext = mse_train_ext, complexity

                            r2_train = evaluator.r2(y_train, yhat_train_pysr)
                            r2_val = evaluator.r2(y_val, yhat_val_pysr)
                            r2_test_int = evaluator.r2(y_test_interpolation, yhat_test_int_pysr)
                            r2_test_ext = evaluator.r2(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                            r2_train_ext = evaluator.r2(y_synth, yhat_train_ext_pysr)

                            rmse_train = evaluator.rmse(y_train, yhat_train_pysr)
                            rmse_val = evaluator.rmse(y_val, yhat_val_pysr)
                            rmse_test_int = evaluator.rmse(y_test_interpolation, yhat_test_int_pysr)
                            rmse_test_ext = evaluator.rmse(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                            rmse_train_ext = evaluator.rmse(y_synth, yhat_train_ext_pysr)
                            
                            gp_results.append([run + 1, fold_idx, j, r2_train, r2_val, r2_test_int, r2_test_ext, r2_train_ext, rmse_train, rmse_val, rmse_test_int, rmse_test_ext, rmse_train_ext])

                            model_selection_criteria.append([
                                run + 1, fold_idx, j, complexity, k, w, u,
                                mse_train, mse_val, mse_test_int, mse_train_ext, mse_test_ext,
                                sigma_train, sigma_val, sigma_train_ext, float(loglike_train), float(loglike_val), float(loglike_train_ext), aic_train, aic_val, aic_train_ext,
                                bic_train, bic_val, bic_train_ext, mdl_train, mdl_val, mdl_train_ext, pysr_score, pysr_score_val, pysr_score_train_ext
                            ])

                            if not np.isnan(rmse_train) and rmse_train < min_rmse:
                                min_rmse = rmse_train
                                yhat_gpe = yhat_train_ext_pysr

                            # hybrid / sensitivity
                            extrap_div = evaluator.compute_extrapolation_divergence(yhat_train_pysr, yhat_train_ext_pysr)
                            sens_interp_sc = evaluator.compute_prediction_variance_sc(equation, X_train)
                            sens_extrap_sc = evaluator.compute_prediction_variance_sc(equation, X_synth)
                            sens_interp_mc = evaluator.compute_prediction_variance_mc(equation, X_train)
                            sens_extrap_mc = evaluator.compute_prediction_variance_mc(equation, X_synth)
                            
                            # Constants-only interval methods
                            interval_uncertainty_interp = evaluator.compute_prediction_variance_interval(equation, X_train)
                            interval_uncertainty_extrap = evaluator.compute_prediction_variance_interval(equation, X_synth)
                            interval_ratio = evaluator.evaluate_expression_interval_ratio(equation, X_train, X_synth)

                            hybrid_scores_sc.append([
                                run + 1, fold_idx, j,
                                to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(mse_val, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_sc, sens_extrap_sc)),
                                to_float(sens_interp_sc), to_float(sens_extrap_sc), to_float(extrap_div)
                            ])
                            
                            # Hybrid scores with constants-only interval method
                            hybrid_scores_interval_data = [
                                run + 1, fold_idx, j,
                                to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_sc, sens_extrap_sc, 
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(mse_val, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_sc, sens_extrap_sc,
                                                                         interval_uncertainty=interval_uncertainty_interp)),
                                to_float(interval_uncertainty_interp), to_float(interval_uncertainty_extrap), 
                                to_float(interval_ratio), to_float(extrap_div)
                            ]
                            
                            # Append interval arithmetic results
                            hybrid_scores_interval.append(hybrid_scores_interval_data)
                            
                            # Calculate hybrid scores for different weight combinations (SC method)
                            weight_combinations = evaluator.get_weight_combinations()
                            for lambda1, lambda2, lambda3 in weight_combinations:
                                weight_key = f"sc_{lambda1}_{lambda2}_{lambda3}"
                                if weight_key not in weight_combination_results:
                                    weight_combination_results[weight_key] = []
                                
                                weight_combination_results[weight_key].append([
                                    run + 1, fold_idx, j,
                                    to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_val, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                    to_float(sens_interp_sc), to_float(sens_extrap_sc), to_float(extrap_div)
                                ])

                            hybrid_scores_mc.append([
                                run + 1, fold_idx, j,
                                to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(mse_val, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_mc, sens_extrap_mc)),
                                to_float(sens_interp_mc), to_float(sens_extrap_mc), to_float(extrap_div)
                            ])
                            
                            # Calculate hybrid scores for different weight combinations (MC method)
                            for lambda1, lambda2, lambda3 in weight_combinations:
                                weight_key = f"mc_{lambda1}_{lambda2}_{lambda3}"
                                if weight_key not in weight_combination_results:
                                    weight_combination_results[weight_key] = []
                                
                                weight_combination_results[weight_key].append([
                                    run + 1, fold_idx, j,
                                    to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_val, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                    to_float(sens_interp_mc), to_float(sens_extrap_mc), to_float(extrap_div)
                                ])

                        # save yhat_gpe for this run/fold
                        if yhat_gpe is not None:
                            yhat_gpe_df = pd.DataFrame(yhat_gpe, columns=["yhat_gpe"])
                            yhat_gpe_filename = os.path.join(output_dir, f"yhat_gpe_run_{run + 1}_fold_{fold_idx}.csv")
                            yhat_gpe_df.to_csv(yhat_gpe_filename, index=False)
                            print(f"Saved yhat_gpe values for Run {run + 1}, Fold {fold_idx} to {yhat_gpe_filename}")

                    end_time = time.time()
                    print("Fold runtime (s): ", end_time - start_time)

                # per-fold distribution plot (last run)
                plt.figure(figsize=(10, 6))
                plt.scatter(X_train[:, 0], X_train[:, 1], c='red', label="Train (fold)", alpha=0.7)
                plt.scatter(X_val[:, 0], X_val[:, 1], c='blue', label="Val (fold)", alpha=0.7)
                plt.scatter(X_test_interpolation[:, 0], X_test_interpolation[:, 1], c='orange', label="Test Interpolation", alpha=0.7)
                if X_test_extrapolation is not None and X_test_extrapolation.shape[0] > 0:
                    plt.scatter(X_test_extrapolation[:, 0], X_test_extrapolation[:, 1], c='green', label="Test Extrapolation", alpha=0.7)
                if X_synth is not None and X_synth.shape[0] > 0:
                    plt.scatter(X_synth[:, 0], X_synth[:, 1], c='purple', label="Synthetic", alpha=0.7)
                plt.xlabel(feature_names[0])
                plt.ylabel(feature_names[1])
                plt.title(f"Distribution | Fold {fold_idx}")
                plt.legend()
                plt.grid(True)
                plt.savefig(os.path.join(output_dir, f"plot_last_run_fold_{fold_idx}.png"))
                plt.savefig(os.path.join(output_dir, f"plot_last_run_fold_{fold_idx}.pdf"))
                plt.close()

            if not any_fold:
                print(f"No inside/outside split found for bandwidth={bandwidth:.2f}. Skipping.")

        else:
            # original MODE / non-CV
            data_split = split_data(bandwidth, feature_names, output_dir)
            if data_split is None:
                print(f"No split data for bandwidth={bandwidth:.2f}. Skipping.")
                continue

            (X_train, y_train,
             X_test_interpolation, y_test_interpolation,
             X_test_extrapolation, y_test_extrapolation) = data_split

            num_features = X_train.shape[1]
            models = get_models()
            evaluator = ModelEvaluator()

            for run in range(num_runs):
                start_time = time.time()
                print(f"Run {run + 1}/{num_runs} - Bandwidth: {bandwidth:.3f}")

                # per-run synthetic stores
                X_synth_values, y_synth_values = {}, {}

                for model_name, model in models.items():
                    model.set_params(random_state=run)
                    fit = model.fit(X_train, y_train)
                    fit_values.append(fit)

                    yhat_train = model.predict(X_train)
                    yhat_test_int = model.predict(X_test_interpolation)
                    yhat_test_ext = model.predict(X_test_extrapolation) if X_test_extrapolation.shape[0] > 0 else np.array([])

                    # distances & residuals
                    centroid = np.mean(X_train, axis=0)
                    train_distances = np.linalg.norm(X_train - centroid, axis=1)
                    test_interpolation_distances = np.linalg.norm(X_test_interpolation - centroid, axis=1)
                    test_extrapolation_distances = np.linalg.norm(X_test_extrapolation - centroid, axis=1) if X_test_extrapolation.shape[0] > 0 else np.array([])

                    y_train_residuals = y_train.flatten() - yhat_train
                    y_test_interpolation_residuals = y_test_interpolation.flatten() - yhat_test_int
                    y_test_extrapolation_residuals = y_test_extrapolation.flatten() - yhat_test_ext if X_test_extrapolation.shape[0] > 0 else np.array([])

                    all_distances = np.concatenate([train_distances, test_interpolation_distances, test_extrapolation_distances])
                    all_residuals = np.concatenate([np.abs(y_train_residuals), np.abs(y_test_interpolation_residuals), np.abs(y_test_extrapolation_residuals)])

                    if np.any(np.isnan(all_residuals)) or np.any(np.isnan(all_distances)):
                        print("Found NaNs in inputs to LinearRegression")
                        continue

                    reg = LinearRegression().fit(all_distances.reshape(-1, 1), all_residuals)
                    line_x = np.linspace(all_distances.min(), all_distances.max(), 1000)
                    line_y = reg.predict(line_x.reshape(-1, 1))

                    plt.figure(figsize=(10, 8))
                    plt.scatter(train_distances, np.abs(y_train_residuals), alpha=0.5, label='Train Residuals', color='red', edgecolors='none')
                    plt.scatter(test_interpolation_distances, np.abs(y_test_interpolation_residuals), alpha=0.5, label='Test Interpolation Residuals', color='blue', edgecolors='none')
                    if X_test_extrapolation.shape[0] > 0:
                        plt.scatter(test_extrapolation_distances, np.abs(y_test_extrapolation_residuals), alpha=0.5, label='Test Extrapolation Residuals', color='green', edgecolors='none')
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

                        save_synthetic_data(
                            X_synth_values[model_name], y_synth_values[model_name], feature_names,
                            f"X_synth_{model_name.lower()}_{run + 1}.csv", output_dir
                        )

                # PySR per-equation metrics (TRAIN/INTERP/EXTRAP)
                if "PySR" in models:
                    gp_model = models["PySR"]
                    yhat_gpe = None
                    min_rmse = float("inf")
                    prev_mse = None
                    prev_complexity = None
                    prev_mse_ext = None
                    prev_complexity_ext = None

                    for j in range(gp_model.equations_.shape[0]):
                        equations_df = gp_model.equations_
                        equation = gp_model.sympy(j)
                        complexity = equations_df.iloc[j, 0]
                        _, k = evaluator.count_constants(equation)
                        w = evaluator.count_total_symbols(equation)
                        _, u = evaluator.count_distinct_symbols(equation)

                        yhat_train_pysr = np.asarray(gp_model.predict(X_train, index=j), dtype=float)
                        yhat_test_int_pysr = np.asarray(gp_model.predict(X_test_interpolation, index=j), dtype=float)
                        yhat_test_ext_pysr = (np.asarray(gp_model.predict(X_test_extrapolation, index=j), dtype=float)
                                              if X_test_extrapolation.shape[0] > 0 else np.array([]))

                        # synthetic for PySR
                        if "PySR" not in X_synth_values or X_synth_values["PySR"] is None or X_synth_values["PySR"].size == 0:
                            if len(X_synth_values) > 0:
                                first_model = next(iter(X_synth_values))
                                X_synth = X_synth_values[first_model]
                                y_synth = y_synth_values[first_model]
                            else:
                                X_synth = np.zeros((1, len(feature_names)))
                                y_synth = np.zeros((1,))
                        else:
                            X_synth = X_synth_values["PySR"]
                            y_synth = y_synth_values["PySR"]

                        yhat_train_ext_pysr = np.asarray(gp_model.predict(X_synth, index=j), dtype=float)

                        # Check for NaN/Inf in predictions (detects invalid expressions like log(x-1) when x<=1)
                        n_train_invalid = np.sum(~np.isfinite(yhat_train_pysr))
                        n_test_int_invalid = np.sum(~np.isfinite(yhat_test_int_pysr))
                        n_test_ext_invalid = np.sum(~np.isfinite(yhat_test_ext_pysr)) if len(yhat_test_ext_pysr) > 0 else 0
                        
                        if n_train_invalid > 0 or n_test_int_invalid > 0:
                            print(f"  Equation {j} has NaN/Inf predictions!")
                            print(f"    Train: {n_train_invalid}/{len(yhat_train_pysr)}, "
                                  f"Test_Int: {n_test_int_invalid}/{len(yhat_test_int_pysr)}, Test_Ext: {n_test_ext_invalid}/{len(yhat_test_ext_pysr)}")

                        # Align lengths for ext metrics by generating missing predictions
                        y_len = len(y_test_extrapolation) if y_test_extrapolation is not None else 0
                        yhat_len = len(yhat_test_ext_pysr)
                        
                        if y_len > 0 and yhat_len > 0 and y_len != yhat_len:
                            print(f"  Length mismatch in extrapolation data for equation {j}!")
                            print(f"    y_test_extrapolation: {y_len}, yhat_test_ext_pysr: {yhat_len}")
                            
                            if yhat_len < y_len and X_test_extrapolation is not None:
                                # Predictions are shorter - generate missing predictions
                                print(f"    Generating {y_len - yhat_len} missing predictions...")
                                try:
                                    # Predict on all X_test_extrapolation samples to ensure complete coverage
                                    yhat_test_ext_pysr = np.asarray(gp_model.predict(X_test_extrapolation, index=j), dtype=float)
                                    print(f"    Regenerated predictions: {len(yhat_test_ext_pysr)} samples")
                                except Exception as e:
                                    print(f"    Failed to generate missing predictions: {e}")
                                    # Fall back to using available data only
                                    y_len = min(y_len, yhat_len)
                            elif y_len < yhat_len:
                                # True values are shorter - this indicates a data issue
                                print(f"    More predictions than true values - possible data split issue")
                        
                        # Use the aligned data (or original if no mismatch)
                        y_ext_trim = y_test_extrapolation
                        yhat_test_ext_trim = yhat_test_ext_pysr
                        
                        # Final length check after alignment attempt
                        final_min_length = min(len(y_ext_trim) if y_ext_trim is not None else 0,
                                               len(yhat_test_ext_trim))

                        # Calculate metrics
                        mse_train = evaluator.mse(y_train, yhat_train_pysr)
                        mse_test_int = evaluator.mse(y_test_interpolation, yhat_test_int_pysr)
                        mse_test_ext = evaluator.mse(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                        mse_train_ext = evaluator.mse(y_synth, yhat_train_ext_pysr)

                        loglike_train, sigma_train = evaluator.gaussian_likelihood(y_train, yhat_train_pysr)
                        loglike_train_ext, sigma_train_ext = evaluator.gaussian_likelihood(y_synth, yhat_train_ext_pysr)

                        aic_train = evaluator.calculate_aic(loglike_train, k)
                        aic_train_ext = evaluator.calculate_aic(loglike_train_ext, k)
                        bic_train = evaluator.calculate_bic(loglike_train, k, len(y_train))
                        bic_train_ext = evaluator.calculate_bic(loglike_train_ext, k, len(y_synth))
                        fim_train = evaluator.fisher_information_matrix(
                            lambda p: evaluator.gaussian_likelihood_with_sigma(y_train, yhat_train_pysr, p[0]),
                            jnp.array([sigma_train], dtype=jnp.float32))
                        fim_train_ext = evaluator.fisher_information_matrix(
                            lambda p: evaluator.gaussian_likelihood_with_sigma(y_synth, yhat_train_ext_pysr, p[0]),
                            jnp.array([sigma_train_ext], dtype=jnp.float32))
                        mdl_train = evaluator.calculate_mdl(loglike_train, fim_train, [sigma_train], equation)
                        mdl_train_ext = evaluator.calculate_mdl(loglike_train_ext, fim_train_ext, [sigma_train_ext], equation)

                        # PSM (PySR Score Metric)
                        pysr_score = np.nan
                        pysr_score_ext = np.nan
                        
                        if j == 0 or prev_mse is None or prev_complexity is None:
                            pysr_score = -np.log(mse_train) if mse_train > 0 else np.nan
                        else:
                            if complexity != prev_complexity and prev_mse > 0:
                                ratio = mse_train / prev_mse
                                complexity_diff = complexity - prev_complexity
                                if ratio > 0 and complexity_diff > 0:
                                    pysr_score = -np.log(ratio / complexity_diff)
                                else:
                                    pysr_score = np.nan
                            else:
                                pysr_score = np.nan
                            if complexity != prev_complexity_ext and prev_mse_ext > 0:
                                ratio = mse_train_ext / prev_mse_ext
                                complexity_diff = complexity - prev_complexity_ext
                                if ratio > 0 and complexity_diff > 0:
                                    pysr_score_ext = -np.log(ratio / complexity_diff)
                                else:
                                    pysr_score_ext = np.nan
                            else:
                                pysr_score_ext = np.nan
                        prev_mse = mse_train
                        prev_mse_ext = mse_train_ext
                        prev_complexity = complexity
                        prev_complexity_ext = complexity

                        r2_train = evaluator.r2(y_train, yhat_train_pysr)
                        r2_test_int = evaluator.r2(y_test_interpolation, yhat_test_int_pysr)
                        r2_test_ext = evaluator.r2(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                        r2_train_ext = evaluator.r2(y_synth, yhat_train_ext_pysr)

                        rmse_train = evaluator.rmse(y_train, yhat_train_pysr)
                        rmse_test_int = evaluator.rmse(y_test_interpolation, yhat_test_int_pysr)
                        rmse_test_ext = evaluator.rmse(y_ext_trim, yhat_test_ext_trim) if final_min_length > 0 else np.nan
                        rmse_train_ext = evaluator.rmse(y_synth, yhat_train_ext_pysr)
                        
                        gp_results.append([run + 1, j, r2_train, r2_test_int, r2_train_ext, r2_test_ext, rmse_train, rmse_test_int, rmse_train_ext, rmse_test_ext])

                        model_selection_criteria.append([
                            run + 1, j, complexity, k, w, u,
                            mse_train, mse_test_int, mse_train_ext, mse_test_ext,
                            sigma_train, sigma_train_ext, float(loglike_train), float(loglike_train_ext), aic_train, aic_train_ext, bic_train, bic_train_ext, mdl_train, mdl_train_ext, pysr_score, pysr_score_ext
                        ])

                        if not np.isnan(rmse_train) and rmse_train < min_rmse:
                            min_rmse = rmse_train
                            yhat_gpe = yhat_train_ext_pysr

                        # hybrid/sensitivity
                        extrap_div = evaluator.compute_extrapolation_divergence(yhat_train_pysr, yhat_train_ext_pysr)
                        sens_interp_sc = evaluator.compute_prediction_variance_sc(equation, X_train)
                        sens_extrap_sc = evaluator.compute_prediction_variance_sc(equation, X_synth)
                        sens_interp_mc = evaluator.compute_prediction_variance_mc(equation, X_train)
                        sens_extrap_mc = evaluator.compute_prediction_variance_mc(equation, X_synth)
                        
                        # Constants-only interval methods
                        interval_uncertainty_interp = evaluator.compute_prediction_variance_interval(equation, X_train) # find the interval arithmetic for the interpolation
                        interval_uncertainty_extrap = evaluator.compute_prediction_variance_interval(equation, X_synth) # find the interval arithmetic for the extrapolation
                        interval_ratio = evaluator.evaluate_expression_interval_ratio(equation, X_train, X_synth) # find the interval arithmetic ratio

                        hybrid_scores_sc.append([
                            run + 1, j,
                            to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_sc, sens_extrap_sc)),
                            to_float(sens_interp_sc), to_float(sens_extrap_sc), to_float(extrap_div)
                        ])
                        
                        # Calculate hybrid scores for different weight combinations (SC method - non-CV)
                        weight_combinations = evaluator.get_weight_combinations()
                        for lambda1, lambda2, lambda3 in weight_combinations:
                            weight_key = f"sc_{lambda1}_{lambda2}_{lambda3}"
                            if weight_key not in weight_combination_results:
                                weight_combination_results[weight_key] = []
                            
                            weight_combination_results[weight_key].append([
                                run + 1, j,
                                to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_sc, sens_extrap_sc, lambda1, lambda2, lambda3)),
                                to_float(sens_interp_sc), to_float(sens_extrap_sc), to_float(extrap_div)
                            ])

                        hybrid_scores_mc.append([
                            run + 1, j,
                            to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_mc, sens_extrap_mc)),
                            to_float(sens_interp_mc), to_float(sens_extrap_mc), to_float(extrap_div)
                        ])
                        
                        # Calculate hybrid scores for different weight combinations (MC method - non-CV)
                        for lambda1, lambda2, lambda3 in weight_combinations:
                            weight_key = f"mc_{lambda1}_{lambda2}_{lambda3}"
                            if weight_key not in weight_combination_results:
                                weight_combination_results[weight_key] = []
                            
                            weight_combination_results[weight_key].append([
                                run + 1, j,
                                to_float(evaluator.calculate_hybrid_score(aic_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(bic_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mdl_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(pysr_score, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_train, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_int, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(evaluator.calculate_hybrid_score(mse_test_ext, extrap_div, sens_interp_mc, sens_extrap_mc, lambda1, lambda2, lambda3)),
                                to_float(sens_interp_mc), to_float(sens_extrap_mc), to_float(extrap_div)
                            ])

                    # Save yhat_gpe values into CSV file
                    if yhat_gpe is not None:
                        yhat_gpe_df = pd.DataFrame(yhat_gpe, columns=["yhat_gpe"])
                        yhat_gpe_filename = os.path.join(output_dir, f"yhat_gpe_run_{run + 1}.csv")
                        yhat_gpe_df.to_csv(yhat_gpe_filename, index=False)
                        print(f"Saved yhat_gpe values for Run {run + 1} to {yhat_gpe_filename}")

                end_time = time.time()
                print("ETA: ", end_time - start_time)

            # Distribution figure (last run)
            plt.figure(figsize=(10, 6))
            plt.scatter(X_train[:, 0], X_train[:, 1], c='red', label="Train Data", alpha=0.7)
            plt.scatter(X_test_interpolation[:, 0], X_test_interpolation[:, 1], c='blue', label="Test Interpolation", alpha=0.7)
            if X_test_extrapolation.shape[0] > 0:
                plt.scatter(X_test_extrapolation[:, 0], X_test_extrapolation[:, 1], c='green', label="Test Extrapolation", alpha=0.7)
            plt.xlabel(feature_names[0])
            plt.ylabel(feature_names[1])
            plt.title("Distribution Dataset")
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(output_dir, f"plot_run_last.png"))
            plt.savefig(os.path.join(output_dir, f"plot_run_last.pdf"))
            plt.close()

        # SAVE RESULTS (per mode)
        if use_cv:
            gp_results_df = pd.DataFrame(gp_results, columns=[
                "Run", "Fold", "Equation_Index",
                "R2_Train", "R2_Val", "R2_Test_Interpolation", "R2_Test_Extrapolation", "R2_Train_Extrapolation",
                "RMSE_Train", "RMSE_Val", "RMSE_Test_Interpolation", "RMSE_Test_Extrapolation", "RMSE_Train_Extrapolation"
            ])
            gp_results_df.to_csv(os.path.join(output_dir, "gp_model_evaluation_results_cv.csv"), index=False)

            model_selection_df = pd.DataFrame(model_selection_criteria, columns=[
                "Run", "Fold", "Equation_Index", "Complexity", "Constant_Num", "Total_Symbols", "Distinct_Symbols",
                "MSE_Train", "MSE_Val", "MSE_Test_Interpolation", "MSE_Train_Extrapolation", "MSE_Test_Extrapolation",
                "Sigma_Train", "Sigma_Val", "Sigma_Train_Extrapolation", "Log_likelihood_Train", "Log_likelihood_Val", "Log_likelihood_Train_Extrapolation",
                "AIC_Train", "AIC_Val", "AIC_Train_Extrapolation",
                "BIC_Train", "BIC_Val", "BIC_Train_Extrapolation", "MDL_Train", "MDL_Val", "MDL_Train_Extrapolation",
                "PSM_Train", "PSM_Val", "PSM_Train_Extrapolation"
            ])
            model_selection_df.to_csv(os.path.join(output_dir, "gp_model_selection_criteria_cv.csv"), index=False)

            hybrid_sc_df = pd.DataFrame(hybrid_scores_sc, columns=[
                "Run", "Fold", "Equation_Index",
                "Hybrid_AIC_SCP", "Hybrid_BIC_SCP", "Hybrid_MDL_SCP", "Hybrid_PSM_SCP", 
                "Hybrid_MSE_Train_SCP", "Hybrid_MSE_Val_SCP", "Hybrid_MSE_Test_Int_SCP", "Hybrid_MSE_Test_Ext_SCP",
                "Sensitivity_Interpolation_SCP", "Sensitivity_Extrapolation_SCP", "Extrapolation_Divergence"
            ])
            hybrid_sc_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_sc_cv.csv"), index=False)
            print("Saved: hybrid_model_scores_sc_cv.csv")

            hybrid_mc_df = pd.DataFrame(hybrid_scores_mc, columns=[
                "Run", "Fold", "Equation_Index",
                "Hybrid_AIC_MCP", "Hybrid_BIC_MCP", "Hybrid_MDL_MCP", "Hybrid_PSM_MCP", 
                "Hybrid_MSE_Train_MCP", "Hybrid_MSE_Val_MCP", "Hybrid_MSE_Test_Int_MCP", "Hybrid_MSE_Test_Ext_MCP",
                "Sensitivity_Interpolation_MCP", "Sensitivity_Extrapolation_MCP", "Extrapolation_Divergence"
            ])
            
            hybrid_mc_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_mc_cv.csv"), index=False)
            print("Saved: hybrid_model_scores_mc_cv.csv")
            
            # Save constants-only interval results
            if hybrid_scores_interval:
                hybrid_interval_df = pd.DataFrame(hybrid_scores_interval, columns=[
                    "Run", "Fold", "Equation_Index",
                    "Hybrid_AIC_Interval", "Hybrid_BIC_Interval", "Hybrid_MDL_Interval", "Hybrid_PSM_Interval", 
                    "Hybrid_MSE_Train_Interval", "Hybrid_MSE_Val_Interval", "Hybrid_MSE_Test_Int_Interval", "Hybrid_MSE_Test_Ext_Interval",
                    "Interval_Uncertainty_Interpolation", "Interval_Uncertainty_Extrapolation", "Interval_Ratio", "Extrapolation_Divergence"
                ])
                hybrid_interval_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_interval_cv.csv"), index=False)
                print("Saved: hybrid_model_scores_interval_cv.csv")
            
            # Save weight combination results
            for weight_key, results in weight_combination_results.items():
                if results:  # Only save if there are results
                    df = pd.DataFrame(results, columns=[
                        "Run", "Fold", "Equation_Index",
                        "Hybrid_AIC", "Hybrid_BIC", "Hybrid_MDL", "Hybrid_PSM", 
                        "Hybrid_MSE_Train", "Hybrid_MSE_Val", "Hybrid_MSE_Test_Int", "Hybrid_MSE_Test_Ext",
                        "Sensitivity_Interpolation", "Sensitivity_Extrapolation", "Extrapolation_Divergence"
                    ])
                    filename = f"hybrid_scores_{weight_key}_cv.csv"
                    df.to_csv(os.path.join(output_dir, filename), index=False)
                    print(f"Saved: {filename}")

            # Spearman correlation vs. VAL MSE per run+fold
            metrics_to_compare = ["AIC_Train", "BIC_Train", "MDL_Train", "MSE_Train", "PSM_Train"]
            corr_rows = []
            for (run, fold), group in model_selection_df.groupby(["Run", "Fold"]):
                row = {"Run": run, "Fold": fold}
                for metric in metrics_to_compare:
                    try:
                        x = pd.to_numeric(group[metric], errors='coerce')
                        y = pd.to_numeric(group["MSE_Val"], errors='coerce')
                        valid = ~(x.isna() | y.isna())
                        rho, _ = spearmanr(x[valid], y[valid]) if valid.sum() > 1 else (np.nan, None)
                    except Exception:
                        rho = np.nan
                    row[metric + "_vs_MSE_Val"] = rho
                corr_rows.append(row)
            pd.DataFrame(corr_rows).to_csv(os.path.join(output_dir, "spearman_correlations_vs_val_mse_cv.csv"), index=False)
            print("Saved cross-validated results.")
        else:
            gp_results_df = pd.DataFrame(gp_results, columns=[
                "Run", "Equation_Index", "R2_Train", "R2_Test_Interpolation", "R2_Train_Extrapolation", "R2_Test_Extrapolation",
                "RMSE_Train", "RMSE_Test_Interpolation", "RMSE_Train_Extrapolation", "RMSE_Test_Extrapolation"
            ])
            gp_results_df.to_csv(os.path.join(output_dir, "gp_model_evaluation_results.csv"), index=False)

            model_selection_df = pd.DataFrame(model_selection_criteria, columns=[
                "Run", "Equation_Index", "Complexity", "Constant_Num", "Total_Symbols", "Distinct_Symbols",
                "MSE_Train", "MSE_Test_Interpolation", "MSE_Train_Extrapolation", "MSE_Test_Extrapolation",
                "Sigma_Train", "Sigma_Train_Extrapolation", "Log_likelihood_Train", "Log_likelihood_Train_Extrapolation",
                "AIC_Train", "AIC_Train_Extrapolation", "BIC_Train", "BIC_Train_Extrapolation",
                "MDL_Train", "MDL_Train_Extrapolation", "PSM_Train", "PSM_Train_Extrapolation"
            ])
            model_selection_df.to_csv(os.path.join(output_dir, "gp_model_selection_criteria.csv"), index=False)
            print("Saved: gp_model_selection_criteria.csv")

            hybrid_sc_df = pd.DataFrame(hybrid_scores_sc, columns=[
                "Run", "Equation_Index",
                "Hybrid_AIC_SCP", "Hybrid_BIC_SCP", "Hybrid_MDL_SCP", "Hybrid_PSM_SCP", 
                "Hybrid_MSE_Train_SCP", "Hybrid_MSE_Test_Int_SCP", "Hybrid_MSE_Test_Ext_SCP",
                "Sensitivity_Interpolation_SCP", "Sensitivity_Extrapolation_SCP", "Extrapolation_Divergence"
            ])
            hybrid_sc_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_sc.csv"), index=False)
            print("Saved: hybrid_model_scores_sc.csv")

            hybrid_mc_df = pd.DataFrame(hybrid_scores_mc, columns=[
                "Run", "Equation_Index",
                "Hybrid_AIC_MCP", "Hybrid_BIC_MCP", "Hybrid_MDL_MCP", "Hybrid_PSM_MCP", 
                "Hybrid_MSE_Train_MCP", "Hybrid_MSE_Test_Int_MCP", "Hybrid_MSE_Test_Ext_MCP",
                "Sensitivity_Interpolation_MCP", "Sensitivity_Extrapolation_MCP", "Extrapolation_Divergence"
            ])
            
            hybrid_mc_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_mc.csv"), index=False)
            print("Saved: hybrid_model_scores_mc.csv")
            
            # Save constants-only interval results (non-CV case)
            if hybrid_scores_interval:
                hybrid_interval_df = pd.DataFrame(hybrid_scores_interval, columns=[
                    "Run", "Equation_Index",
                    "Hybrid_AIC_Interval", "Hybrid_BIC_Interval", "Hybrid_MDL_Interval", "Hybrid_PSM_Interval", 
                    "Hybrid_MSE_Train_Interval", "Hybrid_MSE_Test_Int_Interval", "Hybrid_MSE_Test_Ext_Interval",
                    "Interval_Uncertainty_Interpolation", "Interval_Uncertainty_Extrapolation", "Interval_Ratio", "Extrapolation_Divergence"
                ])
                hybrid_interval_df.to_csv(os.path.join(output_dir, "hybrid_model_scores_interval.csv"), index=False)
                print("Saved: hybrid_model_scores_interval.csv")
            
            # Save weight combination results (non-CV case)
            for weight_key, results in weight_combination_results.items():
                if results:  # Only save if there are results
                    df = pd.DataFrame(results, columns=[
                        "Run", "Equation_Index",
                        "Hybrid_AIC", "Hybrid_BIC", "Hybrid_MDL", "Hybrid_PSM", 
                        "Hybrid_MSE_Train", "Hybrid_MSE_Test_Int", "Hybrid_MSE_Test_Ext",
                        "Sensitivity_Interpolation", "Sensitivity_Extrapolation", "Extrapolation_Divergence"
                    ])
                    filename = f"hybrid_scores_{weight_key}.csv"
                    df.to_csv(os.path.join(output_dir, filename), index=False)
                    print(f"Saved: {filename}")

            # Spearman correlation vs. INTERP MSE per run
            metrics_to_compare = ["AIC_Train", "BIC_Train", "MDL_Train", "MSE_Train", "PSM_Train"]
            correlation_results = []
            for run, group in model_selection_df.groupby("Run"):
                correlations = {"Run": run}
                for metric in metrics_to_compare:
                    try:
                        x = pd.to_numeric(group[metric], errors='coerce')
                        y = pd.to_numeric(group["MSE_Test_Interpolation"], errors='coerce')
                        valid = ~(x.isna() | y.isna())
                        rho, _ = spearmanr(x[valid], y[valid]) if valid.sum() > 1 else (np.nan, None)
                    except Exception:
                        rho = np.nan
                    correlations[metric + "_vs_MSE_Test_Interp"] = rho
                correlation_results.append(correlations)
            pd.DataFrame(correlation_results).to_csv(os.path.join(output_dir, "spearman_correlation_metrics_vs_mse_test_interp.csv"), index=False)
            print("Saved: spearman_correlation_metrics_vs_mse_test_interp.csv")
