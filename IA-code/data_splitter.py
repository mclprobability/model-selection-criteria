import os
import pandas as pd
from sklearn.model_selection import train_test_split, KFold

def _paths(bandwidth, output_dir):
    """to construct paths to inside/outside region files"""
    inside_file = os.path.join(output_dir, f"inside_points_bw_{bandwidth:.2f}.csv")
    outside_file = os.path.join(output_dir, f"outside_points_bw_{bandwidth:.2f}.csv")
    return inside_file, outside_file

def split_data(bandwidth, feature_names, output_dir):
    """
    Create train/test splits from KDE-separated regions
    """
    inside_file, outside_file = _paths(bandwidth, output_dir)

    if not os.path.exists(outside_file):
        return None

    outside_df = pd.read_csv(outside_file)
    X_test_extrapolation = outside_df[feature_names].values
    y_test_extrapolation = outside_df['target'].values

    if os.path.exists(inside_file):
        inside_df = pd.read_csv(inside_file)
        X_inside = inside_df[feature_names].values
        y_inside = inside_df['target'].values

        X_train, X_test_interpolation, y_train, y_test_interpolation = train_test_split(
            X_inside, y_inside, test_size=0.2, random_state=42
        )

        return X_train, y_train, X_test_interpolation, y_test_interpolation, X_test_extrapolation, y_test_extrapolation

    return None, None, None, None, X_test_extrapolation, y_test_extrapolation

def _load_inside_outside(bandwidth, feature_names, output_dir):
    inside_file, outside_file = _paths(bandwidth, output_dir)
    inside_df = pd.read_csv(inside_file) if os.path.exists(inside_file) else None
    outside_df = pd.read_csv(outside_file) if os.path.exists(outside_file) else None

    X_out = y_out = None
    if outside_df is not None:
        X_out = outside_df[feature_names].values
        y_out = outside_df['target'].values
    return inside_df, X_out, y_out

def split_data_kfold(bandwidth, feature_names, output_dir, n_splits=3, shuffle=True, random_state=42):
    """
    Create K-fold cross-validation splits
    """
    inside_df, X_out, y_out = _load_inside_outside(bandwidth, feature_names, output_dir)
    if inside_df is None:
        return

    X_in = inside_df[feature_names].values
    y_in = inside_df['target'].values

    # Hold out 20% of inside region for interpolation testing
    X_train_base, X_test_interpolation, y_train_base, y_test_interpolation = train_test_split(
        X_in, y_in, test_size=0.2, random_state=random_state
    )

    # Apply K-fold to remaining 80%
    kf = KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    for idx, (tr, va) in enumerate(kf.split(X_train_base), start=1):
        yield idx, X_train_base[tr], y_train_base[tr], X_train_base[va], y_train_base[va], X_test_interpolation, y_test_interpolation, X_out, y_out
