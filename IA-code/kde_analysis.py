import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler


def compute_bandwidths(data):
    
    n, d = data.shape
    sigma = np.std(data, axis=0).mean()
    
    scott_bandwidth = n ** (-1. / (d + 4)) * sigma
    silverman_bandwidth = (n * (d + 2) / 4) ** (-1. / (d + 4)) * sigma
    
    return scott_bandwidth, silverman_bandwidth


def kde_analysis(input_file, output_dir, shrink=10):
    """
    Perform KDE-based density analysis to separate high and low-density regions.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load data and setup
    df = np.load(input_file)
    n_features = df.shape[1] - 1
    columns = [f"feature_{i+1}" for i in range(n_features)] + ["target"]
    df = pd.DataFrame(df, columns=columns).dropna()

    data_original = df.iloc[:, :-1].values
    target = df.iloc[:, -1].values
    feature_names = df.columns[:-1]

    # Standardise features for KDE (sensitive to scale)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data_original)

    # Test multiple bandwidths
    scott_bandwidth, silverman_bandwidth = compute_bandwidths(data_scaled)
    bandwidths = [0.1, 0.3, 0.5, 1.0, scott_bandwidth, silverman_bandwidth]

    for bandwidth in bandwidths:
        plt.figure(figsize=(7, 5))
        kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth).fit(data_scaled)
        densities_data = np.exp(kde.score_samples(data_scaled))

        # Percentile-based thresholding for region separation
        threshold = np.percentile(densities_data, shrink)
        inside_mask = densities_data >= threshold
        outside_mask = densities_data < threshold

        # ensure extrapolation region is non-empty
        # This can occur with very tight bandwidth or homogeneous data
        if np.sum(outside_mask) == 0:
            print(f"outside set for bandwidth={bandwidth:.2f}")
            bottom_n = max(10, len(data_scaled) // 10)
            forced_indices = np.argsort(densities_data)[:bottom_n]
            outside_mask[:] = False
            outside_mask[forced_indices] = True
            inside_mask = ~outside_mask

        # Separate regions and save
        inside_points = pd.DataFrame(data_scaled[inside_mask], columns=feature_names)
        inside_points["target"] = target[inside_mask]
        outside_points = pd.DataFrame(data_scaled[outside_mask], columns=feature_names)
        outside_points["target"] = target[outside_mask]

        inside_points.to_csv(os.path.join(output_dir, f"inside_points_bw_{bandwidth:.2f}.csv"), index=False)
        outside_points.to_csv(os.path.join(output_dir, f"outside_points_bw_{bandwidth:.2f}.csv"), index=False)

        # Visualise separation in 2D (first two features)
        x1, x2 = data_scaled[:, 0], data_scaled[:, 1]
        plt.scatter(x1[inside_mask], x2[inside_mask], c='blue', s=5, label='Inside', alpha=0.6)
        plt.scatter(x1[outside_mask], x2[outside_mask], c='red', s=5, label='Outside', alpha=0.6)
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.title(f"Plot with Bandwidth: {bandwidth:.2f}", fontsize=16)
        plt.legend()
        plt.savefig(os.path.join(output_dir, f"plot_bw_{bandwidth:.2f}.pdf"))
        plt.savefig(os.path.join(output_dir, f"plot_bw_{bandwidth:.2f}.png"))
        plt.show()
