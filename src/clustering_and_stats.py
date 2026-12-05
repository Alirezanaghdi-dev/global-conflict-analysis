"""
Clustering, statistical testing, outlier removal, and PCA projection module.

"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from config import PLOTS_DIR


# Clustering helpers
def find_optimal_cluster_count(data: pd.DataFrame, columns: list, exclude_region: str = "world") -> pd.DataFrame:
    """Aggregate death counts by region, then evaluate cluster counts via the elbow method and silhouette score."""
    clustering_data = data[data["Region"] != exclude_region].groupby("Region")[columns].sum()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(clustering_data)

    max_clusters = min(10, len(clustering_data) - 1)
    wcss_scores = []
    silhouette_scores = []

    for k in range(2, max_clusters + 1):
        kmeans = KMeans(n_clusters=k, random_state=42)
        cluster_labels = kmeans.fit_predict(scaled_data)
        wcss_scores.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(scaled_data, cluster_labels))

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(range(2, max_clusters + 1), wcss_scores, marker="o", linestyle="--", color="b")
    ax1.set_xlabel("Number of Clusters")
    ax1.set_ylabel("WCSS", color="b")
    ax1.tick_params(axis="y", labelcolor="b")

    ax2 = ax1.twinx()
    ax2.plot(range(2, max_clusters + 1), silhouette_scores, marker="o", linestyle="--", color="r")
    ax2.set_ylabel("Silhouette Score", color="r")
    ax2.tick_params(axis="y", labelcolor="r")

    plt.title("Elbow Method and Silhouette Score for Optimal Number of Clusters")
    plt.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, "elbow_silhouette.png"))
    plt.show()

    return clustering_data


def cluster_regions(data: pd.DataFrame, columns: list, n_clusters: int = 4, exclude_region: str = "world") -> tuple:
    """Cluster regions by aggregated death counts using KMeans, returning region-level and merged datasets."""
    clustering_data = data[data["Region"] != exclude_region].groupby("Region")[columns].sum()

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(clustering_data)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clustering_data["Cluster"] = kmeans.fit_predict(scaled_data)
    clustering_data = clustering_data.reset_index()

    merged_data = data.merge(clustering_data[["Region", "Cluster"]], on="Region")
    return clustering_data, merged_data


def plot_cluster_heatmap(clustering_data: pd.DataFrame) -> None:
    """Plot a heatmap of aggregated death counts per region, grouped by cluster."""
    indexed_data = clustering_data.set_index("Region")

    plt.figure(figsize=(8, 6))
    sns.heatmap(indexed_data.drop(columns="Cluster"), annot=True, cmap="Blues", fmt=".0f")
    plt.title("Heatmap of Regional Conflict Clusters")
    plt.xlabel("Conflict Indicators")
    plt.ylabel("Regions")
    plt.xticks(rotation=45)
    plt.savefig(os.path.join(PLOTS_DIR, "cluster_heatmap.png"))
    plt.show()


# Statistical analysis
def summarize_statistics(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Compute descriptive statistics plus skewness and kurtosis for each column."""
    summary = data[columns].describe().T
    summary["Skewness"] = data[columns].skew()
    summary["Kurtosis"] = data[columns].kurt()
    print("Comprehensive statistical overview:")
    print(summary.to_string())
    return summary


def test_normality(data: pd.DataFrame, columns: list) -> None:
    """Run the Shapiro-Wilk normality test on each column."""
    print("Running normality test:")
    for column in columns:
        stat, p_value = stats.shapiro(data[column])
        result = "Data is normally distributed." if p_value > 0.05 else "Data is not normally distributed."
        print(f"{column}: Shapiro-Wilk test p-value = {p_value:.4f}. {result}")
        time.sleep(1)


def remove_outliers_zscore(data: pd.DataFrame, columns: list, z_threshold: float = 4) -> pd.DataFrame:
    """Remove rows where any column has a Z-score above the given threshold."""
    z_scores = np.abs(stats.zscore(data[columns]))
    outlier_indices = np.where(z_scores > z_threshold)
    print(f"Number of outliers detected with Z-score > {z_threshold}: {len(outlier_indices[0])}")

    cleaned_data = data[(z_scores < z_threshold).all(axis=1)].copy()

    if cleaned_data.empty:
        print("All data points were removed. Consider adjusting the Z-score threshold.")
    else:
        print(f"Outliers removed. Remaining rows: {cleaned_data.shape[0]}")

    return cleaned_data


# Pattern discovery and dimensionality reduction
def cluster_cleaned_data(data: pd.DataFrame, columns: list, n_clusters: int = 4) -> pd.DataFrame:
    """Cluster rows (events) based on standardized death counts after outlier removal."""
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(data[columns])

    kmeans_model = KMeans(n_clusters=n_clusters, random_state=42)
    data["Clusters"] = kmeans_model.fit_predict(standardized_features)
    return data


def plot_cluster_scatter(data: pd.DataFrame, x_col: str, y_col: str) -> None:
    """Plot a scatter chart comparing two death-count columns, colored by cluster."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for cluster_label in sorted(data["Clusters"].unique()):
        cluster_data = data[data["Clusters"] == cluster_label]
        ax.scatter(cluster_data[x_col], cluster_data[y_col], label=f"Cluster {cluster_label}")

    ax.set_title("Clusters Based on Conflict Characteristics")
    ax.set_xlabel(x_col.replace("_", " "))
    ax.set_ylabel(y_col.replace("_", " "))
    ax.legend()
    ax.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, f"cluster_scatter_{x_col}_vs_{y_col}.png"))
    plt.show()


def plot_pca_projection(data: pd.DataFrame, feature_columns: list) -> None:
    """Reduce conflict death features to 2 dimensions with PCA and plot the clusters."""
    scaler = StandardScaler()
    standardized_features = scaler.fit_transform(data[feature_columns])

    pca = PCA(n_components=2)
    pca_components = pca.fit_transform(standardized_features)

    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(
        pca_components[:, 0],
        pca_components[:, 1],
        c=data["Clusters"],
        cmap="plasma",
        edgecolors="black",
        s=60,
        alpha=0.8,
    )

    ax.set_title("PCA Projection of Conflict Data", fontsize=14, fontweight="bold")
    ax.set_xlabel("Principal Component 1", fontsize=12)
    ax.set_ylabel("Principal Component 2", fontsize=12)

    cbar = fig.colorbar(scatter)
    cbar.set_label("Clusters")

    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "pca_projection.png"))
    plt.show()
