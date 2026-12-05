"""
Temporal and spatial risk analysis module for global conflict trends.

"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import PLOTS_DIR


# Temporal and spatial risk analysis
def compute_risk_score_over_time(data: pd.DataFrame, columns: list) -> pd.Series:
    """
    Compute a yearly risk score as the sum of all death counts.

    """
    yearly_totals = data.groupby("Conflict_Year")[columns].sum()
    risk_score = yearly_totals.sum(axis=1)
    return risk_score


def plot_risk_score_with_peaks(risk_score: pd.Series, top_n: int = 3) -> None:
    """
    Plot the risk score over time and annotate the top N peak years.

    """
    top_years = risk_score.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(risk_score.index, risk_score.values, marker="o", color="purple", label="Risk Score")

    for year, value in top_years.items():
        ax.annotate(
            f"{year}: {int(value):,}",
            xy=(year, value),
            xytext=(year + 0.5, value + 0.5),
            textcoords="data",
            color="red",
            fontsize=10,
            arrowprops=dict(facecolor="red", arrowstyle="->"),
        )

    peak_year = top_years.index[0]
    ax.axvline(x=peak_year, color="blue", linestyle="--", label=f"Peak Year: {peak_year}")

    ax.set_title("Risk Score Over Time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Aggregated Conflict Deaths (Risk Score)")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "risk_score_with_peaks.png"))
    plt.show()


def compute_yearly_growth_rates(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Compute year-on-year percentage growth for each conflict type, cleaning inf/NaN values.

    """
    yearly_totals = data.groupby("Conflict_Year")[columns].sum()
    growth_rates = yearly_totals.pct_change()
    growth_rates = growth_rates.replace([np.inf, -np.inf], 0).fillna(0)
    return growth_rates


def plot_growth_rates(growth_rates: pd.DataFrame) -> None:
    """
    Plot year-on-year growth rates for each conflict type.

    """
    plt.figure(figsize=(10, 6))
    for conflict_type in growth_rates.columns:
        plt.plot(
            growth_rates.index,
            growth_rates[conflict_type],
            marker="o",
            label=conflict_type.replace("_", " ").title(),
        )

    plt.title("Year-on-Year Growth Rate for Conflict Types")
    plt.xlabel("Year")
    plt.ylabel("Growth Rate (%)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "yearly_growth_rates.png"))
    plt.show()


def compute_cumulative_deaths_by_region(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """
    Compute the cumulative sum of deaths per region across years.

    """
    region_yearly_sum = data.groupby(["Conflict_Year", "Region"], as_index=False)[columns].sum()

    for col in columns:
        region_yearly_sum[col] = region_yearly_sum.groupby("Region")[col].cumsum()

    region_yearly_sum["Total_Cumulative"] = region_yearly_sum[columns].sum(axis=1)
    return region_yearly_sum


def plot_cumulative_deaths_top_regions(data: pd.DataFrame, columns: list, top_n: int = 3) -> None:
    """
    Plot cumulative death trends over time for the top N regions by total deaths.

    """
    cumulative_data = compute_cumulative_deaths_by_region(data, columns)
    top_regions = data.groupby("Region")[columns].sum().sum(axis=1).nlargest(top_n).index.tolist()

    plt.figure(figsize=(10, 6))
    for region in top_regions:
        region_df = cumulative_data[cumulative_data["Region"] == region]
        plt.plot(region_df["Conflict_Year"], region_df["Total_Cumulative"], marker="o", label=region.title())

    plt.title("Cumulative Impact of Conflict by Region Over Time")
    plt.xlabel("Year")
    plt.ylabel("Cumulative Deaths")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "cumulative_deaths_top_regions.png"))
    plt.show()
