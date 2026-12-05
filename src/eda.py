"""
Exploratory Data Analysis (EDA) and visualization module (Levels 1 to 3).

"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from config import PLOTS_DIR


# Level 1 - Foundational EDA
def plot_death_distributions(data: pd.DataFrame, columns: list) -> None:
    """Plot a histogram (with KDE) for each death-count column."""
    for column in columns:
        plt.figure(figsize=(9, 5))
        sns.histplot(data=data, x=column, kde=True, bins=20, color="green", alpha=0.6)
        plt.title(f"Histogram of {column.replace('_', ' ').title()} Distribution", fontsize=14)
        plt.xlabel("Number of Deaths", fontsize=11)
        plt.ylabel("Count", fontsize=11)
        plt.grid(visible=True, linestyle="-", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, f"distribution_{column}.png"))
        plt.show()


def summarize_annual_deaths(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Aggregate total deaths per year for each conflict type."""
    death_only_columns = [col for col in columns if col != "Conflict_Year"]
    annual_deaths = data.groupby("Conflict_Year")[death_only_columns].sum().reset_index()
    print(annual_deaths.to_string())
    return annual_deaths


def plot_annual_trends(annual_deaths: pd.DataFrame, columns: list) -> None:
    """Plot yearly trends for each conflict type as line charts."""
    plt.figure(figsize=(11, 7))
    for column in columns:
        if column == "Conflict_Year":
            continue
        plt.plot(
            annual_deaths["Conflict_Year"],
            annual_deaths[column],
            marker="o",
            label=column.replace("_", " ").title(),
        )

    plt.title("Annual Death Trends by Conflict Type", fontsize=16)
    plt.xlabel("Year", fontsize=12)
    plt.ylabel("Number of Deaths", fontsize=12)
    plt.legend(title="Conflict Type")
    plt.grid(visible=True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "annual_trends.png"))
    plt.show()


#  Level 2 - Intermediate EDA: relationships
def plot_correlation_heatmap(data: pd.DataFrame, columns: list) -> None:
    """Plot a correlation heatmap for the death-count columns."""
    corr_matrix = data[columns].corr()
    plt.figure(figsize=(8, 6))
    heatmap = sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    heatmap.set_title("Heatmap of Death Count Correlations")
    plt.savefig(os.path.join(PLOTS_DIR, "correlation_heatmap.png"))
    plt.show()


def plot_top_regions_per_conflict_type(data: pd.DataFrame, columns: list, top_n: int = 5) -> None:
    """For each conflict type, show and plot the regions with the highest total deaths."""
    filtered_data = data[data["Region"] != "world"]

    for column in columns:
        if column == "Conflict_Year":
            continue

        top_regions = (
            filtered_data.groupby("Region")[column].sum().sort_values(ascending=False).head(top_n)
        )

        print(f"Top {top_n} regions for {column.replace('_', ' ').title()}:")
        print(top_regions)

        plt.figure(figsize=(10, 6))
        top_regions.plot(kind="barh", color="purple", alpha=0.7)
        plt.title(f"Top {top_n} Regions with Maximum {column.replace('_', ' ').title()}")
        plt.xlabel("Total Deaths")
        plt.ylabel("Region")
        plt.grid(True)
        plt.savefig(os.path.join(PLOTS_DIR, f"top_regions_{column}.png"))
        plt.show()


def add_total_deaths_column(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Add a 'total_deaths' column summing all conflict-type death counts per row."""
    data["total_deaths"] = data[columns].sum(axis=1)
    return data


def show_top_events_by_total_deaths(data: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Print and return the top N rows (events) with the highest total death count."""
    top_events = data.sort_values(by="total_deaths", ascending=False).head(top_n)
    print(f"Top {top_n} events with the highest total death count:")
    print(top_events.to_string())
    return top_events


def plot_stacked_deaths_by_year(data: pd.DataFrame, columns: list) -> None:
    """Plot a stacked bar chart of cumulative conflict-related deaths over the years."""
    death_only_columns = [col for col in columns if col != "Conflict_Year"]
    yearly_data = data.groupby("Conflict_Year")[death_only_columns].sum().reset_index()

    fig, ax = plt.subplots(figsize=(12, 8))
    yearly_data.plot(x="Conflict_Year", kind="bar", stacked=True, colormap="viridis", ax=ax)

    ax.set_title("Cumulative Deaths by Conflict Type Over Years")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Deaths")
    ax.legend(title="Type of Conflict", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.yaxis.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "stacked_deaths_by_year.png"))
    plt.show()


# Level 3 - Advanced EDA: visual trends and regional comparison
def plot_bubble_chart_over_time(data: pd.DataFrame, columns: list) -> None:
    """Visualize total deaths over time per region using an interactive bubble chart."""
    fig = px.scatter(
        data,
        x="Conflict_Year",
        y="total_deaths",
        size="total_deaths",
        color="Region",
        hover_data=columns,
        title="Total Deaths Over Time by Region",
        labels={"total_deaths": "Total Deaths", "Region": "Geographical Region"},
    )
    fig.update_layout(width=1000, height=600)
    fig.show()


def plot_regional_trend_comparison(data: pd.DataFrame, regions: list) -> None:
    """Plot annual death trends for a chosen set of regions."""
    region_data = data[data["Region"].isin(regions)]

    if region_data.empty:
        print("No data available for the specified regions.")
        return

    plt.figure(figsize=(10, 6))
    for region in regions:
        annual_trend = region_data[region_data["Region"] == region].groupby("Conflict_Year")["total_deaths"].sum()

        plt.plot(
            annual_trend.index,
            annual_trend.values,
            marker="o",
            linestyle="--",
            linewidth=2,
            label=f"Deaths in {region.capitalize()}",
        )

    plt.title("Annual Death Trends in Selected Regions")
    plt.xlabel("Year")
    plt.ylabel("Total Death Count")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(PLOTS_DIR, "regional_trend_comparison.png"))
    plt.show()
