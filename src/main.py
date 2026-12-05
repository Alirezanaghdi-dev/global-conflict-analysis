"""
Main entry point for running the Global Conflict Data Analysis pipeline.

"""

import warnings
import pandas as pd

warnings.filterwarnings("ignore")

from config import DATA_FILE, MODEL_OUTPUT_PATH, DEATH_COLUMNS
from data_loader import (
    load_dataset,
    inspect_dataset,
    prepare_dataset,
    check_numeric_ranges,
)
from eda import (
    plot_death_distributions,
    summarize_annual_deaths,
    plot_annual_trends,
    plot_correlation_heatmap,
    plot_top_regions_per_conflict_type,
    add_total_deaths_column,
    show_top_events_by_total_deaths,
    plot_stacked_deaths_by_year,
    plot_bubble_chart_over_time,
    plot_regional_trend_comparison,
)
from clustering_and_stats import (
    find_optimal_cluster_count,
    cluster_regions,
    plot_cluster_heatmap,
    summarize_statistics,
    test_normality,
    remove_outliers_zscore,
    cluster_cleaned_data,
    plot_cluster_scatter,
    plot_pca_projection,
)
from risk_analysis import (
    compute_risk_score_over_time,
    plot_risk_score_with_peaks,
    compute_yearly_growth_rates,
    plot_growth_rates,
    compute_cumulative_deaths_by_region,
    plot_cumulative_deaths_top_regions,
)
from modeling import (
    build_ml_dataset,
    split_and_scale_data,
    compare_regression_models,
    tune_gradientboostingregressor_model,
    evaluate_model,
    plot_feature_importance,
    drop_region_columns,
    deploy_best_model,
)


def main() -> None:
    """
    Execute the full end-to-end Global Conflict Data Analysis pipeline.
    """
    # Load data
    conflict_data = load_dataset(DATA_FILE)
    inspect_dataset(conflict_data)

    # Prepare / clean data
    conflict_data = prepare_dataset(conflict_data)
    numeric_columns = conflict_data.select_dtypes(include=["int", "float"]).columns
    check_numeric_ranges(conflict_data, numeric_columns)

    # Foundational EDA
    plot_death_distributions(conflict_data, DEATH_COLUMNS)
    annual_deaths = summarize_annual_deaths(conflict_data, DEATH_COLUMNS)
    plot_annual_trends(annual_deaths, DEATH_COLUMNS)

    # Intermediate EDA: relationships
    plot_correlation_heatmap(conflict_data, DEATH_COLUMNS)
    plot_top_regions_per_conflict_type(conflict_data, DEATH_COLUMNS)

    conflict_data = add_total_deaths_column(conflict_data, DEATH_COLUMNS)
    show_top_events_by_total_deaths(conflict_data)
    plot_stacked_deaths_by_year(conflict_data, DEATH_COLUMNS)

    # Advanced EDA: trends and regional comparison
    plot_bubble_chart_over_time(conflict_data, DEATH_COLUMNS)
    plot_regional_trend_comparison(conflict_data, ["africa", "asia and oceania"])

    # Regional clustering
    find_optimal_cluster_count(conflict_data, DEATH_COLUMNS)
    clustering_data, conflict_data = cluster_regions(conflict_data, DEATH_COLUMNS, n_clusters=4)
    plot_cluster_heatmap(clustering_data)

    # Statistical analysis
    summarize_statistics(conflict_data, DEATH_COLUMNS)
    test_normality(conflict_data, DEATH_COLUMNS)

    cleaned_conflict_data = remove_outliers_zscore(conflict_data, DEATH_COLUMNS, z_threshold=4)

    # Pattern discovery after outlier removal
    cleaned_conflict_data = cluster_cleaned_data(cleaned_conflict_data, DEATH_COLUMNS, n_clusters=4)
    cleaned_conflict_data = cleaned_conflict_data.drop(columns=["Cluster"])

    plot_cluster_scatter(cleaned_conflict_data, "One_Sided_Violence_Deaths", "Intrastate_Conflict_Deaths")
    plot_cluster_scatter(cleaned_conflict_data, "Non_State_Actor_Violence", "Intrastate_Conflict_Deaths")

    pca_feature_columns = [
        "One_Sided_Violence_Deaths",
        "Non_State_Actor_Violence",
        "Intrastate_Conflict_Deaths",
        "Interstate_War_Deaths",
    ]
    plot_pca_projection(cleaned_conflict_data, pca_feature_columns)

    # Temporal and spatial risk analysis
    risk_score = compute_risk_score_over_time(conflict_data, DEATH_COLUMNS)
    plot_risk_score_with_peaks(risk_score, top_n=3)

    growth_rates = compute_yearly_growth_rates(conflict_data, DEATH_COLUMNS)
    plot_growth_rates(growth_rates)

    plot_cumulative_deaths_top_regions(conflict_data, DEATH_COLUMNS, top_n=3)

    # Feature engineering and model comparison
    ml_data = build_ml_dataset(cleaned_conflict_data, DEATH_COLUMNS)
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = split_and_scale_data(ml_data)

    model_performance = compare_regression_models(X_train_scaled, X_test_scaled, y_train, y_test)
    print("Model performance comparison:")
    print(pd.DataFrame(model_performance).to_string())

    # GradientBoosting Regressor tuning and deployment
    random_search = tune_gradientboostingregressor_model(X_train_scaled, y_train)
    best_model = random_search.best_estimator_

    print("Best parameters found:", random_search.best_params_)
    evaluate_model(best_model, X_test_scaled, y_test)
    plot_feature_importance(best_model, X_train.columns)

    # Drop one-hot encoded Region columns from the scaled feature set (kept for reference/inspection)
    X_train_reduced, X_test_reduced = drop_region_columns(X_train_scaled, X_test_scaled, X_train.columns)
    print(X_train_reduced.head())
    print(X_test_reduced.head())

    # Save the best-performing model as the deployment artifact
    deploy_best_model(best_model, MODEL_OUTPUT_PATH)


if __name__ == "__main__":
    main()
