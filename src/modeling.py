"""
Machine learning feature engineering, model comparison, tuning, evaluation, and deployment module.

"""

import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor

from xgboost import XGBRFRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

from config import PLOTS_DIR
from eda import add_total_deaths_column



# Feature engineering and train/test split for ML

def build_ml_dataset(data: pd.DataFrame, death_columns: list) -> pd.DataFrame:
    """
    One-hot encode the Region column and drop columns not used as ML features.
    """
    data = add_total_deaths_column(data, death_columns)

    ml_data = pd.get_dummies(data, columns=["Region"], drop_first=True)
    ml_data = ml_data.drop(columns=["Conflict_Year", "Clusters"])
    return ml_data


def split_and_scale_data(ml_data: pd.DataFrame, target_column: str = "total_deaths"):
    """
    Split features/target into train/test sets and scale the features.
    """
    X = ml_data.drop(columns=[target_column])
    y = ml_data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


def compare_regression_models(X_train_scaled, X_test_scaled, y_train, y_test) -> list:
    """
    Train and evaluate a set of regression models, returning their performance metrics.
    """
    model_list = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest", RandomForestRegressor(random_state=42)),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=42)),
        ("XGBoost", XGBRFRegressor(random_state=42, verbosity=0)),
        ("Support Vector Regression", SVR()),
        ("K-Nearest Neighbors", KNeighborsRegressor()),
        ("CatBoost", CatBoostRegressor(verbose=0, random_state=42 ,allow_writing_files = False)),
        ("LightGBM", LGBMRegressor(random_state=42)),
    ]

    model_performance = []

    for name, model in model_list:
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        mae_val = mean_absolute_error(y_test, y_pred)
        r2_val = r2_score(y_test, y_pred)

        model_performance.append(
            {
                "Model": name,
                "MAE": round(mae_val, 2),
                "R2_Score": round(r2_val, 4),
            }
        )
        time.sleep(1)

    return model_performance


# GradientBoostingRegressor hyperparameter tuning, evaluation, and deployment

def tune_gradientboostingregressor_model(X_train_scaled, y_train) -> RandomizedSearchCV:
    """
    Run a randomized hyperparameter search for a GradientBoosting Regressor.
    """
    base_model = GradientBoostingRegressor(random_state=42)

    param_distributions = {
        "n_estimators": [100, 200, 500, 1000],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 4, 6, 8, 10],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 3, 5, 10],
        "subsample": [0.8, 0.9, 1.0],
        "max_features": ["sqrt", "log2", None],
    }

    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=20,
        n_jobs=-1,
        scoring="r2",
        cv=10,
        verbose=1,
        random_state=42,
    )

    random_search.fit(X_train_scaled, y_train)
    return random_search


def evaluate_model(model, X_test_scaled, y_test) -> None:
    """
    Print R2 and MAE scores for the given model on the test set.
    """
    y_pred = model.predict(X_test_scaled)
    print(f"R2 Score on Test Set: {r2_score(y_test, y_pred):.4f}")
    print(f"Mean Absolute Error on Test Set: {mean_absolute_error(y_test, y_pred):.2f}")


def plot_feature_importance(model, feature_names) -> None:
    """
    Plot feature importance scores for a trained GradientBoosting Regressor model.
    """
    feature_importance = model.feature_importances_

    plt.figure(figsize=(10, 6))
    plt.barh(feature_names, feature_importance)
    plt.title("Feature Importance (GradientBoosting Regressor)")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"))
    plt.show()


def drop_region_columns(X_train_scaled, X_test_scaled, feature_names) -> tuple:
    """
    Convert scaled arrays back to DataFrames and drop one-hot encoded Region columns.
    """
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=feature_names)

    region_columns = [col for col in X_train_scaled_df.columns if col.startswith("Region_")]
    X_train_reduced = X_train_scaled_df.drop(columns=region_columns)
    X_test_reduced = X_test_scaled_df.drop(columns=region_columns)

    return X_train_reduced, X_test_reduced


def deploy_best_model(model, output_path: str) -> None:
    """
    Persist the trained model to disk so it can be loaded and reused later (deployment artifact).
    """
    joblib.dump(model, output_path)
    print(f"Best model deployed and saved to '{output_path}'.")
