"""
Data loading, inspection, and cleaning module for the Global Conflict dataset.

"""

import pandas as pd
from config import DEATH_COLUMNS


#
# Data loading
def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the conflict dataset from a CSV file."""
    try:
        data = pd.read_csv(file_path)
        print("Dataset loaded successfully!")
        return data
    except FileNotFoundError:
        print(f"Could not find the file at {file_path}. Please verify the path.")
        raise
    except Exception as exc:
        print(f"An error occurred during dataset loading: {exc}")
        raise


# Data preparation
def inspect_dataset(data: pd.DataFrame) -> None:
    """Print a quick overview of the dataset (columns, types, stats, missing values)."""
    print("Overview of the first 5 rows:")
    print(data.head().to_string())

    print("\nDataset columns and their data types:")
    print(data.info())

    print("\nDescriptive statistics:")
    print(data.describe().to_string())

    print("\nMissing data check:")
    missing_values = data.isnull().sum()
    print(missing_values[missing_values > 0])

    print("\nUnique values summary for categorical columns:")
    categorical_columns = data.select_dtypes(include=["object"]).columns
    for col in categorical_columns:
        unique_values = data[col].unique()
        print(f"- {col}: {len(unique_values)} unique values")
        print(f"  values: {unique_values}")


def rename_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Rename raw dataset columns to clearer, analysis-friendly names."""
    new_column_names = {
        "Entity": "Region",
        "Year": "Conflict_Year",
        "One-sided violence": "One_Sided_Violence_Deaths",
        "Non-state": "Non_State_Actor_Violence",
        "Intrastate": "Intrastate_Conflict_Deaths",
        "Extrasystemic": "Colonial_Conflict_Deaths",
        "Interstate": "Interstate_War_Deaths",
    }
    return data.rename(columns=new_column_names)


def standardize_text_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Lowercase all categorical (text) columns for consistency."""
    categorical_columns = data.select_dtypes(include=["object"]).columns
    data[categorical_columns] = data[categorical_columns].apply(
        lambda col: col.str.lower() if col.dtype == "object" else col
    )
    return data


def check_numeric_ranges(data: pd.DataFrame, numeric_columns: list) -> None:
    """Print min/max ranges for numeric columns to spot anomalies."""
    range_summary = data[numeric_columns].agg(["min", "max"]).transpose()
    print("Checking numerical columns ranges for anomalies:")
    for col, row in range_summary.iterrows():
        print(f"- {col}: Min = {row['min']}, Max = {row['max']}")


def fix_negative_values(data: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Replace any negative values in the given columns with 0."""
    for col in columns:
        negative_mask = data[col] < 0
        if negative_mask.any():
            print(f"Negative values found in {col}. Replacing them with 0.")
            data.loc[negative_mask, col] = 0
        else:
            print(f"No negative values found in {col}.")
    return data


def prepare_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline: rename, standardize, drop unused columns, fix negatives."""
    data = rename_columns(data)
    data = standardize_text_columns(data)

    # 'Colonial_Conflict_Deaths' is dropped because all its values are 0 (no useful signal)
    data = data.drop(columns=["Colonial_Conflict_Deaths"])

    data = fix_negative_values(data, DEATH_COLUMNS)
    return data
