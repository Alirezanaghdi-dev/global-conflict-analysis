"""Configuration module for the Global Conflict Data Analysis project.

Defines file paths (aligned with the project directory structure) and
shared column lists used across the pipeline.
"""

DATA_FILE = "../data/conflict_data.csv"
MODEL_OUTPUT_PATH = "../artifact/models/best_model.pkl"
PLOTS_DIR = "../artifact/plots"

# Columns that hold death counts for each conflict type, plus the year column.
# Kept together because the original analysis groups/aggregates them as one set.
DEATH_COLUMNS = [
    "Conflict_Year",
    "One_Sided_Violence_Deaths",
    "Non_State_Actor_Violence",
    "Intrastate_Conflict_Deaths",
    "Interstate_War_Deaths",
]

# Same as DEATH_COLUMNS but without the year column, for aggregations where
# summing the year itself would not make sense (e.g. regional totals).
DEATH_ONLY_COLUMNS = [col for col in DEATH_COLUMNS if col != "Conflict_Year"]
