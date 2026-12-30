import numpy as np
import pandas as pd
import pytest

from datacouple.cleaning import (
    detect_outliers_iqr,
    get_missing_values_summary,
    handle_missing_values,
    handle_outliers,
    remove_duplicates,
    scale_numeric_columns,
)
from datacouple.profiling import create_dataset_profile
from datacouple.statistics import generate_statistical_summary
from datacouple.visualization import (
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_scatter_plot,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "age": [20, 21, 22, 22, 23, np.nan, 100],
            "score": [70, 75, 80, 80, 85, 90, 95],
            "group": ["A", "A", "B", "B", "B", None, "C"],
        }
    )


def test_profile_counts_rows_and_columns(sample_df):
    profile = create_dataset_profile(sample_df)
    assert profile["rows"] == 7
    assert profile["columns"] == 3
    assert profile["numeric_count"] == 2
    assert profile["categorical_count"] == 1


def test_statistical_summary_has_numeric_columns(sample_df):
    summary = generate_statistical_summary(sample_df)
    assert set(summary["Column"]) == {"age", "score"}
    assert "Mean" in summary.columns


def test_missing_value_mode_fills_categorical_column(sample_df):
    cleaned = handle_missing_values(sample_df, ["group"], "Mode")
    assert cleaned["group"].isna().sum() == 0
    assert sample_df["group"].isna().sum() == 1


def test_mean_imputation_fills_numeric_column(sample_df):
    cleaned = handle_missing_values(sample_df, ["age"], "Mean")
    assert cleaned["age"].isna().sum() == 0


def test_duplicate_removal(sample_df):
    duplicated = pd.concat([sample_df, sample_df.iloc[[0]]], ignore_index=True)
    cleaned = remove_duplicates(duplicated)
    assert len(cleaned) == len(duplicated) - int(duplicated.duplicated().sum())


def test_iqr_outlier_detection_and_capping(sample_df):
    count, lower, upper = detect_outliers_iqr(sample_df, "age")
    assert count >= 1
    cleaned = handle_outliers(sample_df, "age", "Cap")
    assert cleaned["age"].max() <= upper
    assert cleaned["age"].min() >= lower


def test_scaling_bounds(sample_df):
    cleaned = scale_numeric_columns(sample_df, ["score"], "Min-Max Scaling")
    assert cleaned["score"].min() == 0
    assert cleaned["score"].max() == 1


def test_missing_summary(sample_df):
    summary = get_missing_values_summary(sample_df)
    age_row = summary.loc[summary["Column"] == "age"].iloc[0]
    assert age_row["Missing Values"] == 1


def test_visualizations_return_figures(sample_df):
    assert create_correlation_heatmap(sample_df) is not None
    assert create_histogram(sample_df, "age") is not None
    assert create_box_plot(sample_df, "age") is not None
    assert create_scatter_plot(sample_df, "age", "score") is not None
