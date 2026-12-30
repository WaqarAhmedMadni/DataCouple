
import pandas as pd
import numpy as np


# 1. Missing Value Summary
def get_missing_values_summary(df):

    summary = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values,
        "Missing Percentage": (
            df.isna().mean().values * 100
        ).round(2)
    })

    return summary


# 2. Fill or Remove Missing Values
def handle_missing_values(df, columns, strategy):

    cleaned_df = df.copy()

    if strategy == "Mean":
        for column in columns:
            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                mean_value = cleaned_df[column].mean()
                cleaned_df[column] = cleaned_df[column].fillna(
                    mean_value
                )

    elif strategy == "Median":
        for column in columns:
            if pd.api.types.is_numeric_dtype(cleaned_df[column]):
                median_value = cleaned_df[column].median()
                cleaned_df[column] = cleaned_df[column].fillna(
                    median_value
                )

    elif strategy == "Mode":
        for column in columns:
            modes = cleaned_df[column].mode(dropna=True)

            if not modes.empty:
                cleaned_df[column] = cleaned_df[column].fillna(
                    modes.iloc[0]
                )

    elif strategy == "Drop Rows":
        cleaned_df = cleaned_df.dropna(subset=columns)

    elif strategy == "Drop Columns":
        cleaned_df = cleaned_df.drop(columns=columns)

    return cleaned_df


# 3. Remove Duplicate Rows
def remove_duplicates(df):

    cleaned_df = df.copy()

    cleaned_df = cleaned_df.drop_duplicates()

    return cleaned_df


# 4. Detect Outliers Using IQR
def detect_outliers_iqr(df, column):

    series = df[column].dropna()

    if series.empty:
        return 0, np.nan, np.nan

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = (
        (df[column] < lower_bound) |
        (df[column] > upper_bound)
    ).sum()

    return int(outliers), lower_bound, upper_bound


# 5. Handle Outliers
def handle_outliers(df, column, method):

    cleaned_df = df.copy()

    outliers, lower, upper = detect_outliers_iqr(
        cleaned_df, column
    )

    if outliers == 0:
        return cleaned_df

    if method == "Remove":
        cleaned_df = cleaned_df[
            cleaned_df[column].between(lower, upper) |
            cleaned_df[column].isna()
        ]

    elif method == "Cap":
        cleaned_df[column] = cleaned_df[column].clip(
            lower=lower,
            upper=upper
        )

    return cleaned_df


# 6. Normalize or Standardize Numerical Columns
def scale_numeric_columns(df, columns, method):

    cleaned_df = df.copy()

    for column in columns:

        if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
            continue

        if method == "Min-Max Scaling":

            minimum = cleaned_df[column].min()
            maximum = cleaned_df[column].max()

            denominator = maximum - minimum

            if denominator != 0:
                cleaned_df[column] = (
                    cleaned_df[column] - minimum
                ) / denominator

            else:
                cleaned_df[column] = 0.0

        elif method == "Standardization":

            mean = cleaned_df[column].mean()
            std = cleaned_df[column].std()

            if pd.notna(std) and std != 0:
                cleaned_df[column] = (
                    cleaned_df[column] - mean
                ) / std

            else:
                cleaned_df[column] = 0.0

    return cleaned_df
