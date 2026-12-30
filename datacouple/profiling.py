
import pandas as pd


def create_dataset_profile(df):

    # 1. Basic dataset dimensions
    total_rows = df.shape[0]
    total_columns = df.shape[1]
    total_cells = df.size

    # 2. Identify column types
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    boolean_columns = df.select_dtypes(
        include="bool"
    ).columns.tolist()

    # 3. Calculate memory usage of each column
    column_memory = df.memory_usage(
        index=False,
        deep=True
    )

    # 4. Create detailed column overview
    column_overview = pd.DataFrame({

        "Column": df.columns.tolist(),

        "Data Type": [
            str(dtype) for dtype in df.dtypes
        ],

        "Non-Null Values": df.notna().sum().values,

        "Missing Values": df.isna().sum().values,

        "Unique Values": df.nunique().values,

        "Memory (KB)": (
            column_memory / 1024
        ).round(2).values

    })

    # 5. Calculate total memory usage
    total_memory = df.memory_usage(
        index=True,
        deep=True
    ).sum()

    # 6. Return all profiling information
    profile = {

        "rows": total_rows,

        "columns": total_columns,

        "cells": total_cells,

        "numeric_count": len(numeric_columns),

        "categorical_count": len(categorical_columns),

        "boolean_count": len(boolean_columns),

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "boolean_columns": boolean_columns,

        "memory_kb": total_memory / 1024,

        "column_overview": column_overview

    }

    return profile
