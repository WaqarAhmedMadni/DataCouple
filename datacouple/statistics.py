
import pandas as pd
import numpy as np


def generate_statistical_summary(df):

    # Select only numerical columns
    numeric_df = df.select_dtypes(include="number")

    # If no numerical columns exist
    if numeric_df.empty:
        return pd.DataFrame()

    results = []

    # Analyse each numerical column
    for column in numeric_df.columns:

        series = numeric_df[column].dropna()

        # Convert Pandas Series into a NumPy array
        values = series.to_numpy(dtype=float)

        # Handle columns containing only missing values
        if len(values) == 0:

            results.append({
                "Column": column,
                "Count": 0,
                "Mean": np.nan,
                "Median": np.nan,
                "Mode": "No data",
                "Std Dev": np.nan,
                "Variance": np.nan,
                "Minimum": np.nan,
                "Q1": np.nan,
                "Q3": np.nan,
                "Maximum": np.nan,
                "Range": np.nan,
                "IQR": np.nan,
                "Skewness": np.nan
            })

            continue

        # Calculate mode
        frequency = series.value_counts()
        highest_frequency = frequency.max()

        modes = frequency[
            frequency == highest_frequency
        ].index.tolist()

        if highest_frequency == 1:
            mode = "No repeated value"
        else:
            mode = ", ".join(str(x) for x in modes)

        # Calculate quartiles using NumPy
        q1 = np.percentile(values, 25)
        q3 = np.percentile(values, 75)

        # Calculate minimum and maximum
        minimum = np.min(values)
        maximum = np.max(values)

        # Store all statistics
        results.append({

            "Column": column,

            "Count": len(values),

            "Mean": np.mean(values),

            "Median": np.median(values),

            "Mode": mode,

            "Std Dev": np.std(values, ddof=1)
                if len(values) > 1 else np.nan,

            "Variance": np.var(values, ddof=1)
                if len(values) > 1 else np.nan,

            "Minimum": minimum,

            "Q1": q1,

            "Q3": q3,

            "Maximum": maximum,

            "Range": maximum - minimum,

            "IQR": q3 - q1,

            "Skewness": series.skew()

        })

    # Convert results into a DataFrame
    summary_df = pd.DataFrame(results)

    return summary_df.round(3)
