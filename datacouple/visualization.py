
import pandas as pd
import plotly.express as px


# 1. Correlation Heatmap
def create_correlation_heatmap(df):

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        return None

    correlation_matrix = numeric_df.corr()

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Feature Correlation Heatmap"
    )

    fig.update_layout(
        height=600,
        xaxis_title="Features",
        yaxis_title="Features"
    )

    return fig


# 2. Histogram
def create_histogram(df, column):

    fig = px.histogram(
        df,
        x=column,
        nbins=30,
        marginal="box",
        title=f"Distribution of {column}",
        labels={column: column},
        opacity=0.8
    )

    fig.update_layout(
        height=500,
        xaxis_title=column,
        yaxis_title="Frequency",
        bargap=0.1
    )

    return fig


# 3. Box Plot
def create_box_plot(df, column):

    fig = px.box(
        df,
        y=column,
        points="outliers",
        title=f"Box Plot of {column}"
    )

    fig.update_layout(
        height=500,
        yaxis_title=column
    )

    return fig


# 4. Scatter Plot
def create_scatter_plot(df, x_column, y_column):

    fig = px.scatter(
        df,
        x=x_column,
        y=y_column,
        title=f"{y_column} vs {x_column}",
        opacity=0.8
    )

    fig.update_layout(
        height=500,
        xaxis_title=x_column,
        yaxis_title=y_column
    )

    return fig
