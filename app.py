import streamlit as st
import pandas as pd
from io import BytesIO

from datacouple.profiling import create_dataset_profile
from datacouple.statistics import generate_statistical_summary
from datacouple.visualization import (
    create_correlation_heatmap,
    create_histogram,
    create_box_plot,
    create_scatter_plot
)
from datacouple.cleaning import (
    get_missing_values_summary,
    handle_missing_values,
    remove_duplicates,
    detect_outliers_iqr,
    handle_outliers,
    scale_numeric_columns
)



# 1. Configure the application
st.set_page_config(
    page_title="DataCouple",
    page_icon="📊",
    layout="wide"
)

# 2. Store uploaded data in Streamlit session
if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "file_name" not in st.session_state:
    st.session_state.file_name = None


# 3. Sidebar navigation
st.sidebar.title("📊 DataCouple")
st.sidebar.caption("Your data analysis workspace")

st.sidebar.divider()

selected_page = st.sidebar.radio(
    "Navigation",
    ["Home", "Upload Dataset", "Data Insights", "Clean Dataset"]
)

st.sidebar.divider()

# Show dataset status in sidebar
if st.session_state.dataset is not None:
    st.sidebar.success("Dataset loaded!")
    st.sidebar.caption(st.session_state.file_name)
else:
    st.sidebar.info("No dataset uploaded yet.")


# 4. Home Page
if selected_page == "Home":

    st.title("📊 DataCouple")
    st.subheader("Your Personal Data Analysis Companion")

    st.write(
        "Upload, explore, analyze and clean your datasets "
        "with the power of Python."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Core Language", "Python")

    with col2:
        st.metric("Data Analysis", "Pandas + NumPy")

    with col3:
        st.metric("Visualization", "Plotly")

    st.divider()

    st.header("What can DataCouple do?")

    st.markdown("""
    - 📁 Upload CSV datasets
    - 🔍 Explore dataset structure
    - ❌ Detect missing values
    - 🔁 Find duplicate records
    - 📈 Generate statistical summaries
    - 📊 Visualize correlations and distributions
    - 🧹 Clean datasets
    - 📥 Download cleaned datasets
    """)

    if st.session_state.dataset is not None:
        st.success(
            f"Currently loaded: {st.session_state.file_name}"
        )
    else:
        st.info("Start by uploading a CSV dataset!")


# 5. Upload Dataset Page
elif selected_page == "Upload Dataset":

    st.title("📁 Upload Dataset")

    st.write(
        "Choose a CSV file from your computer "
        "to begin your data analysis."
    )

    uploaded_file = st.file_uploader(
        "Select your CSV file",
        type=["csv"],
        help="Only CSV files are accepted.",
        key="csv_uploader"
    )

    # Read uploaded CSV
    if uploaded_file is not None:

        try:

            df = pd.read_csv(
                BytesIO(uploaded_file.getvalue())
            )

            # Save data for other pages
            st.session_state.dataset = df
            st.session_state.file_name = uploaded_file.name
            st.session_state.cleaned_dataset = df.copy()

            st.success("CSV uploaded and read successfully!")

            st.write("### Dataset Information")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Rows", f"{df.shape[0]:,}")

            with col2:
                st.metric("Columns", f"{df.shape[1]:,}")

            with col3:
                st.metric(
                    "File Size",
                    f"{uploaded_file.size / 1024:.2f} KB"
                )

            st.write("**Uploaded file:**", uploaded_file.name)

            if df.empty:
                st.warning("Your CSV contains no data rows.")
            else:
                st.write("### First 5 Records")
                st.dataframe(
                    df.head(),
                    use_container_width=True
                )

        except pd.errors.EmptyDataError:

            st.error("The uploaded CSV file is empty.")

        except pd.errors.ParserError:

            st.error(
                "Unable to parse this CSV. "
                "Please check its formatting."
            )

        except UnicodeDecodeError:

            st.error(
                "Encoding problem. Please save your CSV "
                "using UTF-8 encoding and try again."
            )

        except Exception as error:

            st.error(f"Something went wrong: {error}")

    # Show previously loaded dataset
    elif st.session_state.dataset is not None:

        st.success(
            f"Previously loaded: {st.session_state.file_name}"
        )

        st.info("Upload another CSV to replace the current dataset.")


# 6. Data Insights Page

elif selected_page == "Data Insights":

    st.title("📊 Dataset Insights")

    # Check whether a dataset has been uploaded
    if st.session_state.dataset is None:

        st.warning("Please upload a CSV dataset first.")

    else:

        # Retrieve uploaded dataset
        df = st.session_state.dataset

        # Generate dataset profile
        profile = create_dataset_profile(df)

        st.success(
            f"Analyzing: {st.session_state.file_name}"
        )

        st.divider()

        # SECTION 1: Dataset summary
        st.header("📋 Dataset Summary")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Rows",
                f"{profile['rows']:,}"
            )

        with col2:
            st.metric(
                "Total Columns",
                f"{profile['columns']:,}"
            )

        with col3:
            st.metric(
                "Total Cells",
                f"{profile['cells']:,}"
            )

        with col4:
            st.metric(
                "Memory Usage",
                f"{profile['memory_kb']:.2f} KB"
            )

        st.divider()

        # SECTION 2: Column type distribution
        st.header("🔢 Column Categories")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Numeric Columns",
                profile["numeric_count"]
            )

        with col2:
            st.metric(
                "Text / Categorical Columns",
                profile["categorical_count"]
            )

        with col3:
            st.metric(
                "Boolean Columns",
                profile["boolean_count"]
            )

        st.divider()

        # SECTION 3: Detailed column overview
        st.header("🔍 Column Overview")

        st.dataframe(
            profile["column_overview"],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Non-null values are populated cells. "
            "Unique values exclude missing values."
        )
         
        st.divider()

        # SECTION 4: Column names
        st.header("📝 Column Names")

        st.write(list(df.columns))

        st.divider()

        # SECTION 5: Dataset preview
        st.header("👀 Dataset Preview")

        with st.expander("View First 10 Rows"):

            st.dataframe(
                df.head(10),
                use_container_width=True
            )

        with st.expander("View Last 5 Rows"):

            st.dataframe(
                df.tail(5),
                use_container_width=True
            )

        # SECTION 6: Statistical Analysis
        st.divider()

        st.header("📈 Statistical Analysis")

        summary_df = generate_statistical_summary(df)

        if summary_df.empty:
            st.info(
                "No numerical columns available "
                "for statistical analysis."
            )
        else:
            st.write(
                "Descriptive statistics for all "
                "numerical columns."
            )

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )



        # SECTION 7: Data Visualization
        st.divider()

        st.header("📊 Exploratory Data Visualization")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if len(numeric_columns) == 0:

            st.info(
                "No numerical columns available "
                "for visualization."
            )

        else:

            # 1. Correlation Heatmap
            st.subheader("🔥 Correlation Heatmap")

            if len(numeric_columns) >= 2:

                heatmap = create_correlation_heatmap(df)

                st.plotly_chart(
                    heatmap,
                    use_container_width=True
                )

            else:
                st.info(
                    "At least two numerical columns "
                    "are required for correlation analysis."
                )

            st.divider()

            # 2. Histogram
            st.subheader("📊 Histogram")

            histogram_column = st.selectbox(
                "Select column for Histogram",
                numeric_columns,
                key="histogram_column"
            )

            histogram = create_histogram(
                df,
                histogram_column
            )

            st.plotly_chart(
                histogram,
                use_container_width=True
            )

            st.divider()

            # 3. Box Plot
            st.subheader("📦 Box Plot")

            box_column = st.selectbox(
                "Select column for Box Plot",
                numeric_columns,
                key="box_column"
            )

            box_plot = create_box_plot(
                df,
                box_column
            )

            st.plotly_chart(
                box_plot,
                use_container_width=True
            )

            st.divider()

            # 4. Scatter Plot
            st.subheader("🔵 Scatter Plot")

            if len(numeric_columns) >= 2:

                col1, col2 = st.columns(2)

                with col1:
                    x_column = st.selectbox(
                        "Select X-axis",
                        numeric_columns,
                        index=0,
                        key="scatter_x"
                    )

                with col2:
                    y_column = st.selectbox(
                        "Select Y-axis",
                        numeric_columns,
                        index=1,
                        key="scatter_y"
                    )

                scatter_plot = create_scatter_plot(
                    df,
                    x_column,
                    y_column
                )

                st.plotly_chart(
                    scatter_plot,
                    use_container_width=True
                )

            else:
                st.info(
                    "At least two numerical columns "
                    "are required for a scatter plot."
                )


# 8. Clean Dataset Page
elif selected_page == "Clean Dataset":

    st.title("🧹 Data Cleaning Workspace")

    if st.session_state.dataset is None:

        st.warning("Please upload a CSV dataset first.")

    else:

        # Initialize independent working copy
        if "cleaned_dataset" not in st.session_state:
            st.session_state.cleaned_dataset = (
                st.session_state.dataset.copy()
            )

        df = st.session_state.cleaned_dataset

        st.success(
            f"Cleaning: {st.session_state.file_name}"
        )

        # Dataset overview
        st.header("📋 Cleaning Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric("Duplicate Rows", df.duplicated().sum())

        st.divider()

        # 1. Missing Values
        st.header("❌ Missing Value Analysis")

        missing_summary = get_missing_values_summary(df)

        st.dataframe(
            missing_summary,
            use_container_width=True,
            hide_index=True
        )

        missing_columns = df.columns[
            df.isna().any()
        ].tolist()

        if missing_columns:

            selected_columns = st.multiselect(
                "Select columns for missing-value treatment",
                missing_columns,
                key="missing_columns"
            )

            strategy = st.selectbox(
                "Choose treatment method",
                [
                    "Mean",
                    "Median",
                    "Mode",
                    "Drop Rows",
                    "Drop Columns"
                ],
                key="missing_strategy"
            )

            if st.button("Apply Missing Value Treatment"):

                if selected_columns:

                    st.session_state.cleaned_dataset = (
                        handle_missing_values(
                            df,
                            selected_columns,
                            strategy
                        )
                    )

                    st.success("Missing-value treatment applied!")
                    st.rerun()

                else:
                    st.warning("Select at least one column.")

        else:
            st.success("No missing values detected!")

        st.divider()

        # 2. Duplicate Removal
        st.header("🔁 Duplicate Records")

        duplicate_count = df.duplicated().sum()

        st.write(
            f"Duplicate rows detected: {duplicate_count}"
        )

        if st.button("Remove Duplicate Rows"):

            st.session_state.cleaned_dataset = (
                remove_duplicates(df)
            )

            st.success("Duplicate rows removed!")
            st.rerun()

        st.divider()

        # 3. Outlier Detection
        st.header("📦 Outlier Detection (IQR Method)")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            outlier_column = st.selectbox(
                "Select numerical column",
                numeric_columns,
                key="outlier_column"
            )

            count, lower, upper = detect_outliers_iqr(
                df,
                outlier_column
            )

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Outliers Detected", count)

            with col2:
                st.metric(
                    "Lower Bound",
                    f"{lower:.3f}" if pd.notna(lower) else "N/A"
                )

            with col3:
                st.metric(
                    "Upper Bound",
                    f"{upper:.3f}" if pd.notna(upper) else "N/A"
                )

            outlier_method = st.selectbox(
                "Choose outlier treatment",
                ["Cap", "Remove"],
                key="outlier_method"
            )

            if st.button("Apply Outlier Treatment"):

                st.session_state.cleaned_dataset = (
                    handle_outliers(
                        df,
                        outlier_column,
                        outlier_method
                    )
                )

                st.success("Outlier treatment applied!")
                st.rerun()

        else:
            st.info("No numerical columns available.")

        st.divider()

        # 4. Scaling
        st.header("⚖️ Feature Scaling")

        if numeric_columns:

            scaling_columns = st.multiselect(
                "Select columns to scale",
                numeric_columns,
                key="scaling_columns"
            )

            scaling_method = st.selectbox(
                "Choose scaling method",
                [
                    "Min-Max Scaling",
                    "Standardization"
                ],
                key="scaling_method"
            )

            if st.button("Apply Scaling"):

                if scaling_columns:

                    st.session_state.cleaned_dataset = (
                        scale_numeric_columns(
                            df,
                            scaling_columns,
                            scaling_method
                        )
                    )

                    st.success("Feature scaling applied!")
                    st.rerun()

                else:
                    st.warning("Select numerical columns first.")

        else:
            st.info("No numerical columns available for scaling.")

        st.divider()

        # 5. Final Dataset
        st.header("👀 Cleaned Dataset Preview")

        st.dataframe(
            st.session_state.cleaned_dataset,
            use_container_width=True,
            hide_index=True
        )

        # Download cleaned dataset
        csv_data = st.session_state.cleaned_dataset.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📥 Download Cleaned CSV",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

        # Reset cleaning operations
        if st.button("🔄 Reset to Original Dataset"):

            st.session_state.cleaned_dataset = (
                st.session_state.dataset.copy()
            )

            st.success("Dataset restored to original!")
            st.rerun()

