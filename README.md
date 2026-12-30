
# DataCouple

A practical workspace for exploring, understanding and preparing tabular datasets.

Built with Python, Streamlit, Pandas, NumPy and Plotly.

## Features

- Upload and preview CSV datasets.
- Inspect dataset structure and column types.
- Analyse missing values and unique values.
- Generate descriptive statistical summaries.
- Visualise data using histograms, box plots,
  scatter plots and correlation heatmaps.
- Handle missing values and duplicate records.
- Detect and treat outliers using the IQR method.
- Apply Min-Max scaling and standardization.
- Download cleaned datasets as CSV files.

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/WaqarAhmedMadni/DataCouple.git
cd DataCouple
```

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Project Structure

```text
DataCouple/
├── app.py
├── assets/
│   └── style.css
├── datacouple/
│   ├── cleaning.py
│   ├── profiling.py
│   ├── statistics.py
│   └── visualization.py
├── data/
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Project Scope

DataCouple currently focuses on CSV-based exploratory
data analysis and basic data preparation.

It is a learning and portfolio project.
