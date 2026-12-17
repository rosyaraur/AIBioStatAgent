'''=========================================================================================
CLINICAL INGESTION & QUALITY CONTROL (QC) SCRIPT
============================================================================================
This script handles the ingestion of clinical dataset files or PostgreSQL database records, 
performs deterministic data quality control (missingness evaluation, IQR outlier detection, 
and missing data dropping), generates correlation heatmaps, and structures summary tables  for
downstream analytical steps.
==========================================================================================='''

# ----------------------------------------------------------------------------------------
# PACKAGE IMPORTS & DESCRIPTIONS
# ----------------------------------------------------------------------------------------

#  Standard Python libraries. Used here for directory creation, path manipulation, reading environment variables, and appending unique timestamps to the repository folders.
import os
from datetime import datetime

#  Python library for data manipulation and analysis.Used extensively here to read CSV/SQL datasets into DataFrames and QC
import pandas as pd

# The foundational package for scientific computing in Python.
import numpy as np

# A low-level graph plotting library in Python.Used here to instantiate the figure, add titles, adjust layouts, and save the final 
# correlation matrix plot to disk as a PNG file.
import matplotlib.pyplot as plt

#  A high-level data visualization library built on top of matplotlib. Used here to quickly generate a highly readable, annotated correlation heatmap matrix.
import seaborn as sns

# A function from SQLAlchemy, the Python SQL toolkit. Used here to establish a secure database connection to a PostgreSQL/Supabase instance 
# if the user selects to pull data from a live database instead of a local CSV.
from sqlalchemy import create_engine
# -------------------------------------------------------------------------------------

# define function LangGraph execution node designed for the automated ingestion and quality control of clinical cohort data

def clinical_ingestion_qc_node(state: dict) -> dict:
    """
    LangGraph execution node that ingests cohort datasets, runs deterministic QC checks 
    (missingness percentages and 1.5x IQR outlier detection), generates feature correlation 
    heatmaps, and outputs standardized metrics for the report synthesis stage.
    """
    print("-> [Data Ingestion & QC] Ingesting and profiling cohort data...")
    
    table_or_path = state.get("dataset_path", "")
    clinical_focus = state.get("clinical_focus", "Advanced Cohort Survival Analysis")
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. Resolve local workspace and output directory paths for tracking runs
    # Data Ingestion: The script resolves file paths and dynamic timestamped directories for the current run. It then imports clinical data by either
    # reading a local CSV file or establishing a connection to a remote PostgreSQL/Supabase database using an environment variable URI (SUPABASE_URI)
    workspace_path = "workspace"
    os.makedirs(workspace_path, exist_ok=True)
    
    repo_path = state.get("reports_repo_path")
    if not repo_path:
        sanitized_name = os.path.splitext(os.path.basename(table_or_path))[0]
        repo_path = os.path.join("reports_repository", f"{sanitized_name}_{run_timestamp}")
    os.makedirs(repo_path, exist_ok=True)

    # 2. Ingest clinical data either from a local CSV file or a PostgreSQL/Supabase database
    if os.path.exists(table_or_path):
        df_clinical = pd.read_csv(table_or_path)
    else:
        supabase_uri = os.getenv("SUPABASE_URI")
        if not supabase_uri:
            raise ValueError(f"Dataset path '{table_or_path}' not found locally and SUPABASE_URI is unset.")
        engine = create_engine(supabase_uri)
        df_clinical = pd.read_sql(table_or_path, engine)

    # 3. Clean and standardize clinical endpoints and drop records with missing critical values
    # Data Cleaning: Once the data is loaded into a Pandas DataFrame, the script standardizes the 'sex' column mapping and drops any records
    # that are missing values in critical endpoint columns, such as 'time', 'status', and 'ph.ecog'. It caches this cleaned dataset locally.
    initial_count = len(df_clinical)
    if 'sex' in df_clinical.columns:
        df_clinical['sex'] = df_clinical['sex'].map({1: 'Male', 2: 'Female'}).fillna(df_clinical['sex'])
    
    critical_cols = [col for col in ['time', 'status', 'ph.ecog'] if col in df_clinical.columns]
    if critical_cols:
        df_clinical = df_clinical.dropna(subset=critical_cols)
    final_count = len(df_clinical)

    # Export the cleaned dataset to the working directory
    clean_dataset_path = os.path.join(workspace_path, "clinical_pipeline_clean.csv")
    df_clinical.to_csv(clean_dataset_path, index=False)

    # 4. Perform pure Python QC profiling for missing values
    # Missingness Profiling: The script calculates the absolute count
    # and percentage of missing values across all remaining features, formatting the results into a Markdown data table.
    missing_stats = df_clinical.isnull().sum()
    missing_pct = (missing_stats / len(df_clinical)) * 100
    missing_df = pd.DataFrame({
        'Feature': missing_stats.index,
        'Missing Count': missing_stats.values,
        'Missing (%)': missing_pct.round(2).values
    })
    missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values(by='Missing (%)', ascending=False)
    
    if missing_df.empty:
        missing_markdown = "*Dataset is 100% complete across all retained features.*"
    else:
        missing_markdown = missing_df.to_markdown(index=False)

    # 5. Perform pure Python QC profiling for outliers using the 1.5x Interquartile Range (IQR) method
    # Outlier Detection: It performs statistical outlier detection on all numeric columns using the 1.5x
    # Interquartile Range (IQR) method, creating a Markdown summary table of any flagged records.
    num_cols = df_clinical.select_dtypes(include=[np.number]).columns
    outlier_records = []
    for col in num_cols:
        q1 = df_clinical[col].quantile(0.25)
        q3 = df_clinical[col].quantile(0.75)
        iqr = q3 - q1
        outliers = df_clinical[(df_clinical[col] < (q1 - 1.5 * iqr)) | (df_clinical[col] > (q3 + 1.5 * iqr))]
        if not outliers.empty:
            outlier_records.append({
                'Feature': col,
                'Outliers Detected': len(outliers),
                'Lower Bound': round(q1 - 1.5 * iqr, 2),
                'Upper Bound': round(q3 + 1.5 * iqr, 2)
            })
            
    outliers_df = pd.DataFrame(outlier_records)
    if outliers_df.empty:
        outlier_markdown = "*No significant outliers detected using the 1.5x IQR method.*"
    else:
        outlier_markdown = outliers_df.to_markdown(index=False)

    # 6. Generate and save the clinical feature correlation matrix heatmap visualization
    # Correlation Visualization: The node computes a correlation matrix of the numeric features
    # and uses the seaborn and matplotlib libraries to generate and save a heatmap visualization as a PNG file.
    qc_plot_path = os.path.join(repo_path, "clinical_correlation_matrix.png")
    if len(num_cols) > 1:
        plt.figure(figsize=(9, 7))
        corr_matrix = df_clinical[num_cols].corr()
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmax=1, vmin=-1, square=True, linewidths=0.5)
        plt.title('Clinical Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(qc_plot_path, dpi=150)
        plt.close()
    else:
        qc_plot_path = ""

    # 7. Synthesize deterministic summary markdown strings for the downstream report synthesizer
    # State Output: Finally, the script compiles the initial and final record counts, the missing data profile, and the
    # outlier profile into a cohesive Markdown summary. It returns a state dictionary containing
    # the paths to the cleaned dataset and generated plot, along with the QC Markdown summary, to be used by downstream analytical nodes.
    qc_summary_markdown = f"""
- **Initial Ingested Records:** {initial_count}
- **Retained Complete Records:** {final_count} (dropped {initial_count - final_count} due to missing endpoints)
- **Evaluated Variables:** {len(df_clinical.columns)}

#### Missing Data Profile
{missing_markdown}

#### Outlier Detection (1.5x IQR)
{outlier_markdown}
""".strip()

    return {
        "dataset_path": clean_dataset_path,
        "reports_repo_path": repo_path,
        "clinical_focus": clinical_focus,
        "qc_summary_markdown": qc_summary_markdown,
        "qc_plot_path": qc_plot_path
    }

# -------------------------------------------------------------------------
# AI USAGE CITATION
# Tool: Gemini
# Prompt: "Evaluate ingestion.py and point out issues that can be improved"
# usage: The suggested improvements helped to improve quality of the project 
# -------------------------------------------------------------------------

