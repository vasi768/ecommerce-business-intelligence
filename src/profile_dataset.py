
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100_000

summary = []
missing_reports = []

csv_files = sorted(DATA_DIR.glob("*.csv"))

print("=" * 65)
print("       E-COMMERCE DATA QUALITY & PROFILING REPORT")
print("=" * 65)

if not csv_files:
    raise FileNotFoundError("No CSV files found in data/raw!")

for file in csv_files:

    print(f"\nAnalyzing: {file.name}")

    total_rows = 0
    missing_counts = None
    columns = []
    data_types = {}

    # Process large datasets in chunks
    for chunk in pd.read_csv(
        file,
        chunksize=CHUNK_SIZE,
        encoding="utf-8"
    ):

        if not columns:
            columns = chunk.columns.tolist()
            data_types = chunk.dtypes.astype(str).to_dict()

            missing_counts = pd.Series(
                0,
                index=columns,
                dtype="int64"
            )

        total_rows += len(chunk)

        missing_counts += chunk.isna().sum()

    total_columns = len(columns)
    total_missing = int(missing_counts.sum())

    file_size_mb = file.stat().st_size / (1024 * 1024)

    summary.append({
        "dataset": file.name,
        "rows": total_rows,
        "columns": total_columns,
        "missing_values": total_missing,
        "missing_percentage": round(
            total_missing / (total_rows * total_columns) * 100, 2
        ) if total_rows and total_columns else 0,
        "file_size_mb": round(file_size_mb, 2)
    })

    for column in columns:

        missing = int(missing_counts[column])

        missing_reports.append({
            "dataset": file.name,
            "column": column,
            "data_type": data_types[column],
            "missing_values": missing,
            "missing_percentage": round(
                missing / total_rows * 100, 2
            ) if total_rows else 0
        })

    print(f"Rows          : {total_rows:,}")
    print(f"Columns       : {total_columns}")
    print(f"Missing values: {total_missing:,}")
    print(f"File size     : {file_size_mb:.2f} MB")

# Generate reports
summary_df = pd.DataFrame(summary)
missing_df = pd.DataFrame(missing_reports)

summary_path = REPORT_DIR / "data_profile_summary.csv"
missing_path = REPORT_DIR / "missing_values_report.csv"

summary_df.to_csv(summary_path, index=False)
missing_df.to_csv(missing_path, index=False)

print("\n" + "=" * 65)
print("DATA PROFILING COMPLETED")
print("=" * 65)

print("\nDataset Summary:")
print(summary_df.to_string(index=False))

print("\nReports saved:")
print(summary_path)
print(missing_path)
