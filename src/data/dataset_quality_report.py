import pandas as pd
from pathlib import Path

DATA_DIR = Path("data/raw")
REPORT_DIR = Path("reports/analysis")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(DATA_DIR.glob("*.csv"))

columns = [
    "Dataset",
    "Rows",
    "Columns",
    "Missing Values",
    "Missing %",
    "Duplicate Rows",
    "Memory (MB)",
]

report = []

for file in files:

    print(f"Analysing: {file.name}")

    df = pd.read_csv(file)

    total_cells = df.size
    missing = int(df.isnull().sum().sum())

    missing_percentage = (missing / total_cells) * 100 if total_cells > 0 else 0

    report.append(
        {
            "Dataset": file.stem,
            "Rows": df.shape[0],
            "Columns": df.shape[1],
            "Missing Values": missing,
            "Missing %": round(missing_percentage, 2),
            "Duplicate Rows": int(df.duplicated().sum()),
            "Memory (MB)": round(df.memory_usage(deep=True).sum() / (1024**2), 2),
        }
    )

result = pd.DataFrame(report, columns=columns)

print("\n" + "=" * 100)
print("MARKETMIND AI - DATA QUALITY REPORT")
print("=" * 100)

print(result.to_string(index=False))

print("\n" + "=" * 100)
print("DATASET SUMMARY")
print("=" * 100)

print("TOTAL DATASETS:", len(result))
print("TOTAL ROWS:", result["Rows"].sum())
print("TOTAL MISSING VALUES:", result["Missing Values"].sum())
print("TOTAL DUPLICATES:", result["Duplicate Rows"].sum())

output_file = REPORT_DIR / "dataset_quality_report.csv"

result.to_csv(output_file, index=False)

print("\nReport saved successfully!")
print("Location:", output_file)
