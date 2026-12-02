import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = "data/titanic_cleaned.csv"
OUTPUT_DIR = "outputs"
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")

os.makedirs(CHART_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# Load the cleaned Task 1 dataset
df = pd.read_csv(DATA_PATH)
df.columns = (
    df.columns.str.strip().str.lower()
    .str.replace(" ", "_", regex=False)
)

print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nFirst five rows:\n", df.head())
print("\nColumn information:")
df.info()
print("\nMissing values:\n", df.isnull().sum())

# Descriptive statistics
stats = df.describe(include="all").T
stats.to_csv(os.path.join(OUTPUT_DIR, "statistical_summary.csv"))
print("\n========== STATISTICAL SUMMARY ==========\n", stats)

insights = []
outlier_results = {}

# Survival analysis
if "survived" in df.columns:
    survival_rate = df["survived"].mean() * 100
    counts = df["survived"].value_counts().sort_index()
    insights.append(f"Overall survival rate: {survival_rate:.2f}%.")
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="survived")
    plt.title("Passenger Survival Distribution")
    plt.xlabel("Survival (0 = No, 1 = Yes)")
    plt.ylabel("Number of Passengers")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/01_survival_distribution.png", dpi=150)
    plt.close()

# Gender survival comparison
if {"sex", "survived"}.issubset(df.columns):
    rates = df.groupby("sex")["survived"].mean() * 100
    best = rates.idxmax()
    insights.append(
        f"{best} passengers had the highest observed survival rate "
        f"({rates.max():.2f}%)."
    )
    plt.figure(figsize=(7, 5))
    sns.barplot(data=df, x="sex", y="survived", errorbar=None)
    plt.title("Survival Rate by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Survival Rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/02_gender_survival.png", dpi=150)
    plt.close()

# Passenger class survival comparison
if {"pclass", "survived"}.issubset(df.columns):
    rates = df.groupby("pclass")["survived"].mean() * 100
    best = rates.idxmax()
    insights.append(
        f"Passenger class {best} had the highest observed survival rate "
        f"({rates.max():.2f}%)."
    )
    plt.figure(figsize=(7, 5))
    sns.barplot(data=df, x="pclass", y="survived", errorbar=None)
    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/03_class_survival.png", dpi=150)
    plt.close()

# Age distribution
if "age" in df.columns:
    age_mean = df["age"].mean()
    insights.append(f"Average passenger age: {age_mean:.2f} years.")
    plt.figure(figsize=(8, 5))
    sns.histplot(df["age"].dropna(), bins=30, kde=True)
    plt.title("Passenger Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/04_age_distribution.png", dpi=150)
    plt.close()

# Fare distribution
if "fare" in df.columns:
    fare_mean = df["fare"].mean()
    insights.append(f"Average passenger fare: {fare_mean:.2f}.")
    plt.figure(figsize=(8, 5))
    sns.histplot(df["fare"].dropna(), bins=30, kde=True)
    plt.title("Passenger Fare Distribution")
    plt.xlabel("Fare")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/05_fare_distribution.png", dpi=150)
    plt.close()

# Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)
if numeric_df.shape[1] >= 2:
    corr = numeric_df.corr()
    plt.figure(figsize=(10, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numerical Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/06_correlation_heatmap.png", dpi=150)
    plt.close()

# IQR outlier analysis for age and fare
for column in ["age", "fare"]:
    if column in df.columns:
        values = df[column].dropna()
        if len(values):
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((values < lower) | (values > upper)).sum())
            outlier_results[column] = {
                "count": count,
                "lower_bound": round(float(lower), 2),
                "upper_bound": round(float(upper), 2),
            }

# Write report using actual results
with open(os.path.join(OUTPUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write("SWYNEX - TASK 2: EXPLORATORY DATA ANALYSIS\n")
    f.write("=" * 48 + "\n")
    f.write(f"Rows: {df.shape[0]}\nColumns: {df.shape[1]}\n\n")
    f.write("KEY INSIGHTS\n")
    f.write("-" * 30 + "\n")
    for i, insight in enumerate(insights, 1):
        f.write(f"{i}. {insight}\n")
    f.write("\nOUTLIER ANALYSIS (IQR METHOD)\n")
    f.write("-" * 30 + "\n")
    for col, result in outlier_results.items():
        f.write(
            f"{col}: {result['count']} potential outliers; "
            f"bounds = {result['lower_bound']} to {result['upper_bound']}\n"
        )
    f.write(
        "\nInterpretation note: IQR flags unusual values for review; "
        "it does not automatically mean the values are errors.\n"
    )

print("\n========== KEY INSIGHTS ==========")
for i, insight in enumerate(insights, 1):
    print(f"{i}. {insight}")

print("\nOutlier results:", outlier_results)
print("\nEDA completed. Check outputs/ for reports and charts.")
