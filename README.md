# SWYNEX – Task 2: Exploratory Data Analysis

This project performs exploratory data analysis on the cleaned Titanic dataset from Task 1.

## Before running
1. Copy your cleaned CSV file from Task 1.
2. Place it in the `data` folder.
3. Rename it to **`titanic_cleaned.csv`**.
4. Confirm that the dataset has the expected Titanic columns where available:
   `survived`, `sex`, `pclass`, `age`, and `fare`.

The script standardizes spaces and capitalization in column names. If your Task 1 file uses different column names, update the corresponding names in `main.py`.

## Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Setup

Open a terminal in this folder and run:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Outputs
The script creates:
- `outputs/statistical_summary.csv` – descriptive statistics
- `outputs/eda_summary.txt` – key insights and IQR outlier summary
- `outputs/charts/` – charts for survival, gender, passenger class, age, fare and correlation

## Analysis topics
1. Dataset overview and missing values
2. Descriptive statistics
3. Survival distribution
4. Gender-based survival comparison
5. Passenger-class survival comparison
6. Age and fare distributions
7. Numerical correlation
8. Potential outlier detection using the IQR method

## Important
The five insight statements are calculated from the actual CSV when the script runs. Do not submit sample or invented percentages. Review the generated report and explain what the results mean.

SWYNEX Internship – Task 2
