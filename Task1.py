
# ==========================================================
# TASK 1: DATA AND EDA
# PROJECT: IBM HR EMPLOYEE ATTRITION
# ==========================================================

# 1. Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# 2. Load Dataset

df = pd.read_csv(
    "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

print("Dataset Loaded Successfully!")

print("\nDataset Shape:")
print(df.shape)


# 3. Separate Features and Target

X = df.drop("Attrition", axis=1)
y = df["Attrition"]


# 4. Split Dataset Immediately (80/20)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# 5. Create Training Data for EDA

train_df = X_train.copy()
train_df["Attrition"] = y_train


# ==========================================================
# DATA INSPECTION (TRAINING DATA ONLY)
# ==========================================================

# 6. Check First Five Rows

print("\nFirst Five Rows:")
print(train_df.head())


# 7. Check Column Names

print("\nColumn Names:")
print(train_df.columns.tolist())


# 8. Check Data Types

print("\nData Types:")
print(train_df.dtypes)


# 9. Check Missing Values

print("\nMissing Values:")
print(train_df.isnull().sum())


# 10. Check Duplicate Records

print("\nDuplicate Records:")
print(train_df.duplicated().sum())


# 11. Check Class Balance

print("\nAttrition Class Balance:")
print(train_df["Attrition"].value_counts())

print("\nAttrition Percentage:")
print(
    train_df["Attrition"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# 12. Statistical Summary

print("\nStatistical Summary:")
print(train_df.describe())


# ==========================================================
# EXPLORATORY DATA ANALYSIS (5 CHARTS)
# ==========================================================


# CHART 1: Attrition Class Distribution

plt.figure(figsize=(7, 5))

attrition_counts = train_df["Attrition"].value_counts()

plt.bar(
    attrition_counts.index,
    attrition_counts.values,
    color=["skyblue", "salmon"]
)

plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

plt.tight_layout()
plt.show()


# CHART 2: Attrition Based on OverTime

plt.figure(figsize=(8, 5))

overtime_attrition = pd.crosstab(
    train_df["OverTime"],
    train_df["Attrition"],
    normalize="index"
) * 100

overtime_attrition.plot(
    kind="bar",
    figsize=(8, 5),
    color=["skyblue", "salmon"]
)

plt.title("Attrition Based on Overtime")
plt.xlabel("OverTime")
plt.ylabel("Attrition Percentage (%)")

plt.xticks(rotation=0)
plt.legend(title="Attrition")

plt.tight_layout()
plt.show()


# CHART 3: Attrition Based on Department

plt.figure(figsize=(8, 5))

department_attrition = pd.crosstab(
    train_df["Department"],
    train_df["Attrition"],
    normalize="index"
) * 100

department_attrition.plot(
    kind="bar",
    figsize=(8, 5),
    color=["skyblue", "salmon"]
)

plt.title("Attrition Based on Department")
plt.xlabel("Department")
plt.ylabel("Attrition Percentage (%)")

plt.xticks(rotation=0)
plt.legend(title="Attrition")

plt.tight_layout()
plt.show()


# CHART 4: Monthly Income vs Attrition

plt.figure(figsize=(8, 5))

income_no = train_df[
    train_df["Attrition"] == "No"
]["MonthlyIncome"]

income_yes = train_df[
    train_df["Attrition"] == "Yes"
]["MonthlyIncome"]

plt.boxplot(
    [income_no, income_yes],
    tick_labels=["No Attrition", "Attrition"]
)

plt.title("Monthly Income vs Employee Attrition")
plt.xlabel("Attrition")
plt.ylabel("Monthly Income")

plt.tight_layout()
plt.show()


# CHART 5: Years at Company vs Attrition

plt.figure(figsize=(8, 5))

years_no = train_df[
    train_df["Attrition"] == "No"
]["YearsAtCompany"]

years_yes = train_df[
    train_df["Attrition"] == "Yes"
]["YearsAtCompany"]

plt.boxplot(
    [years_no, years_yes],
    tick_labels=["No Attrition", "Attrition"]
)

plt.title("Years at Company vs Employee Attrition")
plt.xlabel("Attrition")
plt.ylabel("Years at Company")

plt.tight_layout()
plt.show()


# ==========================================================
# END OF EDA
# ==========================================================

print("\nEDA Completed Successfully!")

print("\nFive EDA Charts Generated:")
print("1. Employee Attrition Distribution")
print("2. Attrition Based on OverTime")
print("3. Attrition Based on Department")
print("4. Monthly Income vs Attrition")
print("5. Years at Company vs Attrition")
