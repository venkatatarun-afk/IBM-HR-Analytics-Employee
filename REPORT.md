
# Employee Attrition Prediction Report

## 1. Problem Statement

The objective of this project is to predict whether
an employee is likely to leave an organization.

## 2. Dataset

Dataset: IBM HR Employee Attrition

Total Records: 1470

Training Records: 1176

Testing Records: 294

Target Variable: Attrition

Yes = 1 (Employee Left)
No = 0 (Employee Stayed)

## 3. Methodology

Three Machine Learning models were implemented:

1. Logistic Regression
2. Random Forest
3. XGBoost

A ColumnTransformer and Pipeline were used for
numerical and categorical preprocessing.

Five-fold stratified cross-validation was used
for model comparison.

Five additional features were created through
feature engineering.

The best model was selected based on ROC-AUC.

The business threshold was selected using
training out-of-fold predictions to target
at least 75% recall.

## 4. Final Results

Selected Model: Logistic Regression

Test ROC-AUC: 0.8171

Test F1 Score: 0.4965

Test Recall: 0.7447

Test Precision: 0.3723

Selected Threshold: 0.4600

Confusion Matrix:

[[188  59]
 [ 12  35]]

## 5. Limitations

The dataset is synthetic and may not represent
real-world employee behaviour.

Predictions do not prove the causes of attrition.

Model performance may differ across organizations.

## 6. Recommendations

Use model insights for aggregate workforce planning.

Investigate employee satisfaction, overtime,
career development and workplace conditions.

Protect employee privacy and check for unfair bias.

Predictions should not be used as the sole basis
for individual employment decisions.

## Conclusion

This project demonstrates a complete Machine
Learning workflow for employee attrition prediction,
including preprocessing, model comparison,
final evaluation, model saving and prediction.
