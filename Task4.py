
# ============================================================
# WEEK 2 - DAY 5
# TASK 4: FINAL PREDICTIONS AND REPORT
# IBM HR EMPLOYEE ATTRITION PREDICTION
# ============================================================

import os
import warnings
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier

from feature_engineering import add_hr_features

warnings.filterwarnings("ignore")


# ============================================================
# 1. CREATE FOLDERS
# ============================================================

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("data", exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\nLoading IBM HR Dataset...")

df = pd.read_csv(
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

print("\nDataset Shape:", df.shape)

print("\nFirst Five Rows:")
print(df.head())


# ============================================================
# 3. PREPARE TARGET
# ============================================================

df["Attrition"] = df["Attrition"].map({
    "Yes": 1,
    "No": 0
})

X = df.drop(
    columns=["Attrition", "EmployeeNumber"],
    errors="ignore"
)

y = df["Attrition"]


# ============================================================
# 4. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y

)

print("\nTraining Shape:", X_train.shape)

print("Testing Shape:", X_test.shape)


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

X_train = add_hr_features(X_train)

X_test = add_hr_features(X_test)


# ============================================================
# 6. PREPROCESSING
# ============================================================

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()


numeric_transformer = Pipeline(steps=[

    ("imputer",
     SimpleImputer(strategy="median")),

    ("scaler",
     StandardScaler())

])


categorical_transformer = Pipeline(steps=[

    ("imputer",
     SimpleImputer(strategy="most_frequent")),

    ("encoder",
     OneHotEncoder(handle_unknown="ignore"))

])


preprocessor = ColumnTransformer(

    transformers=[

        ("num",
         numeric_transformer,
         numeric_features),

        ("cat",
         categorical_transformer,
         categorical_features)

    ]

)


# ============================================================
# 7. CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(

    n_splits=5,
    shuffle=True,
    random_state=42

)


# ============================================================
# 8. CLASS IMBALANCE
# ============================================================

negative = (y_train == 0).sum()

positive = (y_train == 1).sum()

scale_pos_weight = negative / positive

print("\nClass Imbalance")

print("Stayed:", negative)

print("Left:", positive)


# ============================================================
# 9. DEFINE MODELS
# ============================================================

models = {

    "Logistic Regression": Pipeline(steps=[

        ("preprocessor", preprocessor),

        ("model", LogisticRegression(

            max_iter=2000,
            class_weight="balanced"

        ))

    ]),


    "Random Forest": Pipeline(steps=[

        ("preprocessor", preprocessor),

        ("model", RandomForestClassifier(

            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1

        ))

    ]),


    "XGBoost": Pipeline(steps=[

        ("preprocessor", preprocessor),

        ("model", XGBClassifier(

            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1

        ))

    ])

}


# ============================================================
# 10. MODEL COMPARISON
# ============================================================

comparison = []

oof_probabilities = {}


for name, model in models.items():

    print("\nEvaluating:", name)

    probabilities = cross_val_predict(

        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1

    )[:, 1]


    predictions = (
        probabilities >= 0.5
    ).astype(int)


    auc = roc_auc_score(
        y_train,
        probabilities
    )

    f1 = f1_score(
        y_train,
        predictions
    )


    oof_probabilities[name] = probabilities


    comparison.append({

        "Model": name,
        "CV ROC-AUC": auc,
        "CV F1": f1

    })


comparison_df = pd.DataFrame(comparison)

print("\nMODEL COMPARISON")

print(comparison_df.round(4))


comparison_df.to_csv(
    "results/model_comparison.csv",
    index=False
)


# ============================================================
# 11. SELECT BEST MODEL
# ============================================================

best_model_name = comparison_df.loc[

    comparison_df["CV ROC-AUC"].idxmax(),

    "Model"

]

best_model = models[best_model_name]

print("\nSelected Model:", best_model_name)


# ============================================================
# 12. SELECT BUSINESS THRESHOLD
# TARGET RECALL = 75%
# ============================================================

probabilities = oof_probabilities[best_model_name]

threshold_results = []


for threshold in np.arange(0.05, 0.96, 0.01):

    predictions = (
        probabilities >= threshold
    ).astype(int)


    recall = recall_score(
        y_train,
        predictions,
        zero_division=0
    )


    precision = precision_score(
        y_train,
        predictions,
        zero_division=0
    )


    f1 = f1_score(
        y_train,
        predictions,
        zero_division=0
    )


    threshold_results.append({

        "Threshold": threshold,
        "Recall": recall,
        "Precision": precision,
        "F1": f1

    })


threshold_df = pd.DataFrame(threshold_results)


valid_thresholds = threshold_df[

    threshold_df["Recall"] >= 0.75

]


if valid_thresholds.empty:

    raise ValueError(
        "75% recall target could not be achieved."
    )


selected_threshold = valid_thresholds[

    "Threshold"

].max()


print("\nSelected Threshold:", selected_threshold)


threshold_df.to_csv(
    "results/threshold_results.csv",
    index=False
)


# ============================================================
# 13. THRESHOLD VISUALIZATION
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    label="Recall",
    color="blue"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    label="Precision",
    color="orange"
)

plt.axhline(
    0.75,
    color="red",
    linestyle="--",
    label="75% Recall Target"
)

plt.axvline(
    selected_threshold,
    color="green",
    linestyle="--",
    label="Selected Threshold"
)

plt.xlabel("Threshold")
plt.ylabel("Score")

plt.title("Business Threshold Selection")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "results/threshold_chart.png",
    dpi=300
)

plt.close()


# ============================================================
# 14. FIT FINAL MODEL
# ============================================================

print("\nTraining Final Selected Model...")

best_model.fit(
    X_train,
    y_train
)


# ============================================================
# 15. SAVE MODEL USING JOBLIB
# ============================================================

model_bundle = {

    "model": best_model,

    "threshold": selected_threshold,

    "feature_columns": X_train.columns.tolist(),

    "model_name": best_model_name

}


joblib.dump(

    model_bundle,

    "models/best_attrition_model.joblib"

)


print("\nModel Saved Successfully!")


# ============================================================
# 16. FINAL TEST EVALUATION - ONLY ONCE
# ============================================================

print("\nFINAL TEST EVALUATION")

test_probabilities = best_model.predict_proba(

    X_test

)[:, 1]


test_predictions = (

    test_probabilities >= selected_threshold

).astype(int)


test_auc = roc_auc_score(

    y_test,

    test_probabilities

)


test_f1 = f1_score(

    y_test,

    test_predictions

)


test_recall = recall_score(

    y_test,

    test_predictions

)


test_precision = precision_score(

    y_test,

    test_predictions

)


print("\nROC-AUC:", round(test_auc, 4))

print("F1 Score:", round(test_f1, 4))

print("Recall:", round(test_recall, 4))

print("Precision:", round(test_precision, 4))

print("Threshold:", round(selected_threshold, 4))


# ============================================================
# 17. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    test_predictions,

    labels=[0, 1]

)


print("\nCONFUSION MATRIX")

print(cm)


plt.figure(figsize=(7, 5))

plt.imshow(
    cm,
    cmap="Blues"
)

plt.title("Employee Attrition Confusion Matrix")

plt.colorbar()

plt.xticks(
    [0, 1],
    ["Stayed", "Left"]
)

plt.yticks(
    [0, 1],
    ["Stayed", "Left"]
)


for i in range(2):

    for j in range(2):

        plt.text(

            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=14

        )


plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# 18. CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT")

print(

    classification_report(

        y_test,
        test_predictions,

        labels=[0, 1],

        target_names=[
            "Employee Stayed",
            "Employee Left"
        ],

        zero_division=0

    )

)


# ============================================================
# 19. SAVE FINAL RESULTS
# ============================================================

final_results = pd.DataFrame({

    "Model": [best_model_name],

    "Test ROC-AUC": [test_auc],

    "Test F1": [test_f1],

    "Test Recall": [test_recall],

    "Test Precision": [test_precision],

    "Threshold": [selected_threshold]

})


final_results.to_csv(

    "results/final_test_results.csv",

    index=False

)


# ============================================================
# 20. FEATURE IMPORTANCE
# ============================================================

feature_names = best_model.named_steps[

    "preprocessor"

].get_feature_names_out()


estimator = best_model.named_steps["model"]


if hasattr(estimator, "feature_importances_"):

    importances = estimator.feature_importances_

else:

    importances = np.abs(estimator.coef_[0])


importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importances

})


importance_df = importance_df.sort_values(

    by="Importance",

    ascending=False

)


importance_df.to_csv(

    "results/feature_importance.csv",

    index=False

)


top_features = importance_df.head(10)


plt.figure(figsize=(10, 6))

plt.barh(

    top_features["Feature"][::-1],

    top_features["Importance"][::-1],

    color="teal"

)

plt.xlabel("Importance")

plt.ylabel("Features")

plt.title("Top 10 Attrition Features")

plt.tight_layout()

plt.savefig(

    "results/feature_importance.png",

    dpi=300

)

plt.close()


print("\nTOP 5 FEATURES")

print(importance_df.head(5))


# ============================================================
# 21. GENERATE REPORT
# ============================================================

report = f"""
# Employee Attrition Prediction Report

## 1. Problem Statement

The objective of this project is to predict whether
an employee is likely to leave an organization.

## 2. Dataset

Dataset: IBM HR Employee Attrition

Total Records: {len(df)}

Training Records: {len(X_train)}

Testing Records: {len(X_test)}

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

Selected Model: {best_model_name}

Test ROC-AUC: {test_auc:.4f}

Test F1 Score: {test_f1:.4f}

Test Recall: {test_recall:.4f}

Test Precision: {test_precision:.4f}

Selected Threshold: {selected_threshold:.4f}

Confusion Matrix:

{cm}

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
"""


with open(
    "REPORT.md",
    "w",
    encoding="utf-8"
) as file:

    file.write(report)


# ============================================================
# 22. FINAL OUTPUT
# ============================================================

print("\n====================================")

print("TASK 4 COMPLETED SUCCESSFULLY")

print("====================================")

print("\nSelected Model:", best_model_name)

print("Test ROC-AUC:", round(test_auc, 4))

print("Test F1:", round(test_f1, 4))

print("\nGenerated Files:")

print("models/best_attrition_model.joblib")

print("results/model_comparison.csv")

print("results/final_test_results.csv")

print("results/threshold_results.csv")

print("results/feature_importance.csv")

print("results/feature_importance.png")

print("results/confusion_matrix.png")

print("results/threshold_chart.png")

print("REPORT.md")

print("\nNext: Run python predict_new.py")
