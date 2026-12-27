
# ============================================================
# PREDICT NEW EMPLOYEE ATTRITION
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os

from feature_engineering import add_hr_features


# 1. LOAD SAVED MODEL

bundle = joblib.load(
    "models/best_attrition_model.joblib"
)

model = bundle["model"]

threshold = bundle["threshold"]

feature_columns = bundle["feature_columns"]

model_name = bundle["model_name"]


print("Loaded Model:", model_name)

print("Threshold:", threshold)


# 2. LOAD NEW EMPLOYEE DATA

input_file = "data/new_employees.csv"

if not os.path.exists(input_file):

    raise FileNotFoundError(
        "Please create data/new_employees.csv first."
    )


new_data = pd.read_csv(input_file)


if new_data.empty:

    raise ValueError("Input CSV contains no employee records.")


print("\nInput Employee Data:")

print(new_data.head())


# 3. PRESERVE EMPLOYEE ID

if "EmployeeNumber" in new_data.columns:

    employee_ids = new_data["EmployeeNumber"].copy()

else:

    employee_ids = pd.Series(
        range(1, len(new_data) + 1)
    )


# 4. REMOVE ID AND TARGET

X_new = new_data.drop(

    columns=[
        "EmployeeNumber",
        "Attrition"
    ],

    errors="ignore"

)


# 5. FEATURE ENGINEERING

X_new = add_hr_features(X_new)


# 6. ALIGN FEATURES

X_new = X_new.reindex(

    columns=feature_columns

)


# 7. PREDICT PROBABILITIES

probabilities = model.predict_proba(

    X_new

)[:, 1]


# 8. APPLY THRESHOLD

predictions = (

    probabilities >= threshold

).astype(int)


# 9. CONVERT PREDICTIONS INTO LABELS

labels = np.where(

    predictions == 1,

    "Yes",

    "No"

)


# 10. CREATE OUTPUT DATAFRAME

predictions_df = pd.DataFrame({

    "EmployeeNumber": employee_ids,

    "Attrition_Probability": probabilities,

    "Predicted_Attrition": labels,

    "Predicted_Class": predictions

})


# 11. SAVE PREDICTIONS

predictions_df.to_csv(

    "predictions.csv",

    index=False

)


# 12. DISPLAY OUTPUT

print("\nEMPLOYEE ATTRITION PREDICTIONS")

print(predictions_df)


print("\nPREDICTION SUMMARY")

print(

    predictions_df[

        "Predicted_Attrition"

    ].value_counts()

)


print("\nPredictions saved successfully!")

print("Output File: predictions.csv")
