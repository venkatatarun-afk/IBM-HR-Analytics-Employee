import pandas as pd
import os

os.makedirs("data", exist_ok=True)

df = pd.read_csv(
    "WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

new_employees = df.drop(
    columns=["Attrition"]
).head(10)

new_employees.to_csv(
    "data/new_employees.csv",
    index=False
)

print("New employee CSV created successfully!")