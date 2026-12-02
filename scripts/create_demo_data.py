"""Create a realistic synthetic Telco-style churn dataset for local demos."""

from pathlib import Path

import numpy as np
import pandas as pd


RANDOM_STATE = 42
ROW_COUNT = 6000
rng = np.random.default_rng(RANDOM_STATE)

contracts = rng.choice(["Month-to-month", "One year", "Two year"], ROW_COUNT, p=[0.55, 0.24, 0.21])
gender = rng.choice(["Female", "Male"], ROW_COUNT)
senior = rng.choice([0, 1], ROW_COUNT, p=[0.84, 0.16])
partner = rng.choice(["Yes", "No"], ROW_COUNT)
dependents = rng.choice(["Yes", "No"], ROW_COUNT, p=[0.30, 0.70])
tenure = rng.integers(0, 73, ROW_COUNT)
phone = rng.choice(["Yes", "No"], ROW_COUNT, p=[0.90, 0.10])
multiple = np.where(phone == "No", "No phone service", rng.choice(["No", "Yes"], ROW_COUNT))
internet = rng.choice(["DSL", "Fiber optic", "No"], ROW_COUNT, p=[0.35, 0.44, 0.21])

monthly = np.where(internet == "No", rng.normal(22, 5, ROW_COUNT), rng.normal(72, 18, ROW_COUNT))
monthly = np.clip(monthly, 18, 118)
monthly = np.round(monthly, 2)
total = np.where(tenure == 0, 0.0, monthly * tenure * rng.uniform(0.85, 1.15, ROW_COUNT))
total = np.round(np.clip(total, 0, None), 2)

internet_dependent = internet != "No"
option = lambda yes_prob: np.where(
    internet_dependent,
    rng.choice(["Yes", "No"], ROW_COUNT, p=[yes_prob, 1 - yes_prob]),
    "No internet service",
)
online_security = option(0.35)
online_backup = option(0.42)
device_protection = option(0.43)
tech_support = option(0.34)
streaming_tv = option(0.48)
streaming_movies = option(0.48)
paperless = rng.choice(["Yes", "No"], ROW_COUNT, p=[0.60, 0.40])
payment = rng.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    ROW_COUNT,
)

logit = (
    -1.1
    + 1.15 * (contracts == "Month-to-month")
    - 0.85 * (contracts == "Two year")
    - 0.025 * tenure
    + 0.012 * monthly
    + 0.55 * (payment == "Electronic check")
    + 0.45 * (internet == "Fiber optic")
    + 0.22 * (senior == 1)
    - 0.20 * (partner == "Yes")
)
probability = 1 / (1 + np.exp(-logit))
churn = np.where(rng.random(ROW_COUNT) < probability, "Yes", "No")

df = pd.DataFrame(
    {
        "customerID": [f"DEMO-{index:05d}" for index in range(1, ROW_COUNT + 1)],
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contracts,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": churn,
    }
)

# A few blank strings ensure TotalCharges cleaning is exercised in the demo.
df["TotalCharges"] = df["TotalCharges"].astype(object)
df.loc[rng.choice(df.index, 35, replace=False), "TotalCharges"] = "   "

output = Path(__file__).resolve().parent.parent / "data" / "churn.csv"
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)
print(f"Created demo dataset: {output} ({len(df)} rows)")
