import pandas as pd
import numpy as np

# For reproducibility
np.random.seed(42)

# Number of records
n = 500

# Generate customer information
age = np.random.randint(21, 60, n)

income = np.random.randint(15000, 100000, n)

credit_score = np.random.randint(300, 851, n)

existing_emi = np.random.randint(0, 30000, n)

loan_amount = np.random.randint(50000, 1000000, n)

# Create a simple synthetic approval rule
status = []

for i in range(n):
    if (credit_score[i] >= 650 and
        income[i] >= 30000 and
        existing_emi[i] < 15000):
        status.append("Approved")
    else:
        status.append("Rejected")

# Create DataFrame
data = pd.DataFrame({
    "Age": age,
    "Monthly_Income": income,
    "Credit_Score": credit_score,
    "Existing_EMI": existing_emi,
    "Loan_Amount": loan_amount,
    "Status": status
})

# Save dataset
data.to_csv("data/loan_data.csv", index=False)

print("Dataset generated successfully!")
print(data.head())
print("\nDataset shape:", data.shape)
print("\nClass distribution:")
print(data["Status"].value_counts())