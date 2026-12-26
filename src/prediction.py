
from src.train_model import train_knn
from src.preprocessing import load_and_preprocess

import pandas as pd


def predict_loan():

    # Get trained model
    best_model, best_k, results_df = train_knn()

    # Get preprocessing objects
    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        imputer,
        encoder
    ) = load_and_preprocess()

    print("\n--- Loan Approval Prediction ---")

    # Get applicant details
    age = float(input("Enter age: "))
    income = float(input("Enter monthly income: "))
    credit_score = float(input("Enter credit score: "))
    existing_emi = float(input("Enter existing EMI: "))
    loan_amount = float(input("Enter loan amount: "))

    # Create applicant DataFrame
    applicant = pd.DataFrame([{
        "Age": age,
        "Monthly_Income": income,
        "Credit_Score": credit_score,
        "Existing_EMI": existing_emi,
        "Loan_Amount": loan_amount
    }])

    # Apply same preprocessing
    applicant_imputed = imputer.transform(applicant)
    applicant_scaled = scaler.transform(applicant_imputed)

    # Prediction
    prediction = best_model.predict(applicant_scaled)

    # Convert numerical prediction to original label
    result = encoder.inverse_transform(prediction)

    print("\nBest K:", best_k)
    print("Loan Application Status:", result[0])


if __name__ == "__main__":
    predict_loan()