# 🏦 Loan Approval Prediction System using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Educational%20Project-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

A machine learning-based project that predicts whether a loan application is likely to be **Approved** ✅ or **Rejected** ❌ using the **K-Nearest Neighbors (KNN)** classification algorithm.

This project demonstrates a complete, end-to-end machine learning workflow—from data generation and preprocessing to model training, cross-validation, evaluation, visualization, and real-time prediction.

---

## 📌 Project Overview

Financial institutions receive numerous loan applications daily and require consistent, data-driven methods to assess applicant information. This project demonstrates how machine learning can classify loan applications based on key financial and demographic features.

> ⚠️ **Note:** This project uses **synthetic data** strictly for educational and demonstration purposes. It is not a real banking or credit-risk assessment system.

---

## ✨ Key Features

- 🎲 **Synthetic Data Generation:** Creates a realistic 500-record dataset for testing.
- 🧹 **Data Preprocessing:** Handles data cleaning, target encoding, and feature scaling.
- ✂️ **Train-Test Split:** Uses an **80:20** split for unbiased evaluation.
- 🤖 **KNN Model Tuning:** Trains and evaluates `K` values from **1 to 20**.
- 🔁 **Cross-Validation:** Selects the optimal `K` using **5-fold cross-validation**.
- 📊 **Rich Visualizations:** Automatically generates `Accuracy vs K` plots and `Confusion Matrices`.
- 💾 **Model Persistence:** Saves the trained model and scaler bundle using **Joblib**.
- 🔮 **Live Prediction:** Includes a standalone module to predict outcomes for new applicants.

---

## 🛠️ Technologies Used

| Category | Tools / Libraries |
| :--- | :--- |
| **Language** | ![Python](https://img.shields.io/badge/-Python-3776AB?logo=python&logoColor=white) |
| **Data Handling** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Model Saving** | Joblib |
| **IDE** | VS Code |

---

## 🧠 Machine Learning Algorithm

### **K-Nearest Neighbors (KNN)**
KNN compares a new applicant's profile against the most similar ("nearest") records in the training dataset and assigns the majority class among those `K` neighbors.

- **Hyperparameter Tuning:** Evaluates `K` from **1 to 20**.
- **Validation Strategy:** Uses **5-fold cross-validation** to prevent overfitting and pick the best-performing `K`.

---

## 📊 Dataset Information

The project generates **500 synthetic loan application records** saved in `data/loan_data.csv`.

| Feature | Description |
| :--- | :--- |
| `Age` | Applicant's age |
| `Monthly_Income` | Applicant's monthly income |
| `Credit_Score` | Applicant's credit score |
| `Existing_EMI` | Existing monthly EMI obligations |
| `Loan_Amount` | Requested loan amount |
| `Status` | Target variable (**Approved** / **Rejected**) |

---

## 📂 Project Structure

```text
loan-approval-prediction-system/
│
├── 📁 data/
│   └── loan_data.csv               # Synthetically generated dataset
│
├── 📁 models/
│   └── loan_knn_bundle.joblib      # Saved KNN model & scaler
│
├── 📁 outputs/
│   ├── cv_results.csv              # 5-fold cross-validation scores
│   └── 📁 graphs/
│       ├── accuracy_vs_k.png       # Plot of K values vs Accuracy
│       └── confusion_matrix.png    # Confusion matrix heatmap
│
├── 📁 src/
│   ├── __init__.py
│   ├── data_generation.py          # Generates synthetic loan data
│   ├── preprocessing.py            # Data cleaning & scaling
│   ├── train_model.py              # KNN training & CV tuning
│   ├── visualization.py            # Generates performance plots
│   ├── evaluation.py               # Computes evaluation metrics
│   └── prediction.py               # Predicts for new applicants
│
├── main.py                         # Runs the complete pipeline
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation


