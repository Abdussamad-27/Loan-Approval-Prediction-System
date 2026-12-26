import pandas as pd
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from src.preprocessing import load_and_preprocess


def train_knn():

    # Load preprocessed data
    (
        X_train, X_test,
        y_train, y_test,
        scaler, imputer, encoder
    ) = load_and_preprocess()

    results = []

    best_accuracy = 0
    best_k = None
    best_model = None

    # Train models for K = 1 to 20
    for k in range(1, 21):

        model = KNeighborsClassifier(n_neighbors=k)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        results.append({
            "K": k,
            "Accuracy": accuracy
        })

        print(f"K={k}, Accuracy={accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_k = k
            best_model = model

    results_df = pd.DataFrame(results)

    # Save model and preprocessing objects
    model_bundle = {
        "model": best_model,
        "scaler": scaler,
        "imputer": imputer,
        "encoder": encoder,
        "best_k": best_k
    }

    joblib.dump(
        model_bundle,
        "models/loan_knn_model.pkl"
    )

    print("\nBest K:", best_k)
    print("Best Accuracy:", best_accuracy)
    print("\nModel saved successfully!")

    return best_model, best_k, results_df


if __name__ == "__main__":
    train_knn()