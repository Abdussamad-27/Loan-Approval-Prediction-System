import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score
)

from src.train_model import train_knn


def evaluate_model():

    # Train and retrieve best model
    best_model, best_k, results_df = train_knn()

    # Get test data
    from src.preprocessing import load_and_preprocess

    X_train, X_test, y_train, y_test, scaler, imputer, encoder = (
        load_and_preprocess()
    )

    # Predict test data
    y_pred = best_model.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label=encoder.transform(["Approved"])[0]
    )

    recall = recall_score(
        y_test, y_pred, pos_label=encoder.transform(["Approved"])[0]
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\nBest K:", best_k)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=encoder.classes_
    ))

    # Plot confusion matrix
    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=encoder.classes_,
        yticklabels=encoder.classes_
    )

    plt.xlabel("Predicted Status")
    plt.ylabel("Actual Status")
    plt.title("KNN Confusion Matrix")

    plt.savefig("outputs/graphs/confusion_matrix.png")

    plt.show()


if __name__ == "__main__":
    evaluate_model()