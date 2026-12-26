import matplotlib.pyplot as plt

from train_model import train_knn


def plot_accuracy():

    # Train models and get results
    best_model, best_k, results_df = train_knn()

    # Plot accuracy against K
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["K"],
        results_df["Accuracy"],
        marker="o",
        linestyle="-"
    )

    # Highlight best K
    plt.scatter(
        best_k,
        results_df.loc[
            results_df["K"] == best_k, "Accuracy"
        ].iloc[0],
        color="red",
        label=f"Best K = {best_k}",
        s=100
    )

    plt.title("KNN Model: Accuracy vs K")
    plt.xlabel("Number of Neighbors (K)")
    plt.ylabel("Accuracy")
    plt.xticks(range(1, 21))
    plt.grid(True)
    plt.legend()

    # Save graph
    plt.savefig("outputs/accuracy_vs_k.png")

    plt.show()

    print("Graph saved successfully!")


if __name__ == "__main__":
    plot_accuracy()