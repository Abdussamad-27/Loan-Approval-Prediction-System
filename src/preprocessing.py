import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer


def load_and_preprocess():

    # 1. Load dataset
    data = pd.read_csv("data/loan_data.csv")

    print("Dataset loaded successfully!")
    print("\nFirst 5 records:")
    print(data.head())

    # 2. Check missing values
    print("\nMissing values:")
    print(data.isnull().sum())

    # Separate features and target
    X = data.drop("Status", axis=1)
    y = data["Status"]

    # 3. Encode target variable
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    print("\nTarget classes:")
    print(encoder.classes_)

    # 4. Split dataset (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # 5. Handle missing values
    imputer = SimpleImputer(strategy="median")

    X_train = imputer.fit_transform(X_train)
    X_test = imputer.transform(X_test)

    # 6. Feature scaling
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nPreprocessing completed successfully!")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler,
        imputer,
        encoder
    )


if __name__ == "__main__":
    load_and_preprocess()