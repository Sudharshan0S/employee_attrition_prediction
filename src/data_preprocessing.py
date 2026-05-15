import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess_data(dataset_path):

    df = pd.read_csv(dataset_path)

    print("\nDataset Loaded Successfully!")
    print(df.head())

    df.drop_duplicates(inplace=True)

    for column in df.columns:
        if df[column].dtype == 'object':
            df[column] = df[column].fillna(df[column].mode()[0])
        else:
            df[column] = df[column].fillna(df[column].median())

    label_encoders = {}

    for column in df.select_dtypes(include=['object']).columns:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column])
        label_encoders[column] = encoder

    joblib.dump(label_encoders, 'models/label_encoders.pkl')

    target_column = 'Attrition'

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, 'models/scaler.pkl')

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, X.columns
