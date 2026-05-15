import joblib

from sklearn.metrics import classification_report

from src.data_preprocessing import load_and_preprocess_data


DATASET_PATH = 'dataset/employee_attrition_dataset.csv'

X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(DATASET_PATH)

model = joblib.load('models/xgboost_attrition_model.pkl')

y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("====================")

print(classification_report(y_test, y_pred))
