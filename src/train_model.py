import joblib

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import roc_auc_score

from src.data_preprocessing import load_and_preprocess_data
from src.utils import save_confusion_matrix
from src.utils import save_roc_curve
from src.utils import save_feature_importance


DATASET_PATH = 'dataset/employee_attrition_dataset.csv'

X_train, X_test, y_train, y_test, feature_names = load_and_preprocess_data(DATASET_PATH)

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    eval_metric='logloss'
)

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Model Training Completed!")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n========================")
print("MODEL PERFORMANCE")
print("========================")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, 'models/xgboost_attrition_model.pkl')

print("\nModel Saved Successfully!")

save_confusion_matrix(y_test, y_pred)
save_roc_curve(y_test, y_prob)
save_feature_importance(model, feature_names)

with open('outputs/model_metrics.txt', 'w') as file:
    file.write(f'Accuracy  : {accuracy:.4f}\n')
    file.write(f'Precision : {precision:.4f}\n')
    file.write(f'Recall    : {recall:.4f}\n')
    file.write(f'F1 Score  : {f1:.4f}\n')
    file.write(f'ROC-AUC   : {roc_auc:.4f}\n')

print("\nAll Outputs Saved Successfully!")
