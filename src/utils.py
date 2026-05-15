import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_curve
from sklearn.metrics import auc


def save_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues'
    )

    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')

    plt.savefig('outputs/confusion_matrix.png')
    plt.close()


def save_roc_curve(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))

    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
    plt.plot([0, 1], [0, 1], linestyle='--')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')

    plt.savefig('outputs/roc_curve.png')
    plt.close()


def save_feature_importance(model, feature_names):
    importance = model.feature_importances_

    sorted_idx = importance.argsort()

    plt.figure(figsize=(10, 7))

    plt.barh(range(len(sorted_idx)), importance[sorted_idx])

    plt.yticks(range(len(sorted_idx)), [feature_names[i] for i in sorted_idx])

    plt.title('Feature Importance')

    plt.savefig('outputs/feature_importance.png')
    plt.close()
