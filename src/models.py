"""Build the classifiers used in training."""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42

MODEL_NAMES = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "knn",
    "naive_bayes",
    "svm",
    "xgboost",
    "lightgbm",
    "catboost",
]

# KNN and Naive Bayes do not support class_weight.
SUPPORTS_CLASS_WEIGHT = {"logistic_regression", "decision_tree", "random_forest", "svm"}


def build_model(name, use_class_weight=False):
    class_weight = "balanced" if use_class_weight else None

    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=RANDOM_STATE)
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight=class_weight, random_state=RANDOM_STATE)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100, class_weight=class_weight, random_state=RANDOM_STATE, n_jobs=-1
        )
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    if name == "naive_bayes":
        return GaussianNB()
    if name == "svm":
        # Use LinearSVC to keep training practical on this dataset.
        return LinearSVC(class_weight=class_weight, random_state=RANDOM_STATE, max_iter=5000)
    if name == "xgboost":
        return XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)
    if name == "lightgbm":
        return LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    if name == "catboost":
        return CatBoostClassifier(random_state=RANDOM_STATE, verbose=False)

    raise ValueError(f"Unknown model: {name}")
