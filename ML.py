import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

cancer = load_breast_cancer()

print(cancer.DESCR) # Print the data set description


def count_features():
    cancer = load_breast_cancer()
    return len(cancer.feature_names)


def load_cancer_dataframe():
    cancer = load_breast_cancer()
    df = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    return df


def get_features_and_target():
    cancer = load_breast_cancer()
    df = pd.DataFrame(data=cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    X = df[cancer.feature_names]
    y = df['target']
    return X, y


def split_train_test():
    X, y = get_features_and_target()
    return train_test_split(X, y, test_size=0.25, random_state=0)


def build_knn_model():
    X_train, X_test, y_train, y_test = split_train_test()
    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X_train, y_train)
    return knn


def predict_mean_sample():
    knn = build_knn_model()
    cancerdf = load_cancer_dataframe()

    mean_features = cancerdf.mean()[:-1].values.reshape(1, -1)
    return knn.predict(mean_features)


def predict_test_set():
    knn = build_knn_model()
    _, X_test, _, y_test = split_train_test()
    return knn.predict(X_test)


def evaluate_accuracy():
    knn = build_knn_model()
    _, X_test, _, y_test = split_train_test()
    return knn.score(X_test, y_test)


def plot_train_test_accuracy():
    import matplotlib.pyplot as plt

    knn = build_knn_model()
    X_train, X_test, y_train, y_test = split_train_test()

    train_score = knn.score(X_train, y_train)
    test_score = knn.score(X_test, y_test)

    plt.figure(figsize=(6,4))
    plt.bar(['Train', 'Test'], [train_score, test_score])
    plt.ylim(0, 1)
    plt.ylabel('Accuracy')
    plt.title('KNN Accuracy on Train and Test Sets')
    plt.show()


plot_train_test_accuracy()
