import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix


def load_data(train_path="train.csv"):
    df = pd.read_csv(train_path)
    return df


def preprocess_data(df):
    cols_to_use = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    df = df[cols_to_use].copy()

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).astype(int)

    embarked_dummies = pd.get_dummies(df["Embarked"], prefix="Embarked")
    df = pd.concat([df.drop(columns=["Embarked"]), embarked_dummies], axis=1)

    y = df["Survived"].values.astype(int)

    feature_cols = [c for c in df.columns if c != "Survived"]
    X = df[feature_cols].values.astype(float)

    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0

    X_scaled = (X - means) / stds

    return X_scaled, y, feature_cols, df


def print_basic_stats(df):
    print("========== ОПИСАТЕЛЬНАЯ СТАТИСТИКА ==========")
    print(df.describe(include="all"))
    print("=============================================\n")


def plot_histograms(df, output_path="histograms_numeric.png"):
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    plt.figure(figsize=(14, 10))
    df[numeric_cols].hist(figsize=(14, 10))
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_scatter_matrix(df, output_path="scatter_matrix_numeric.png"):
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    plt.figure(figsize=(12, 12))
    scatter_matrix(df[numeric_cols], figsize=(12, 12), diagonal="hist")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_feature_vs_target(df, target_col="Survived"):
    features = [c for c in df.columns if c != target_col]

    for feat in features:
        plt.figure(figsize=(6, 4))
        if df[feat].dtype == "object":
            survival_rate = df.groupby(feat)[target_col].mean()
            survival_rate.plot(kind="bar")
            plt.ylabel("Доля выживших")
            plt.title(f"{feat} vs {target_col} (категориальный)")
        else:
            survived = df[df[target_col] == 1][feat]
            not_survived = df[df[target_col] == 0][feat]

            plt.hist(
                [not_survived, survived],
                bins=20,
                stacked=True,
                label=["Не выжил", "Выжил"]
            )
            plt.xlabel(feat)
            plt.ylabel("Количество пассажиров")
            plt.title(f"{feat} vs {target_col}")
            plt.legend()

        plt.tight_layout()
        filename = f"feature_vs_target_{feat}.png"
        plt.savefig(filename, dpi=300)
        plt.close()



def train_test_split_custom(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    m = X.shape[0]
    indices = np.random.permutation(m)
    test_count = int(m * test_size)

    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    return X_train, X_test, y_train, y_test


def accuracy_score(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall_score(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


class LogisticRegressionScratch:
    def __init__(self, learning_rate=0.01, n_iters=1000, optimizer="gd", verbose=False):
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.optimizer = optimizer
        self.verbose = verbose
        self.theta = None
        self.loss_history = []

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def _loss(h, y):
        eps = 1e-15
        h = np.clip(h, eps, 1 - eps)
        return -np.mean(y * np.log(h) + (1 - y) * np.log(1 - h))

    def fit(self, X, y):
        m, n = X.shape
        self.theta = np.zeros(n)
        self.loss_history = []

        for i in range(self.n_iters):
            z = X @ self.theta
            h = self._sigmoid(z)

            gradient = (X.T @ (h - y)) / m

            if self.optimizer == "gd":
                self.theta -= self.learning_rate * gradient

            elif self.optimizer == "newton":
                r = h * (1 - h)
                RX = X * r[:, np.newaxis]
                H = (X.T @ RX) / m
                H_inv = np.linalg.pinv(H)
                self.theta -= H_inv @ gradient

            else:
                raise ValueError("Неизвестный optimizer. Используй 'gd' или 'newton'.")

            loss = self._loss(h, y)
            self.loss_history.append(loss)

            if self.verbose and (i % max(1, self.n_iters // 10) == 0 or i == self.n_iters - 1):
                print(f"Итерация {i+1}/{self.n_iters}, loss = {loss:.4f}")

        return self

    def predict_proba(self, X):
        z = X @ self.theta
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(int)


def hyperparameter_search(X_train, y_train, X_test, y_test):
    learning_rates = [0.001, 0.01, 0.1]
    n_iters_list = [500, 2000, 5000]
    optimizers = ["gd", "newton"]

    results = []

    print("========== ИССЛЕДОВАНИЕ ГИПЕРПАРАМЕТРОВ ==========")

    for opt in optimizers:
        for lr in learning_rates:
            for n_it in n_iters_list:
                model = LogisticRegressionScratch(
                    learning_rate=lr,
                    n_iters=n_it,
                    optimizer=opt,
                    verbose=False
                )
                model.fit(X_train, y_train)

                y_pred = model.predict(X_test)

                acc = accuracy_score(y_test, y_pred)
                prec = precision_score(y_test, y_pred)
                rec = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)

                results.append({
                    "optimizer": opt,
                    "learning_rate": lr,
                    "n_iters": n_it,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1
                })

                print(
                    f"opt={opt:6s} | lr={lr:6.3f} | iters={n_it:5d} | "
                    f"acc={acc:.4f} | prec={prec:.4f} | rec={rec:.4f} | f1={f1:.4f}"
                )

    print("========================================\n")

    results_df = pd.DataFrame(results)
    results_sorted = results_df.sort_values(by="f1", ascending=False)
    print("F1-score:")
    print(results_sorted.head(10))

    return results_sorted


def main():
    df_raw = load_data("train.csv")

    X, y, feature_names, df_processed = preprocess_data(df_raw)

    print_basic_stats(df_processed)

    plot_histograms(df_processed, output_path="histograms_numeric.png")
    plot_scatter_matrix(df_processed, output_path="scatter_matrix_numeric.png")
    plot_feature_vs_target(df_processed, target_col="Survived")

    X_train, X_test, y_train, y_test = train_test_split_custom(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Размер train: {X_train.shape[0]} объектов, test: {X_test.shape[0]} объектов")

    results_sorted = hyperparameter_search(X_train, y_train, X_test, y_test)

    best_row = results_sorted.iloc[0]
    print("\nЛУЧШАЯ КОМБИНАЦИЯ ПО F1-SCORE:")
    print(best_row)


if __name__ == "__main__":
    main()
