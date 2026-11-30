import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.ml_classifiers.models.decision_tree import DecisionTreeClassifier


class RandomForestClassifier(BaseEstimator, ClassifierMixin):
    # initialise the random forest with its hyperparameters
    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        max_features="sqrt",
        random_state=None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    # train multiple decision trees on different bootstrap samples
    def fit(self, X, y):
        # convert inputs to NumPy arrays
        X = np.asarray(X)
        y = np.asarray(y)

        # check that the number of trees is valid
        if not isinstance(self.n_estimators, (int, np.integer)) or isinstance(
            self.n_estimators, (bool, np.bool_)
        ) or self.n_estimators < 1:
            raise ValueError("n_estimators must be a positive integer")

        # initialise the random number generator
        rng = np.random.default_rng(self.random_state)

        # store the class labels and create an empty list of trees
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.trees_ = []

        # get the number of training samples
        n_samples = len(y)

        # train each decision tree separately
        for _ in range(self.n_estimators):
            # sample training rows with replacement (bootstrap sampling)
            sample_indices = rng.choice(n_samples, size=n_samples, replace=True)

            X_sample = X[sample_indices]
            y_sample = y[sample_indices]

            # give each tree its own random seed for feature selection
            tree_seed = int(rng.integers(0, 2**32 - 1))

            # create a decision tree using the selected hyperparameters
            tree = DecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features,
                random_state=tree_seed
            )

            # train the tree on its bootstrap sample
            tree.fit(X_sample, y_sample)

            # store the trained tree
            self.trees_.append(tree)

        return self

    # combine predictions from all trees using majority voting
    def predict(self, X):
        # convert inputs to a NumPy array
        X = np.asarray(X)

        # get predictions from every tree
        tree_predictions = np.array([
            tree.predict(X) for tree in self.trees_
        ])

        # find the most common predicted label for each sample
        predictions = []

        for sample_predictions in tree_predictions.T:
            labels, counts = np.unique(sample_predictions, return_counts=True)
            majority_class = labels[np.argmax(counts)]
            predictions.append(majority_class)

        return np.array(predictions)