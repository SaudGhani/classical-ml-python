

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class DecisionTreeClassifier(BaseEstimator, ClassifierMixin):

    # initialise the tree and set its depth and minimum split requirements
    def __init__(self, max_depth=None, min_samples_split=2,  max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state


    # calculate the Gini impurity to measure how mixed the class labels are
    def gini_impurity(self, y):
        # count how many samples belong to each class
        _, counts = np.unique(y, return_counts=True)
        # convert the counts into class proportions
        probabilities = counts / len(y)
        # 0 means a pure group; higher values mean more mixed labels
        return 1 - np.sum(probabilities ** 2)


    # calculate how much a proposed split reduces Gini impurity
    def information_gain(self, y, left_y, right_y):
        # impurity of the group before the split
        parent_impurity = self.gini_impurity(y)

        # the share of samples that goes to each side of the split
        left_weight = len(left_y) / len(y)
        right_weight = len(right_y) / len(y)

        # weighted average impurity of the two child groups
        child_impurity = (
            left_weight * self.gini_impurity(left_y)
            + right_weight * self.gini_impurity(right_y)
        )

        # improvement = impurity before minus impurity after
        return parent_impurity - child_impurity
  

    # find the feature and threshold that produce the highest information gain
    def best_split(self, X, y):
        # start with a gain lower than any real split so the first valid split replaces it
        best_gain = -1
        best_feature = None
        best_threshold = None

        # count how many features (columns) are in the dataset
        n_features = X.shape[1]

        # decide how many features to consider when finding the best split
        if self.max_features is None:
            # use every feature, keeping the original decision tree behaviour
            n_selected_features = n_features

        elif self.max_features == "sqrt":
            # use the square root of the total number of features (common in random forests)
            n_selected_features = max(1, int(np.sqrt(n_features)))

        elif isinstance(self.max_features, (int, np.integer)) and not isinstance(
            self.max_features, (bool, np.bool_)
        ):
            # allow a specific number of features to be selected
            if not 1 <= self.max_features <= n_features:
                raise ValueError("max_features must be between 1 and the number of features")

            n_selected_features = int(self.max_features)

        else:
            # reject unsupported max_features values
            raise ValueError("max_features must be None, 'sqrt', or a positive integer")

        # choose which features to evaluate at this node
        if n_selected_features == n_features:
            # use all features when no random subset is needed
            selected_features = range(n_features)

        else:
            # randomly select features without choosing the same feature twice
            selected_features = self.rng_.choice(
                n_features,
                size=n_selected_features,
                replace=False
            )

        # try each selected feature (column)
        for feature in selected_features:
            # every distinct value of the feature is a candidate threshold
            thresholds = np.unique(X[:, feature])

            for threshold in thresholds:
                # split the samples: left gets values <= threshold, right gets values > threshold
                left_mask = X[:, feature] <= threshold
                right_mask = X[:, feature] > threshold

                # the class labels that fall into each group
                left_y = y[left_mask]
                right_y = y[right_mask]

                # skip splits that leave one side empty (they don't separate anything)
                if len(left_y) == 0 or len(right_y) == 0:
                    continue

                # score the split by how much it reduces impurity
                gain = self.information_gain(y, left_y, right_y)

                # keep the best split seen so far
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        # best_feature is None if no valid split exists
        return best_feature, best_threshold, best_gain


    # recursively construct the decision tree by finding the best splits
    def _build_tree(self, X, y, depth=0):
        # size and class diversity of the current group
        num_samples = len(y)
        num_classes = len(np.unique(y))

        # Find the majority class label in the current group
        labels, counts = np.unique(y, return_counts=True)
        majority_class = labels[np.argmax(counts)]

        # stopping conditions: pure group, too few samples, or maximum depth reached
        # (a leaf is just the majority class label, stored as a plain value)
        if (
            num_classes == 1
            or num_samples < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return majority_class

        # find the best question to ask at this node
        feature, threshold, gain = self.best_split(X, y)

         # no valid split, or no split that improves purity, so make this a leaf
        if feature is None or gain <= 0:
            return majority_class

        # divide the samples using the chosen feature and threshold
        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        # recursively build the left and right subtrees one level deeper
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[right_mask], y[right_mask], depth + 1)

        # a decision node is stored as a dictionary holding the rule and its two branches
        return {
            "feature": feature,
            "threshold": threshold,
            "left": left,
            "right": right
        }

    # train the decision tree and store its structure
    def fit(self, X, y):
        # convert inputs to NumPy arrays
        X = np.asarray(X)
        y = np.asarray(y)

        # initialise the random number generator
        self.rng_ = np.random.default_rng(self.random_state)
        # store how many distinct classes were seen in training
        self.n_classes_ = len(np.unique(y))
        # # grow the tree from the root and store it for prediction
        self.tree_ = self._build_tree(X, y)

        return self


    # predict the class of a single example by traversing hte tree
    def _predict_one(self, x, node):
        # a leaf is not a dictionary, so its value is the predicted class
        if not isinstance(node, dict):
            return node

        # follow the left branch if the sample satisfies the rule
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])

        return self._predict_one(x, node["right"])

# generate predictions for a collection of test examples
    def predict(self, X):
        # convert the input to a NumPy array
        X = np.asarray(X)

        # classify each sample by walking it down the trained tree from the root
        predictions = [
            self._predict_one(x, self.tree_)
            for x in X
        ]

        return np.array(predictions)