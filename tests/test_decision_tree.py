import numpy as np
import pytest

from src.ml_classifiers.models.decision_tree import DecisionTreeClassifier

# checks gini_impurity against the worked example: 3 of class 0 and 2 of class 1
def test_gini_impurity():
    model = DecisionTreeClassifier()
    y = np.array([0, 0, 0, 1, 1])

    # proportions are 0.6 and 0.4, so Gini = 1 - (0.36 + 0.16) = 0.48
    assert np.isclose(model.gini_impurity(y), 0.48)

# checks that a tree can perfectly learn a simple, cleanly separable dataset
def test_fit_and_predict():
    model = DecisionTreeClassifier(max_depth=3)

    # one feature: values 1-3 are class 0 and values 4-6 are class 1
    X = np.array([
        [1], [2], [3], [4], [5], [6]
    ])
    y = np.array([0, 0, 0, 1, 1, 1])

    model.fit(X, y)
    predictions = model.predict(X)

    # a single split separates the classes, so training predictions should be exact
    assert np.array_equal(predictions, y)

# checks that predict returns exactly one label per input sample
def test_predict_returns_correct_number_of_predictions():
    # default settings: no depth limit
    model = DecisionTreeClassifier()
    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    model.fit(X, y)
    predictions = model.predict(X)

    assert len(predictions) == len(X)

# checks that the decision tree can train and predict using string class labels
def test_decision_tree_supports_string_labels():
    # small dataset with 6 samples and 2 features
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [6, 7],
        [7, 8],
        [8, 9]
    ])

    # define the target labels using strings instead of integers
    y = np.array([
        "cat", "cat", "cat",
        "dog", "dog", "dog"
    ])

    # instance of DT classifier and train the model
    model = DecisionTreeClassifier()
    model.fit(X, y)

    # use the trained model to predict labels for the same samples
    predictions = model.predict(X)

    # # check if the predicted label matches the corresponding true label
    assert np.array_equal(predictions, y)


# checks that the decision tree supports negative and non-contiguous integer labels
def test_decision_tree_supports_negative_and_non_contiguous_labels():
    # small dataset with two clearly separated groups.
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [6, 7],
        [7, 8],
        [8, 9]
    ])

    # use negative integer labels.
    y = np.array([-1, -1, -1, 5, 5, 5])

    # initialise and train the decision tree.
    model = DecisionTreeClassifier()
    model.fit(X, y)

    # predict the labels for the training samples.
    predictions = model.predict(X)

    # check that the predicted labels match the original labels.
    assert np.array_equal(predictions, y)


# checks that the same random seed produces the same tree and predictions
def test_random_feature_selection_is_reproducible():
    # create a dataset with four features and two classes
    X = np.array([
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [3, 4, 5, 6],
        [7, 8, 9, 10],
        [8, 9, 10, 11],
        [9, 10, 11, 12]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # initiate 2 trees with the same random feature settings
    tree1 = DecisionTreeClassifier(
        max_features="sqrt",
        random_state=42
    )

    tree2 = DecisionTreeClassifier(
        max_features="sqrt",
        random_state=42
    )

    # train both trees on the same dataset
    tree1.fit(X, y)
    tree2.fit(X, y)

    # check that both trees have the same structure
    assert tree1.tree_ == tree2.tree_

    # check that both trees produce identical predictions
    assert np.array_equal(tree1.predict(X), tree2.predict(X))


# checks that max_features=None keeps the original decision tree behaviour
def test_default_max_features_uses_all_features():
    # a simple dataset with two features
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [6, 7],
        [7, 8],
        [8, 9]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # initiate a tree using default settings
    tree_default = DecisionTreeClassifier()

    # initiate a tree explicitly using all features
    tree_all_features = DecisionTreeClassifier(max_features=None)

    # train both trees on the same dataset
    tree_default.fit(X, y)
    tree_all_features.fit(X, y)

    # check that both trees have the same structure
    assert tree_default.tree_ == tree_all_features.tree_

    # check that both trees produce identical predictions
    assert np.array_equal(
        tree_default.predict(X),
        tree_all_features.predict(X)
    )


# checks that requesting more features than available raises an error
def test_invalid_max_features_raises_error():
    # a dataset with only two features
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [6, 7]
    ])

    y = np.array([0, 0, 1, 1])

    # request five features even though the dataset only has two
    tree = DecisionTreeClassifier(max_features=5)

    # check that the model raises a ValueError during training
    with pytest.raises(ValueError):
        tree.fit(X, y)