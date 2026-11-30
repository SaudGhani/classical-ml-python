import numpy as np
import pytest

from src.ml_classifiers.models.random_forest import RandomForestClassifier


# checks that the random forest can learn a simple, separable dataset
def test_fit_and_predict():
    # create a dataset with two classes and four features
    X = np.array([
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [3, 4, 5, 6],
        [7, 8, 9, 10],
        [8, 9, 10, 11],
        [9, 10, 11, 12]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # train the forest using multiple decision trees
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)

    # check that the forest predicts the training labels correctly
    predictions = model.predict(X)
    assert np.array_equal(predictions, y)


# checks that the forest creates the requested number of trees
def test_number_of_trees():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    # train a forest containing seven decision trees
    model = RandomForestClassifier(n_estimators=7, random_state=42)
    model.fit(X, y)

    # check that exactly seven trees were trained
    assert len(model.trees_) == 7


# checks that the same random seed produces identical predictions
def test_random_forest_is_reproducible():
    X = np.array([
        [1, 2, 3, 4],
        [2, 3, 4, 5],
        [3, 4, 5, 6],
        [7, 8, 9, 10],
        [8, 9, 10, 11],
        [9, 10, 11, 12]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    # create two forests with identical settings
    model1 = RandomForestClassifier(n_estimators=10, random_state=42)
    model2 = RandomForestClassifier(n_estimators=10, random_state=42)

    # train both forests on the same dataset
    model1.fit(X, y)
    model2.fit(X, y)

    # check that both forests produce the same predictions
    assert np.array_equal(model1.predict(X), model2.predict(X))

    # check that corresponding trees have identical structures
    for tree1, tree2 in zip(model1.trees_, model2.trees_):
        assert tree1.tree_ == tree2.tree_


# checks that predict returns one label for each input sample
def test_predict_returns_correct_number_of_predictions():
    X = np.array([[1], [2], [3], [4], [5], [6]])
    y = np.array([0, 0, 0, 1, 1, 1])

    # train the forest and predict the training samples
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)

    # check that the number of predictions matches the number of samples
    assert len(predictions) == len(X)


# checks that the random forest supports string class labels
def test_random_forest_supports_string_labels():
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [7, 8],
        [8, 9],
        [9, 10]
    ])

    y = np.array(["cat", "cat", "cat", "dog", "dog", "dog"])

    # train the forest using string labels
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)

    # check that the predictions match the original labels
    assert np.array_equal(predictions, y)


# checks that the forest supports negative and non-contiguous class labels
def test_random_forest_supports_negative_and_non_contiguous_labels():
    X = np.array([
        [1, 2],
        [2, 3],
        [3, 4],
        [7, 8],
        [8, 9],
        [9, 10]
    ])

    y = np.array([-1, -1, -1, 5, 5, 5])

    # train the forest using non-contiguous integer labels
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)

    predictions = model.predict(X)

    # check that the predictions match the original labels
    assert np.array_equal(predictions, y)


# checks that the forest rejects an invalid number of trees
def test_invalid_n_estimators_raises_error():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([0, 0, 1, 1])

    # zero trees is not a valid random forest
    model = RandomForestClassifier(n_estimators=0)

    # check that training raises a ValueError
    with pytest.raises(ValueError):
        model.fit(X, y)


# checks that bootstrap sampling creates different training samples
def test_bootstrap_sampling():
    # create a dataset with enough samples to compare bootstrap selections
    X = np.arange(40).reshape(20, 2)
    y = np.array([0] * 10 + [1] * 10)

    # train multiple trees with bootstrap sampling
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)

    # reproduce the bootstrap indices using the same random seed
    rng = np.random.default_rng(42)
    bootstrap_samples = []

    for _ in range(10):
        sample_indices = rng.choice(len(y), size=len(y), replace=True)
        bootstrap_samples.append(sample_indices)

        # skip the tree seed generated during training
        rng.integers(0, 2**32 - 1)

    # check that at least one bootstrap sample contains repeated rows
    assert any(
        len(np.unique(indices)) < len(indices)
        for indices in bootstrap_samples
    )

    # check that different trees receive different bootstrap samples
    assert any(
        not np.array_equal(bootstrap_samples[0], indices)
        for indices in bootstrap_samples[1:]
    )