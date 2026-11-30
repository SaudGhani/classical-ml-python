# test_knn.py

import numpy as np
import pytest

from src.ml_classifiers.models.knn import KnnClassifier

# checks that k=1 assigns each test point the label of its closest training point
def test_knn_predicts_nearest_class():
    # 2 clusters; class 0 near the origin, class 1 near (5, 5)
    X_train = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [5.0, 5.0],
        [5.0, 6.0],
    ])

    y_train = np.array([0, 0, 1, 1])

    model = KnnClassifier(k=1)
    model.fit(X_train, y_train)

    # one test point close to each cluster
    predictions = model.predict(np.array([
        [0.1, 0.1],
        [5.1, 5.1]
    ]))

    # each point should take the label of its nearby cluster
    np.testing.assert_array_equal(predictions, [0, 1])

# checks that predict_proba returns all valid probabilities with the expected values
def test_knn_probabilities_sum_to_one():
    X_train = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [5.0, 5.0],
        [5.0, 6.0],
    ])

    y_train = np.array([0, 0, 1, 1])

    # k=3 means the neighbours are 2 class 0 points and 1 class point
    model = KnnClassifier(k=3)
    model.fit(X_train, y_train)

    # a single 1D example returns a single probability vector
    probabilities = model.predict_proba(np.array([0.1, 0.1]))

    # expect 2 of 3 neighbours in class 0 and 1 of 3 in class 1
    np.testing.assert_allclose(
        probabilities,
        [2 / 3, 1 / 3]
    )

    # one probability per class, and the probabilities must sum to 1
    assert probabilities.shape == (2,)
    assert np.isclose(probabilities.sum(), 1.0)

# checks that predict handles a single 1D example and returns one label
def test_knn_predicts_single_example():
    X_train = np.array([
        [0.0, 0.0],
        [5.0, 5.0]
    ])

    y_train = np.array([0, 1])

    model = KnnClassifier(k=1)
    model.fit(X_train, y_train)

    # a 1D input is treated as one example, so a single label comes back
    prediction = model.predict(np.array([0.1, 0.1]))

    # the point is closest to the class 0 training example
    assert prediction == 0

# checks that oredict handles a 2D batch and returns one label per row
def test_knn_predicts_batch():
    X_train = np.array([
        [0.0, 0.0],
        [5.0, 5.0]
    ])

    y_train = np.array([0, 1])

    model = KnnClassifier(k=1)
    model.fit(X_train, y_train)

    # a 2D input is treated as a batch of examples
    predictions = model.predict(np.array([
        [0.1, 0.1],
        [5.1, 5.1]
    ]))

    # one prediction per row, in the same order as the inputs
    np.testing.assert_array_equal(predictions, [0, 1])

# k must be at least 1, so zero should a ValueError in the constructor
def test_knn_rejects_k_zero():
    with pytest.raises(ValueError):
        KnnClassifier(k=0)

# k must be an integer, so a float should raise a TypeError in the constructor
def test_knn_rejects_non_integer_k():
    with pytest.raises(TypeError):
        KnnClassifier(k=1.5)

# fit should fail when k is larger than the number of training examples
def test_knn_rejects_k_greater_than_training_data():
    # only 2 training examples, but k asks for 2 neighbours
    X_train = np.array([
        [0.0, 0.0],
        [5.0, 5.0]
    ])

    y_train = np.array([0, 1])

    model = KnnClassifier(k=3)

    with pytest.raises(ValueError):
        model.fit(X_train, y_train)

# fit should fail when test data has a different feature count than training data
def test_knn_rejects_mismatched_training_lengths():
    X_train = np.array([
        [0.0, 0.0],
        [1.0, 1.0]
    ])

    y_train = np.array([0])  

    model = KnnClassifier(k=1)

    with pytest.raises(ValueError):
        model.fit(X_train, y_train)

# predict should fail when test data has a different feature count than training data
def test_knn_rejects_wrong_number_of_features():
    # trained on 2 features
    X_train = np.array([
        [0.0, 0.0],
        [1.0, 1.0]
    ])

    y_train = np.array([0, 1])

    model = KnnClassifier(k=1)
    model.fit(X_train, y_train)

    # the test example has 3 features, which doesn't match the 2 seen in fit
    with pytest.raises(ValueError):
        model.predict(np.array([[0.1, 0.1, 0.1]])) 