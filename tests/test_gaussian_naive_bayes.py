import numpy as np
import pytest

from src.ml_classifiers.models.gaussian_naive_bayes import GaussianNaiveBayes

# checks that fit lean=rns the correct classes, priors and feature means
def test_gnb_learns_class_statistics():
    # 2 seperate classes with 2 samples eacg
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [8.0, 9.0],
        [9.0, 10.0]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # both class labels should be found, in sorted order
    np.testing.assert_array_equal(model.classes_, [0, 1])
    # each class has 2 of the 4 samples, so each prior is 0.5
    assert np.isclose(model.class_priors_[0], 0.5)
    assert np.isclose(model.class_priors_[1], 0.5)

    # means are the column averages of each class sample
    np.testing.assert_allclose(model.class_means_[0], [1.5, 2.5])
    np.testing.assert_allclose(model.class_means_[1], [8.5, 9.5])

# checks that test points near each cluster are assigned to that cluster's class
def test_gnb_predicts_correct_classes():
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [8.0, 9.0],
        [9.0, 10.0]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # one test point near each class
    predictions = model.predict(np.array([
        [1.2, 2.2],
        [8.2, 9.2]
    ]))

    np.testing.assert_array_equal(predictions, [0, 1])

# cheks that predict accepts a single 1D example
def test_gnb_predicts_single_example():
    X_train = np.array([
            [1.0, 2.0],
            [2.0, 3.0],
            [8.0, 9.0],
            [9.0, 10.0]
    ])
 
    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # a 1D input is treated as a batch of one, so the result is an array with a length of 1
    prediction = model.predict(np.array([1.2, 2.2]))

    # the point is close to the class 0 cluster
    assert prediction == 0

# checks that predicta ccepts a 2D batch and returns one label per row
def test_gnb_predicts_batch():
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [8.0, 9.0],
        [9.0, 10.0]
    ])   

    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    predictions = model.predict(np.array([
        [1.2, 2.2],
        [8.2, 9.2]
    ]))

    # predictions come back in the same order as the input rows
    np.testing.assert_array_equal(predictions, [0, 1])

# checks that predict returns exactly one lable per input sample
def test_gnb_returns_correct_prediction_shape():
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [8.0, 9.0],
        [9.0, 10.0]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # predicting on the training data itself gives 4 samples, so 4 labels
    predictions = model.predict(X_train)

    assert predictions.shape == (4,)

# checks that variance smoothing keeps every variance above zero
def test_gnb_variance_smoothing_prevents_zero_variance():
    # the first feature is constant within each class, so its raw variance is 0
    X_train = np.array([
        [1.0, 5.0],
        [1.0, 6.0],
        [8.0, 9.0],
        [8.0, 10.0]
    ])

    y_train = np.array([0, 0, 1, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # smoothing should lift every variance above zero, avoiding division by zero when predicting
    for c in model.classes_:
        assert np.all(model.class_variances_[c] > 0)

# checks that priors reflect unequal class sizes
def test_gnb_handles_unbalanced_classes():
    # 3 samples in class 0 and only 1 in class 1
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [8.0, 9.0]
    ])

    y_train = np.array([0, 0, 0, 1])

    model = GaussianNaiveBayes()
    model.fit(X_train, y_train)

    # priors are the class proportions: 3/4 and 1/4
    assert np.isclose(model.class_priors_[0], 0.75)
    assert np.isclose(model.class_priors_[1], 0.25)

# fit should fail when the number of samples and labels differ
def test_gnb_rejects_mismatched_training_lengths():
    # 2 samples but only 1 label
    X_train = np.array([
        [1.0, 2.0],
        [2.0, 3.0]
    ])

    y_train = np.array([0])

    model = GaussianNaiveBayes()

    with pytest.raises(ValueError):
        model.fit(X_train, y_train)
