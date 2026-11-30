
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class GaussianNaiveBayes(BaseEstimator, ClassifierMixin):
    # var smoothing is a small fraction of the largest fetaure f=variance added to every variance
    # to stop division by zero when a feature is constant within a class
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    # learns each class prior, feature means and feature varainces from the training data
    def fit(self, X, y):

        X = np.asarray(X, dtype=float) # contains features

        y = np.asarray(y) # contains labels

        # every sample needs exactly one label
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must contain the same number of samples")

        # store the unique class labels
        self.classes_ = np.unique(y)

        # store the number of training examples
        n_samples = X.shape[0]

        # initialise dictionaries to store the learned statistics
        self.class_priors_ = {}
        self.class_means_ = {}
        self.class_variances_ = {}

        # a tiny fraction of the largest per-feature variance across the whole dataset
        epsilon = self.var_smoothing * np.var(X, axis=0).max()

        # calculate statistics for each class
        for c in self.classes_:

            # select examples belonging to class c
            X_c = X[y == c]

            # calculate prior probability
            self.class_priors_[c] = len(X_c) / n_samples

            # calculate feature means
            self.class_means_[c] = np.mean(X_c, axis=0)

            # calculate feature variances
            self.class_variances_[c] = np.var(X_c, axis=0) + epsilon
 
        return self

    # scores every sample against every class 
    # returns an array of shape; a higher score means a more likely class
    def joint_log_likelihood(self, X):

        # convert input features into a NumPy array of floats
        X = np.asarray(X, dtype=float)
        X = np.atleast_2d(X)

        # initialise an empty list to store the joint log likelihood for each class
        joint_log_likelihood = []

        # loop through each class to calculate the joint log likelihood
        for c in self.classes_:
            # calculate the log prior (how common the class is in the training data)
            log_prior = np.log(self.class_priors_[c])

            # retrieve the mean and variance of each feature for the current class
            mean = self.class_means_[c]
            variance = self.class_variances_[c]

            # calculate the log likelihood of the features given the class using the Gaussian distribution formula
            log_likelihood = -0.5 * np.sum(
                np.log(2. * np.pi * variance)
                + ((X - mean) ** 2) / (variance), 
                axis=1
            )

            # combine log prior and log likelihood to get the joint log score
            joint_log_likelihood.append(log_prior + log_likelihood)

        # convert the list into a NumPy array
        return np.array(joint_log_likelihood).T

    
    # predicts the class label with the highest joint log likelihood for each sample
    def predict(self, X):
        # calculate the joint log likelihood scores for each sample and class
        joint_log_likelihood = self.joint_log_likelihood(X)

        # find the index of the class with the highest score for each sample
        class_indices = np.argmax(joint_log_likelihood, axis=1)

        # convert the class indices back into their original class labels
        return self.classes_[class_indices]


    