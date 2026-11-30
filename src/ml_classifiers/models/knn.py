import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

# a KNN classifier
class KnnClassifier(ClassifierMixin, BaseEstimator):

    # initialise the class and validate the number of neighbours  
    def __init__(self, k=1):
        # k must be a whole number (excluding bools)
        if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool)):
            raise TypeError("k must be an integer")
        # at least one nighbour is needed to make a prediction
        if k < 1:
            raise ValueError("k must be at least 1")

        # store the number of neighbours to vote over
        self.k = k

   # store and validate the training data
    def fit(self, train_examples, train_labels):

        # Store training data and convert inputs to NumPy arrays
        train_examples = np.asarray(train_examples, dtype=float)
        train_labels = np.asarray(train_labels)

        # validate the shapes and sizes of the training data before storing it
        if train_examples.ndim != 2:
            raise ValueError("Training examples must be a 2D array")
        if train_labels.ndim != 1:
            raise ValueError("Training labels must be a 1D array")
        # every example needs exactly one label
        if len(train_examples) != len(train_labels):
            raise ValueError("Training examples and labels must have equal lengths")
        if len(train_examples) == 0:
            raise ValueError("Training data cannot be empty")
        # we cannot pick more neighbours than there are training points
        if self.k > len(train_examples):
            raise ValueError("k cannot exceed the number of training examples")

        # store the training data and identify the available classes
        self.train_examples = train_examples
        self.train_labels = train_labels
        self.classes_ = np.unique(train_labels)
        self.n_features_in_ = train_examples.shape[1]
        # return self so calls can be chained (scikit-learn convention)
        return self 

    # Calculate Euclidean distance between two examples
    def compute_distance(self, ex1, ex2):
      # square root of the sum of squared feature differences
      return np.sqrt(np.sum((ex1 - ex2) ** 2))

    # predict the class of a single example using majority voting
    def predict_one(self, this_example):

      # Calculate distances to all training examples using NumPy vectorisation
      distances = np.sqrt(
          np.sum((self.train_examples - this_example) ** 2, axis=1)
      )

      # Get the indices of the k-nearest neighbors
      k_nearest_indices = np.argsort(distances)[:self.k]

      # Retrieve the labels of the k-nearest neighbors
      k_nearest_labels = self.train_labels[k_nearest_indices]

      # Find the most common label (mode)
      unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
      mode_label = unique_labels[np.argmax(counts)]

      return mode_label


    # generate predictions for one or multiple testing examples
    def predict(self, test_examples):

        # convert to a float array so the distance maths works on an array input
        test_examples = np.asarray(test_examples, dtype=float)

        # accept a single example (!d) or a batch of examples (2D)
        if test_examples.ndim not in (1, 2):
            raise ValueError("Test examples must be a 1D or 2D array")

        # the feature count must match what the model was fitted on
        if test_examples.shape[-1] != self.n_features_in_:
            raise ValueError(
                "Test examples must have the same number of features as training examples"
            )

        # handle the special case where we were passed a single example (1D array)
        if test_examples.ndim == 1:
            return self.predict_one(test_examples)

        # predict each example in the batch independently
        predictions = [
            self.predict_one(example) for example in test_examples
        ]
        return np.asarray(predictions)

    
    # generate a prediction for a single example
    def predict_one_proba(self, this_example):

        # A list to store distances
        distances = []

        # Loop over the training examples and find distances
        for train_ex in self.train_examples:
            distances.append(
                self.compute_distance(this_example, train_ex)
            )

        # Convert the list to a NumPy array
        distances = np.asarray(distances)

        # Get the indices of the k-nearest neighbors
        k_nearest_indices = np.argsort(distances)[:self.k]

        # Retrieve the labels of the k-nearest neighbors
        k_nearest_labels = self.train_labels[k_nearest_indices]

        # calculate the probability for each class
        # count how many of the k neighbours belong to each class
        unique_labels = np.unique(self.train_labels)
        label_counts = np.array([np.sum(k_nearest_labels == label) for label in unique_labels])

        # divide by k so the probabilities sum to 1 (hard voting)
        return label_counts / self.k


    # generate class probabilities for one or multiple testing examples
    def predict_proba(self, test_examples):

        # convert to a float array so the distance maths works on an array input
        test_examples = np.asarray(test_examples, dtype=float)

        # accept a single example (1D) or a batch of examples (2D)
        if test_examples.ndim not in (1, 2):
            raise ValueError("Test exammples must be a 1D or 2D array")

        # the feature count must match what the model was fitted on
        if test_examples.shape[-1] != self.n_features_in_:
                    raise ValueError(
                        "Test examples must have the same number of features as training examples"
                    )

        # handle the special case where we were passed a single example (1D array)
        if test_examples.ndim == 1:
            return self.predict_one_proba(test_examples)

        # get ready to store probabilities for all the testing examples (2D array)
        # one row of class probabilities per test example
        probabilities = [
            self.predict_one_proba(example) for example in test_examples
        ]
        return np.asarray(probabilities)

