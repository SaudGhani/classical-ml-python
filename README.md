# Classical Machine Learning Algorithms in Python

A Python project exploring the implementation and evaluation of four classical machine learning classification algorithms using NumPy, with experiments, hyperparameter tuning, unit tests and comparisons against scikit-learn.

The aim of this project is to develop a deeper understanding of how machine learning algorithms work internally, rather than relying solely on existing library implementations.

Each algorithm is implemented as a Python class with fit() and predict() methods, tested using pytest, and evaluated in a dedicated Jupyter notebook.

## Algorithms Implemented

In total, four algorithms are implemented:

- K-Nearest Neighbours (KNN)
- Gaussian Naive Bayes 
- Decision Tree
- Random Forest

### K-Nearest Neighbours
The KNN implementation classifies new samples based on the majority class among their k nearest training examples.

Key features include:

- Euclidean distance calculations using NumPy
- Selection of the k nearest neighbours
- Majority voting for classification
- Class probability estimates based on neighbour frequencies
- Support for individual samples and batches
- Input validation for invalid neighbour counts and feature dimensions



### Gaussian Naive Bayes

The Gaussian Naive Bayes implementation uses Bayes' theorem and assumes that features follow Gaussian distributions within each class.

Key features include:

- Calculation of class prior probabilities
- Estimation of class-specific feature means and variances
- Gaussian log-likelihood calculations
- Joint log-likelihood scoring for classification
- Variance smoothing for numerical stability
- Support for multiclass classification

### Decision Tree

The Decision Tree implementation recursively partitions the feature space to implement classification rules.

Key features include:
- Gini impurity calculations
- Information gain to evaluate candidate splits
- Feature and threshold selection
- Recursive tree construction
- Maximum depth and minimum samples split controls
- Optional random feature selection
- Reproducible results using a random seed

### Random Forest

The Random Forest implementation builds an ensemble of the custom Decision Tree classifiers.

Key features include:
- Bootstrap sampling with replacement
- Training multiple Decision Trees on different samples
- Random feature selection at each split
- Independent random seeds for individual trees
- Majority voting across the ensemble
- Configurable number of trees and tree depth

The Random Forest uses the project's own Decision Tree implementation rather than scikit-learn's Decision Tree classifier.

## Project Structure

```text
classical-ml-python/
│
├── src/
│   └── ml_classifiers/
│       └── models/
│           ├── knn.py
│           ├── gaussian_naive_bayes.py
│           ├── decision_tree.py
│           └── random_forest.py
│
├── notebooks/
│   ├── 01_knn_experiments.ipynb
│   ├── 02_gaussian_naive_bayes_experiments.ipynb
│   ├── 03_decision_tree_experiments.ipynb
│   └── 04_random_forest_experiments.ipynb
│
├── tests/
│   ├── test_knn.py
│   ├── test_gaussian_naive_bayes.py
│   ├── test_decision_tree.py
│   └── test_random_forest.py
│
└── README.md
```

## Experimental Setup

All four algorithms were evaluated using the Iris dataset, a multiclass classification dataset containing 150 flower samples across three species:
- Setosa
- Versicolor
- Virginica

Each sample contains four numerical features describing sepal and petal measurements.

### Why the Iris Dataset?

Its relatively small size and four numerical features make it suitable for evaluating custom algorithm implementations. It also a managebale dataset for exploring Decision Trees and Random FOrest behviour without focusing on computational efficiency. 

### Methodology

The experiments use:
- An 80/20 stratified training and test split
- A fixed random seed for reproducibility
- Five-fold stratified cross-validation
- Hyperparameter experiments where applicable
- Comparisons with equivalent scikit-learn classifiers
- Accuracy, classification reports and confusion matrices

Feature scaling is applied to KNN using StandardScaler, fitted on the training data to avoid data leakage.

## Results

The final custom classifiers achieved the following results on the Iris test set:

| Algorithm            | Custom Test Accuracy | scikit-learn Test Accuracy |
|----------------------|----------------------|----------------------------|
| K-Nearest Neighbours | 93.33%               | 93.33%                     |
| Gaussian Naive Bayes | 96.67%               | 96.67%                     |
| Decision Tree        | 96.67%               | 96.67%                     |
| Random Forest        | 93.33%               | 93.33%                     |

All four custom implementations matched the test accuracy of their scikit-learn counterparts in the recorded experiments.

### Hyperparameter Experiments

| Algorithm            | Experiment                                  | Selected Configuration                                   |
|----------------------|---------------------------------------------|----------------------------------------------------------|
| KNN                  | Number of neighbours                        | k=3                                                    |
| Gaussian Naive Bayes | Five-fold cross-validation                  | Default variance smoothing                               |
| Decision Tree        | Maximum depth and minimum samples split     | `max_depth=3`, `min_samples_split=2`                     |
| Random Forest        | Number of trees and maximum depth           | `n_estimators=20`, `max_depth=4`, `max_features="sqrt"`  |


The experiments also illustrate several important machine learning concepts:

- **KNN**: Feature scaling and the number of neighbours influence classification performance.

- **Gaussian Naive Bayes**: A relatively simple probabilistic model can achieve strong results on a small dataset.

- **Decision Tree**: Restricting tree depth can help control model complexity and prevent unnecessarily deep trees.

- **Random Forest**: Increasing the number of trees does not always improve accuracy, particularly on small datasets.

These results are specific to the Iris dataset and the experimental settings used. They should not be interpreted as a general ranking of the algorithms.

## Installation

Clone the repository and navigate to the project directory:

```bash
git clone https://github.com/saud_ghani/classical-ml-python.git
cd classical-ml-python
```

Initiate and activate a virtual environment:

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```
pip install numpy pandas matplotlib seaborn scikit-learn scipy jupyter pytest
```

NumPy is used for the core algorithm calculations. Scikit-learn for estimator compatibility, datasets, evaluation tools and reference implementations.

## Usage

The classifiers can be imported from the src.ml_classifiers.models package.

For example, to train the custom Random Forest classifier:

```
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.ml_classifiers.models.random_forest import RandomForestClassifier

# Load the dataset
X, y = load_iris(return_X_y=True)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Initialise and train the custom model
model = RandomForestClassifier(
    n_estimators=20,
    max_depth=4,
    max_features="sqrt",
    random_state=42
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate performance
print("Accuracy:", accuracy_score(y_test, predictions))
```

Run this example from the repository root so that the src package can be imported.

## Jupyter Notebooks

Each algorithm has a dedicated notebook containing explanations, experiments, visualisations and observations.

| Notebook                                  | Contents                                                                      |
|-------------------------------------------|-------------------------------------------------------------------------------|
| `01_knn_experiments.ipynb`                | Feature scaling, neighbour selection, cross-validation and scikit-learn comparison |
| `02_gaussian_naive_bayes_experiments.ipynb` | Probabilistic classification, model evaluation and cross-validation         |
| `03_decision_tree_experiments.ipynb`      | Tree depth, minimum samples split, model selection and evaluation            |
| `04_random_forest_experiments.ipynb`      | Number of trees, maximum depth, ensemble evaluation and scikit-learn comparison |

To explore the experiments, launch Jupyter:

```bash
jupyter notebook
```

Then open the relevant notebook from the `notebooks/` directory.

## Testing

Unit tests are included for all four implementations.

The tests cover:
- Correct training and predictions on simple datasets
- Prediction shapes and class label handling
- Probability calculations and learned statistics
- Input validation and error handling
- Reproducibility with fixed random seeds
- Decision Tree feature selection
- Random Forest tree counts and bootstrap sampling

Run the full test suite from the project root:

```
python -m pytest -v
```

The project includes 33 unit tests across the four classifiers.

## Technologies Used

- Python — Core programming language
- NumPy — Numerical calculations and algorithm implementations
- scikit-learn — Estimator interfaces, datasets, evaluation and benchmark comparisons
- Pandas — Organising experimental results
- Matplotlib and Seaborn — Visualisations and confusion matrices
- Jupyter Notebook — Interactive experiments and documentation
- pytest — Automated unit testing

## What I Learned

Implementing these algorithms helped strengthen my understanding of:

- How different classification algorithms learn from data
- Distance-based, probabilistic, tree-based and ensemble learning methods
- Recursive algorithms and data structures
- Bootstrap sampling and random feature selection
- Hyperparameter tuning using cross-validation
- Avoiding data leakage during preprocessing
- Evaluating models beyond overall accuracy
- Designing reusable Python classes
- Testing machine learning implementations
- Comparing custom implementations with established libraries

## Future Improvements

Potential extensions to this project include:
- Evaluating the classifiers on larger and more challenging datasets
- Benchmarking training and prediction times against scikit-learn
- Adding further input validation and edge-case tests
- Implementing additional classification algorithms
- Exploring model behaviour under class imbalance

## Project Purpose

This project offers a practical exploration of classical machine learning algorithms, their underlying mathematical principles and their implementation in Python.

The emphasis is on algorithmic understanding, reproducible experimentation and software testing, rather than replacing optimised machine learning libraries.

The custom implementations give an opportunity to examine the internal workings of each algorithm, while comparisons with scikit-learn offer a reference point for evaluating their behaviour and performance.