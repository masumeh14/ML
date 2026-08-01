# Breast Cancer Classification with KNN

A machine learning project that builds a K-Nearest Neighbors (KNN) classifier to predict whether a breast tumor is malignant or benign, using the Breast Cancer Wisconsin dataset from Scikit-Learn.

## Overview

The project walks through a complete, minimal ML pipeline:
1. Load and explore the dataset
2. Convert it into a structured Pandas DataFrame
3. Split features and target into train/test sets
4. Train a KNN classifier (k=1)
5. Evaluate accuracy on both training and test sets
6. Visualize the results with a bar chart

## Dataset

The **Breast Cancer Wisconsin (Diagnostic)** dataset, built into Scikit-Learn, containing 30 numeric features computed from digitized images of breast mass cell nuclei, with a binary target: malignant or benign.

## Functions

| Function | Purpose |
|---|---|
| `count_features()` | Returns the number of features in the dataset |
| `load_cancer_dataframe()` | Loads the dataset into a Pandas DataFrame |
| `get_features_and_target()` | Splits the DataFrame into features (X) and target (y) |
| `split_train_test()` | Splits data into training and test sets (75/25) |
| `build_knn_model()` | Trains a KNN classifier with `n_neighbors=1` |
| `predict_mean_sample()` | Predicts the class of the "average" sample in the dataset |
| `predict_test_set()` | Predicts labels for the entire test set |
| `evaluate_accuracy()` | Returns the model's accuracy on the test set |
| `plot_train_test_accuracy()` | Plots a bar chart comparing train vs. test accuracy |

## Tech Stack

- Python 3
- NumPy, Pandas
- Scikit-Learn (`KNeighborsClassifier`, `train_test_split`)
- Matplotlib

## Running the Project

```bash
python ML.py
```

This will print the dataset description and display a bar chart comparing training and test accuracy.

## Notes

- The model uses `n_neighbors=1`, which is prone to overfitting on training data — a good next step would be experimenting with different `k` values and comparing performance via cross-validation.
