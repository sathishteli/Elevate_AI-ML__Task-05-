# Task 5 Report

## Title

Decision Trees and Random Forests for Heart Disease Prediction

---

## Objective

To implement Decision Tree and Random Forest classifiers for predicting heart disease and compare their performance using accuracy, feature importance, and cross-validation.

---

## Dataset

Dataset Name:

Heart Disease Dataset

Target Variable:

```
target
```

- 1 = Heart Disease
- 0 = No Heart Disease

---

## Software Used

- Python
- Pandas
- Scikit-learn
- Matplotlib

---

## Methodology

### Step 1

Loaded the Heart Disease dataset using Pandas.

### Step 2

Separated:

- Features (X)
- Target (y)

### Step 3

Split the dataset into training and testing sets using an 80:20 ratio.

### Step 4

Trained a Decision Tree classifier.

### Step 5

Visualized the Decision Tree using Matplotlib.

### Step 6

Controlled overfitting by limiting the tree depth (`max_depth = 3`).

### Step 7

Trained a Random Forest classifier with 100 trees.

### Step 8

Compared both models using testing accuracy.

### Step 9

Analyzed feature importance obtained from the Random Forest model.

### Step 10

Performed 5-Fold Cross Validation to evaluate model stability.

---

## Results

The following outputs were obtained:

- Decision Tree Accuracy
- Decision Tree (Depth = 3) Accuracy
- Random Forest Accuracy
- Feature Importance Ranking
- Cross Validation Accuracy

The Decision Tree visualization and Feature Importance chart were also generated successfully.

---

## Observations

- Decision Trees are simple and easy to understand.
- Deep Decision Trees tend to overfit the training data.
- Restricting tree depth improves generalization.
- Random Forest significantly improves prediction accuracy.
- Feature importance helps identify the most influential attributes affecting heart disease prediction.
- Cross-validation provides a more reliable estimate of model performance.

---

## Conclusion

This task demonstrated the implementation of Decision Tree and Random Forest algorithms for classification.

The Random Forest model outperformed the Decision Tree in terms of accuracy and robustness because it combines predictions from multiple trees, reducing overfitting and improving generalization.

Tree-based models are powerful machine learning techniques for classification problems and provide valuable insights through feature importance analysis.

---

## Outcome

Successfully implemented:

- Decision Tree Classifier
- Decision Tree Visualization
- Overfitting Control
- Random Forest Classifier
- Feature Importance Analysis
- 5-Fold Cross Validation

The objectives of the task were achieved successfully.