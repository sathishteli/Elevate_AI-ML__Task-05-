# ==========================================
# Task 5: Decision Trees and Random Forests
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("heart.csv")

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================================
# 1. Decision Tree Classifier
# =====================================================
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("Decision Tree Accuracy:",
      round(accuracy_score(y_test, dt_pred), 4))

# =====================================================
# Visualize Decision Tree
# =====================================================
plt.figure(figsize=(20,10))

plot_tree(
    dt,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree")
plt.show()

# =====================================================
# 2. Control Overfitting
# =====================================================
dt_depth3 = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

dt_depth3.fit(X_train, y_train)

depth3_pred = dt_depth3.predict(X_test)

print("Decision Tree (Depth=3) Accuracy:",
      round(accuracy_score(y_test, depth3_pred),4))

# =====================================================
# 3. Random Forest
# =====================================================
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("Random Forest Accuracy:",
      round(accuracy_score(y_test, rf_pred),4))

# =====================================================
# 4. Feature Importance
# =====================================================
importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nFeature Importance:")
print(importance)

# Plot Feature Importance
plt.figure(figsize=(8,6))

importance.plot(kind="bar")

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()

# =====================================================
# 5. Cross Validation
# =====================================================
dt_cv = cross_val_score(dt_depth3, X, y, cv=5)

rf_cv = cross_val_score(rf, X, y, cv=5)

print("\nDecision Tree CV Accuracy:",
      round(dt_cv.mean(),4))

print("Random Forest CV Accuracy:",
      round(rf_cv.mean(),4))