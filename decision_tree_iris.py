# Decision Tree Classification - Iris Dataset

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score, classification_report

# -----------------------------
# Step 1: Load the dataset
# -----------------------------
data = pd.read_csv("iris.csv")

print("Dataset Preview:")
print(data.head())

print("\nColumn Names:")
print(data.columns)

# -----------------------------
# Step 2: Separate features & target
# -----------------------------
X = data.drop("species", axis=1)
y = data["species"]

# -----------------------------
# Step 3: Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Step 4: Train Decision Tree (before pruning)
# -----------------------------
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)

# -----------------------------
# Step 5: Evaluation (before pruning)
# -----------------------------
y_pred = dt.predict(X_test)

print("\n=== Before Pruning ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred, average="weighted"))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Step 6: Visualize Decision Tree (before pruning)
# -----------------------------
plt.figure(figsize=(18, 10))
plot_tree(
    dt,
    feature_names=X.columns,
    class_names=dt.classes_,
    filled=True
)
plt.title("Decision Tree (Before Pruning)")
plt.show()

# -----------------------------
# Step 7: Train Pruned Decision Tree
# -----------------------------
dt_pruned = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)
dt_pruned.fit(X_train, y_train)

# -----------------------------
# Step 8: Evaluation (after pruning)
# -----------------------------
y_pred_pruned = dt_pruned.predict(X_test)

print("\n=== After Pruning ===")
print("Accuracy:", accuracy_score(y_test, y_pred_pruned))
print("F1-score:", f1_score(y_test, y_pred_pruned, average="weighted"))

print("\nClassification Report (Pruned Tree):")
print(classification_report(y_test, y_pred_pruned))

# -----------------------------
# Step 9: Visualize Pruned Decision Tree
# -----------------------------
plt.figure(figsize=(18, 10))
plot_tree(
    dt_pruned,
    feature_names=X.columns,
    class_names=dt_pruned.classes_,
    filled=True
)
plt.title("Decision Tree (After Pruning)")
plt.show()
