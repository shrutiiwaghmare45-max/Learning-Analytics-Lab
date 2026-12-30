
# Practical 7: Decision Tree Classification

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Create dataset
data = {
    'Study_Hours': [2, 3, 5, 6, 7, 1, 4, 8, 9, 2,
                    6, 7, 3, 8, 5, 1, 9, 4, 7, 2],
    'Attendance': [40, 50, 70, 80, 90, 30, 60, 95, 98, 45,
                   85, 90, 55, 92, 75, 25, 99, 65, 88, 35],
    'Previous_Marks': [30, 40, 65, 70, 85, 25, 55, 90, 95, 35,
                       75, 80, 45, 92, 68, 20, 98, 60, 82, 28],
    'Result': [0, 0, 1, 1, 1, 0, 0, 1, 1, 0,
               1, 1, 0, 1, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# 2. Select input and output
X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Result']

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. Create Decision Tree model
model = DecisionTreeClassifier(
    criterion='gini', max_depth=3, random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Predict result
y_pred = model.predict(X_test)

print("\nActual Results:")
print(y_test.values)

print("\nPredicted Results:")
print(y_pred)

# 7. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100, "%")

# 8. Visualize Decision Tree
plt.figure(figsize=(12, 7))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=['Fail', 'Pass'],
    filled=True,
    rounded=True
)
plt.title("Decision Tree Classification")
plt.savefig("decision_tree.png", dpi=300, bbox_inches='tight')
plt.show()

# 9. Predict new student
new_student = pd.DataFrame(
    [[7, 85, 80]],
    columns=X.columns
)

prediction = model.predict(new_student)

print("\nNew Student Prediction:")
print("Pass" if prediction[0] == 1 else "Fail")

# 10. Save dataset
df.to_csv("decision_tree_data.csv", index=False)

print("\nDecision Tree Practical Completed Successfully!")
