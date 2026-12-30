
# Practical 10: Artificial Neural Network with Back Propagation

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# 1. Create Dataset
data = {
    "Study_Hours": [2, 3, 4, 5, 6, 7, 8, 9,
                    2, 3, 4, 5, 6, 7, 8, 9,
                    3, 5, 7, 8],

    "Attendance": [40, 45, 50, 55, 60, 70, 80, 90,
                   35, 48, 52, 58, 65, 75, 85, 95,
                   42, 62, 78, 88],

    "Result": ["Fail", "Fail", "Fail", "Fail",
               "Pass", "Pass", "Pass", "Pass",
               "Fail", "Fail", "Fail", "Pass",
               "Pass", "Pass", "Pass", "Pass",
               "Fail", "Pass", "Pass", "Pass"]
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

# 2. Separate Features and Target
X = df[["Study_Hours", "Attendance"]]
y = df["Result"]

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 4. Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Create ANN Model
model = MLPClassifier(
    hidden_layer_sizes=(8, 4),
    activation="relu",
    solver="lbfgs",
    max_iter=2000,
    random_state=42
)

# 6. Train ANN Model
model.fit(X_train, y_train)

# 7. Predict Results
y_pred = model.predict(X_test)

print("\nActual Results:")
print(list(y_test))

print("\nPredicted Results:")
print(list(y_pred))

# 8. Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nANN Model Accuracy:", round(accuracy * 100, 2), "%")

# 9. Predict New Student
new_student = pd.DataFrame(
    [[7, 85]],
    columns=["Study_Hours", "Attendance"]
)

new_student_scaled = scaler.transform(new_student)
prediction = model.predict(new_student_scaled)

print("\nNew Student Prediction:", prediction[0])

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=["Fail", "Pass"])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fail", "Pass"]
)

display.plot(cmap="Blues")
plt.title("ANN - Confusion Matrix")
plt.savefig("ann_graph.png")
plt.show()

# 11. Save Dataset
df.to_csv("ann_data.csv", index=False)

print("\nANN Practical Completed Successfully!")
