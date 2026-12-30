
# Practical 6: Linear Regression

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Create student dataset
data = {
    'Study_Hours': [1, 2, 3, 4, 5, 6, 7, 8],
    'Marks': [35, 40, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

print("Original Student Data:")
print(df)

# 2. Prepare input and output
X = df[['Study_Hours']]
y = df['Marks']

# 3. Create regression model
model = LinearRegression()

# 4. Train the model
model.fit(X, y)

# 5. Predict marks
df['Predicted_Marks'] = model.predict(X)

print("\nPredicted Student Marks:")
print(df)

# 6. Predict marks for 9 study hours
new_hours = pd.DataFrame({'Study_Hours': [9]})
prediction = model.predict(new_hours)

print("\nPredicted Marks for 9 Study Hours:")
print(round(prediction[0], 2))

# 7. Display regression graph
plt.figure(figsize=(7, 4))
plt.scatter(X, y, label='Actual Marks')
plt.plot(X, model.predict(X), color='red',
         label='Regression Line')

plt.title("Study Hours vs Student Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.legend()
plt.grid(True)

# 8. Save graph
plt.savefig("regression_graph.png")
plt.show()

# 9. Save predicted data
df.to_csv("regression_data.csv", index=False)

print("\nRegression Analysis Completed Successfully!")
