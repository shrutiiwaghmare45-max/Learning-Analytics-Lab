
# Practical 5: Correlation Analysis

import pandas as pd
import matplotlib.pyplot as plt

# 1. Create student dataset
data = {
    'Student': ['Amit', 'Riya', 'Neha', 'Rahul', 'Priya'],
    'Study_Hours': [2, 3, 5, 4, 6],
    'Marks': [50, 60, 85, 70, 95]
}

df = pd.DataFrame(data)

# 2. Display original data
print("Original Student Data:")
print(df)

# 3. Calculate correlation
correlation = df['Study_Hours'].corr(df['Marks'])

print("\nCorrelation Value:")
print(round(correlation, 2))

# 4. Interpret correlation
if correlation > 0:
    print("Positive Correlation")
elif correlation < 0:
    print("Negative Correlation")
else:
    print("No Correlation")

# 5. Create scatter plot
plt.figure(figsize=(6, 4))
plt.scatter(df['Study_Hours'], df['Marks'])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.grid(True)

# 6. Save graph
plt.savefig("correlation_graph.png")
plt.show()

# 7. Save dataset
df.to_csv("correlation_data.csv", index=False)

print("\nCorrelation Analysis Completed Successfully!")
