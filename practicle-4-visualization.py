
# Practical 4: Data Visualization

import pandas as pd
import matplotlib.pyplot as plt

# 1. Create student dataset
data = {
    'Name': ['Amit', 'Riya', 'Neha', 'Rahul', 'Priya'],
    'Marks': [80, 75, 90, 65, 85]
}

df = pd.DataFrame(data)

print("Student Data:")
print(df)

# 2. Bar Chart
plt.figure(figsize=(6, 4))
plt.bar(df['Name'], df['Marks'])
plt.title("Student Marks - Bar Chart")
plt.xlabel("Student Name")
plt.ylabel("Marks")
plt.savefig("bar_chart.png")
plt.show()

# 3. Line Chart
plt.figure(figsize=(6, 4))
plt.plot(df['Name'], df['Marks'], marker='o')
plt.title("Student Marks - Line Chart")
plt.xlabel("Student Name")
plt.ylabel("Marks")
plt.savefig("line_chart.png")
plt.show()

# 4. Scatter Plot
plt.figure(figsize=(6, 4))
plt.scatter(df['Name'], df['Marks'])
plt.title("Student Marks - Scatter Plot")
plt.xlabel("Student Name")
plt.ylabel("Marks")
plt.savefig("scatter_plot.png")
plt.show()

# 5. Histogram
plt.figure(figsize=(6, 4))
plt.hist(df['Marks'], bins=5, edgecolor='black')
plt.title("Marks Distribution")
plt.xlabel("Marks")
plt.ylabel("Frequency")
plt.savefig("histogram.png")
plt.show()

# 6. Save dataset
df.to_csv("visualization_data.csv", index=False)

print("\nData Visualization Completed Successfully!")
