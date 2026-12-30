
# Practical 1: Import and Export Data using Pandas

import pandas as pd

# Create student dataset
data = {
    "Name": ["Amit", "Riya", "Neha"],
    "Marks": [80, 75, 90]
}

df = pd.DataFrame(data)

print("Original Data:")
print(df)

# Export data to CSV file
df.to_csv("students.csv", index=False)

print("\nData exported successfully!")

# Import data from CSV file
new_df = pd.read_csv("students.csv")

print("\nImported Data:")
print(new_df)

print("\nProgram executed successfully!")
