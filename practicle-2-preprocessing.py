
# Practical 2: Data Preprocessing

import pandas as pd

# Load dataset
df = pd.read_csv("students.csv")

print("Original Data:")
print(df)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Fill missing marks with average
df["Marks"] = df["Marks"].fillna(df["Marks"].mean())

# Display cleaned data
print("\nCleaned Data:")
print(df)

# Save cleaned dataset
df.to_csv("cleaned_students.csv", index=False)

print("\nData Preprocessing Completed Successfully!")
