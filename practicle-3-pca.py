
# Practical 3: Principal Component Analysis (PCA)

import pandas as pd
import numpy as np

# 1. Create student dataset
data = {
    'Maths': [80, 70, 90, 60, 85],
    'Science': [75, 65, 95, 55, 80],
    'English': [85, 75, 88, 65, 90]
}

df = pd.DataFrame(data)

print("Original Data:")
print(df)

# 2. Standardize the data
mean = df.mean()
std = df.std(ddof=0)

scaled_data = (df - mean) / std

# 3. Calculate covariance matrix
cov_matrix = np.cov(scaled_data, rowvar=False)

# 4. Calculate eigenvalues and eigenvectors
values, vectors = np.linalg.eigh(cov_matrix)

# 5. Sort eigenvalues
idx = np.argsort(values)[::-1]
vectors = vectors[:, idx]

# 6. Select two principal components
pca_data = scaled_data.values @ vectors[:, :2]

# 7. Display reduced data
result = pd.DataFrame(
    pca_data,
    columns=['PC1', 'PC2']
)

print("\nPCA Reduced Data:")
print(result)

# 8. Save result
result.to_csv("pca_result.csv", index=False)

print("\nPCA Completed Successfully!")
