
# Practical 12: K-Means Clustering

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1. Create dataset
data = {
    "Study_Hours": [2, 3, 4, 5, 6, 7, 8, 9],
    "Marks": [40, 45, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

# 2. Select features
X = df[["Study_Hours", "Marks"]]

# 3. Apply K-Means
model = KMeans(n_clusters=2, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X)

# 4. Display results
print("K-Means Clustering Results:")
print(df)

# 5. Visualize clusters
plt.figure(figsize=(7, 5))

plt.scatter(
    df["Study_Hours"],
    df["Marks"],
    c=df["Cluster"],
    cmap="viridis",
    s=100
)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("K-Means Clustering")
plt.grid(True)

# 6. Save graph
plt.savefig("kmeans_graph.png")
plt.show()

# 7. Save dataset
df.to_csv("kmeans_data.csv", index=False)

print("K-Means Clustering Completed Successfully!")
