# pip install pandas matplotlib scikit-learn scipy

# -----------------------------------------------------
# Agglomerative (Hierarchical) Clustering - Python
# -----------------------------------------------------

# Step 1️⃣: Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Step 2️⃣: Load your cleaned dataset
# Make sure your dataset is already cleaned and saved as 'cleaned_dataset.csv'
data = pd.read_csv("./data/cleaned_dataset.csv")

print("✅ Dataset loaded successfully!")
print("Shape of data:", data.shape)
print("\nFirst few rows:\n", data.head())

# Step 3️⃣: Select only numeric columns
X = data.select_dtypes(include=['float64', 'int64'])
if X.empty:
    raise ValueError("No numeric columns found for clustering. Please check your dataset.")

# Step 4️⃣: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5️⃣: Plot the dendrogram to visualize hierarchical merging
linked = linkage(X_scaled, method='ward')
plt.figure(figsize=(10, 6))
dendrogram(linked, truncate_mode='level', p=5)
plt.title('Dendrogram for Agglomerative Clustering')
plt.xlabel('Data Points')
plt.ylabel('Distance')
plt.show()

# Step 6️⃣: Perform Agglomerative Clustering
num_clusters = int(input("Enter the number of clusters you want: "))
agg = AgglomerativeClustering(n_clusters=num_clusters, metric='euclidean', linkage='ward')
labels = agg.fit_predict(X_scaled)

# Step 7️⃣: Add the cluster labels to the dataset
data['Cluster'] = labels

print("\n✅ Data with Cluster Labels:")
print(data.head())

# Step 8️⃣: Visualize clusters (using first two numeric columns)
if X.shape[1] >= 2:
    plt.figure(figsize=(8, 5))
    plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='rainbow', s=50, edgecolor='black')
    plt.title('Agglomerative Clustering Results')
    plt.xlabel(X.columns[0])
    plt.ylabel(X.columns[1])
    plt.show()
else:
    print("Not enough numeric features to plot clusters.")

# # -----------------------------------------------------
# # Agglomerative Clustering - Grocery Example
# # -----------------------------------------------------

# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import StandardScaler
# from sklearn.cluster import AgglomerativeClustering
# from scipy.cluster.hierarchy import dendrogram, linkage

# # Step 1️⃣: Create the grocery dataset
# data = pd.DataFrame({
#     'Milk':    [1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
#     'Butter':  [0, 1, 1, 0, 1, 1, 0, 1, 1, 0],
#     'Bread':   [1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
#     'Eggs':    [0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
#     'Cheese':  [0, 0, 1, 0, 1, 0, 1, 1, 0, 1]
# })

# print("✅ Grocery dataset created:")
# print(data)

# # Step 2️⃣: Standardize the data
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(data.T)  # Transpose so items are clustered

# # Step 3️⃣: Plot dendrogram to see hierarchical clustering
# linked = linkage(X_scaled, method='ward')
# plt.figure(figsize=(8, 5))
# dendrogram(linked, labels=data.columns, orientation='top')
# plt.title('Dendrogram of Grocery Items')
# plt.xlabel('Items')
# plt.ylabel('Distance')
# plt.show()

# # Step 4️⃣: Perform Agglomerative Clustering
# num_clusters = int(input("Enter the number of clusters you want: "))
# agg = AgglomerativeClustering(n_clusters=num_clusters, affinity='euclidean', linkage='ward')
# labels = agg.fit_predict(X_scaled)

# # Step 5️⃣: Display cluster labels for each item
# clustered_items = pd.DataFrame({'Item': data.columns, 'Cluster': labels})
# print("\n✅ Clustered Items:")
# print(clustered_items)
