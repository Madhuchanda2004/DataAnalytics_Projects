import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA

# 1. Load Dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

print("Original dataset shape:", df.shape)

# 2. Apply PCA (reduce to 2 components)
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(iris.data)

df_pca = pd.DataFrame(reduced_data, columns=['PC1', 'PC2'])
df_pca['species'] = iris.target

print("Reduced dataset shape:", df_pca.shape)
print(df_pca.head())

# 3. Visualization - Scatter Plot
plt.figure(figsize=(8,6))
for species, color in zip([0,1,2], ['red','green','blue']):
    subset = df_pca[df_pca['species'] == species]
    plt.scatter(subset['PC1'], subset['PC2'], label=iris.target_names[species], c=color)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Iris Dataset (2D Projection)")
plt.legend()
plt.show()
