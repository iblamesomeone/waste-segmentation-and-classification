from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score

# Load Iris Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_train)
kmeans_labels = kmeans.predict(X_test)

# Gaussian Mixture Model (EM)
gmm = GaussianMixture(n_components=3, random_state=42)
gmm.fit(X_train)
gmm_labels = gmm.predict(X_test)

# Evaluation
kmeans_score = adjusted_rand_score(y_test, kmeans_labels)
gmm_score = adjusted_rand_score(y_test, gmm_labels)

print("K-Means ARI Score : ", kmeans_score)
print("EM (GMM) ARI Score : ", gmm_score)

print("\nK-Means Cluster Labels : ", kmeans_labels)
print("\nEM Cluster Labels : ", gmm_labels)