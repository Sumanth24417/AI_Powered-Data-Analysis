# AI-Powered Data Analysis Project
# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, mean_squared_error

# --------------------------
# 1. Load Dataset (Iris)
# --------------------------
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("Dataset Sample:\n", df.head())

# --------------------------
# 2. Data Visualization
# --------------------------
sns.pairplot(df, hue="target", diag_kind="kde")
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.show()

# Correlation heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# --------------------------
# 3. Classification (Logistic Regression)
# --------------------------
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Classification Accuracy: {acc:.2f}")

# --------------------------
# 4. Regression (predicting petal width from other features)
# --------------------------
X_reg = df.drop(['target', 'petal width (cm)'], axis=1)
y_reg = df['petal width (cm)']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg = LinearRegression()
reg.fit(X_train_r, y_train_r)

y_pred_r = reg.predict(X_test_r)
mse = mean_squared_error(y_test_r, y_pred_r)
print(f"Regression Mean Squared Error: {mse:.4f}")

# --------------------------
# 5. Clustering (KMeans)
# --------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X)

df['Cluster'] = clusters

plt.figure(figsize=(6,4))
sns.scatterplot(x=df['petal length (cm)'], y=df['petal width (cm)'], hue=df['Cluster'], palette='Set1')
plt.title("KMeans Clustering on Petal Features")
plt.show()

print("Cluster Centers:\n", kmeans.cluster_centers_)
