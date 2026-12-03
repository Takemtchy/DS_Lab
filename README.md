1. Perform Simple Linear Regression using the StudyHours.csv dataset. Split the data into training and testing sets, train the regression model using study hours to predict exam scores, display the slope and intercept, evaluate the model using R² score, and plot the actual data points with the fitted regression line.

```python
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("StudyHours.csv")
X = data[["hours"]]
y = data["score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)

print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)
print("R2 score:", model.score(X_test, y_test))

# Plot data points and regression line
plt.scatter(X, y)
plt.plot(X, model.predict(X), color="red")
plt.xlabel("Study hours")
plt.ylabel("Exam score")
plt.show()
```

2. Classify Iris flowers using the K-Nearest Neighbours (KNN) algorithm. Load the Iris dataset, divide it into training and testing sets, test different values of K (1, 3, 5, 7, 9 and 11), and display the classification accuracy for each value.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

for k in [1, 3, 5, 7, 9, 11]:
    knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    acc = knn.score(X_test, y_test)
    print(f"K = {k:2d} | Accuracy = {acc:.4f}")
```

3. Implement Weighted K-Nearest Neighbours (Weighted KNN) on the Iris dataset. Compare ordinary KNN, where all neighbours have equal voting weight, with distance-weighted KNN, where nearer neighbours have greater influence. Display and compare the accuracy for different values of K.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(" K | Plain KNN | Weighted KNN")
print("-" * 30)

for k in [1, 3, 5, 7, 9, 11]:
    plain = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    weighted = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(X_train, y_train)
    print(f"{k:2d} |  {plain.score(X_test, y_test):.4f}   |   {weighted.score(X_test, y_test):.4f}")
```

5. Classify diabetes outcomes using the Gaussian Naive Bayes algorithm and the diabetes.csv dataset. Separate the input features and target column, split the dataset into training and testing sets, train the classifier, predict the test results, and evaluate the model using the confusion matrix, accuracy, precision, recall and F1-score.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

data = pd.read_csv("diabetes.csv")
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

y_pred = GaussianNB().fit(X_train, y_train).predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-score : {f1_score(y_test, y_pred):.4f}")
```

6. Classify Iris flowers using a Support Vector Machine (SVM) with a linear kernel. Load and split the Iris dataset, train the SVM classifier, predict the test data, and display the number of support vectors, confusion matrix and classification accuracy.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

svm = SVC(kernel="linear").fit(X_train, y_train)
y_pred = svm.predict(X_test)

print("Support vectors:", len(svm.support_vectors_))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Accuracy: {svm.score(X_test, y_test):.4f}")
```

7. Build a Random Forest classifier using the diabetes.csv dataset. Split the data into training and testing sets, train a forest containing 100 decision trees with a maximum depth of 5, evaluate its accuracy, and display the importance of each input feature.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("diabetes.csv")
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42).fit(
    X_train, y_train
)

print(f"Accuracy: {rf.score(X_test, y_test):.4f}\n")
print("Feature Importances:")
for name, score in zip(X.columns, rf.feature_importances_):
    print(f"{name:26s} {score:.4f}")
```

8. Perform K-Means clustering on the Iris dataset. Standardize the features, calculate and display the inertia for different cluster counts to apply the Elbow Method, create three clusters, display the size of each cluster, and plot the clusters using petal length and petal width.
```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

X = load_iris().data
X_scaled = StandardScaler().fit_transform(X)

for k in range(1, 7):
    km = KMeans(n_clusters=k, random_state=42).fit(X_scaled)
    print(f"K = {k} | Inertia = {km.inertia_:.2f}")

kmeans = KMeans(n_clusters=3, random_state=42).fit(X_scaled)
print("Cluster sizes:", np.bincount(kmeans.labels_))

plt.scatter(X[:, 2], X[:, 3], c=kmeans.labels_)
plt.xlabel("Petal length")
plt.ylabel("Petal width")
plt.title("K-Means Clustering (K = 3)")
plt.show()
```

9. Perform agglomerative hierarchical clustering on the Iris dataset. Standardize the data, select a sample of observations, generate a dendrogram using Ward linkage, display the clusters obtained by cutting the dendrogram into three groups, and compare the result with Scikit-learn hierarchical clustering on all observations.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

X = StandardScaler().fit_transform(load_iris().data)

np.random.seed(42)
idx = np.random.choice(len(X), 30, replace=False)

Z = linkage(X[idx], method="ward")
dendrogram(Z, labels=idx)
plt.title("Dendrogram (Ward Linkage)")
plt.ylabel("Distance")
plt.show()

scipy_clusters = fcluster(Z, t=3, criterion="maxclust")
sklearn_clusters = AgglomerativeClustering(n_clusters=3).fit_predict(X)

print("SciPy sample (30) cluster sizes :", np.bincount(scipy_clusters)[1:])
print("Sklearn all (150) cluster sizes :", np.bincount(sklearn_clusters))
```
