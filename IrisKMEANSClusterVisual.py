import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pylab as plt

def main():
    dataset = pd.read_csv("iris.csv")
    x = dataset.iloc[:, [0,1,2,3]].values

    WCSS = []

    for k in range(1,11):
        model = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        model.fit(x)
        print(model.inertia_)
        WCSS.append(model.inertia_)
        
    plt.plot(range(1,11), WCSS, marker = 'o')
    plt.title("Elbow method for KMEANS")
    plt.xlabel("Value of K")
    plt.ylabel("Within Cluster Sum of Square")
    plt.grid(True)
    plt.show()

    model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
    y_kmeans = model.fit_predict(x)

    print("Values of y_kmeans")
    print(y_kmeans)
    plt.scatter(x[y_kmeans == 0,0], x[y_kmeans == 0,1], s=100, c='red', label= 'Setosa')

    plt.scatter(x[y_kmeans == 1,0], x[y_kmeans == 1,1], s=100, c='blue', label= 'Versicolor')

    plt.scatter(x[y_kmeans == 2,0], x[y_kmeans == 2,1], s=100, c='green', label= 'Virginica')

    plt.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], s=100, c='yellow', label ="centroid")

    plt.legend()
    plt.show()
    



if __name__ == "__main__":
    main()