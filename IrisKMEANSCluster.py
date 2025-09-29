import pandas as pd
from sklearn.cluster import KMeans
import matplotlib.pylab as plt

def main():
    dataset = pd.read_csv("iris.csv")
    x = dataset.iloc[:, [0,1,2,3]].values
    print(x.shape)


    model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
    y_kmeans = model.fit_predict(x)

    print("Values of y_kmeans")
    print(y_kmeans.shape)

    print("Cluster of Setosa : 0")
    for i in range(0,10):
        print(x[i], y_kmeans[i])

    print("Cluster of Versicolor : 1")
    for i in range(51,61):
        print(x[i], y_kmeans[i])

    print("Cluster of Virginica : 2")
    for i in range(101,111):
        print(x[i], y_kmeans[i])

    
if __name__ == "__main__":
    main()