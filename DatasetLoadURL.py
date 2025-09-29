import pandas as pd

def main():
    url = "https://archive.ics.uci.edu/m1/machine-learning-databases/iris/iris.data"

    header = ['sepal_leangth', 'sepal_width', 'petal_leangth', 'petal_width', 'class']

    dataset = pd.read_csv(url, names=header )

    print(dataset.head())

if __name__ == "__main__":
    main()