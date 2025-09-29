import pandas as pd

def main():
    df = pd.read_csv("iris.csv")
    print("Dataset loaded succesfully")
    print("Dimensions of data set : ",df.shape)


    print(df["variety"])
    #print(df["sepal.length"].head())

    df["variety"] = df["variety"].map({'Setosa' : 0, 'Sersicolor' : 1, 'Virginica' : 2})
    print(df["variety"])

    X = df.drop("variety", axis='columns')
    Y = df["variety"]

    print("Independent variable dimension : ",X.shape)
    print("Dependent variable dimension : ",Y.shape)


if __name__ == "__main__":
    main()