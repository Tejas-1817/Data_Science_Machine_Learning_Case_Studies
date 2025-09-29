from sklearn.datasets import load_iris

def main():
    dataset = load_iris

    print("INdependent(Features) variable names are : ")
    print(dataset.features_names)

    print("dependent(Lables) variable names are : ")
    print(dataset.target_names)

if __name__ == "__main__":
    main()