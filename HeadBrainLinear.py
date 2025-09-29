import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


def MarvellousHeadBrainLinear(Datapath):
    Line = "*"*50

    df = pd.read_csv(Datapath)

    print(Line)
    print("First few records of the datasets are : ")
    print(Line)

    print(df.head())
    print(Line)

    print("Statistics information of the datasets : ")
    print(Line)
    print(df.describe())
    print(Line)

    x = df[['Head Size(cm^3)']]
    y = df[['Brain Weight(grams)']]

    print("Independent variables are : Head size")    
    print("Dependent variables are : Brain weight") 

    print("Total records in dataset : ",x.shape)   

    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=42)
    print("Dimensions of Taining dataset : ",x_train.shape)
    print("Dimensions of Testing dataset : ",x_test.shape)

    model = LinearRegression()
    model.fit(x_train,y_train)

    y_pred = model.predict(x_test)

    mse = mean_squared_error(y_test,y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test,y_pred)

    print("Mean squared error is : ",mse)
    print("Root Mean squared error is : ",rmse)
    print("R square value : ",r2)

def main():
    MarvellousHeadBrainLinear("headbrain.csv")

if __name__ == "__main__":
    main()