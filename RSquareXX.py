from sklearn.metrics import r2_score

def main():
    y_acutal = [100,200,300,400,500]

    y_pred = [100,200,300,400,500]
    
    r2 = r2_score(y_acutal,y_pred)

    print("Actual values : ",y_acutal)
    print("Predicted values : ",y_pred)
    print("R2 values : ",r2)



if __name__ == "__main__":
    main()