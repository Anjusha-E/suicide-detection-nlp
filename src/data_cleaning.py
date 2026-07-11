import pandas as pd

from data_loader import load_data

def clean_data(df):
    #remove unnecessary column
    df = df.drop("Unnamed: 0", axis=1)

    #encode target variables
    df['class'] = df['class'].map({
        "non-suicide" : 0,
        "suicide" : 1
    })

    #save cleaned dataset
    df.to_csv("artifacts/cleaned_data.csv",index=False)


    return df


if __name__ == "__main__":
    data = load_data("data/Suicide_Detection.csv")

    cleaned_data = clean_data(data)

    print(cleaned_data.head())