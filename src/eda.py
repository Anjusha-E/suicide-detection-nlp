#exploratory data analysis - understand the dataset
import pandas as pd

from data_loader import load_data

def explore_data(df):
    print("First 5 rows :",df.head())
    print("\nDataset Shape :",df.shape)
    print("\nColumn Names :",df.columns)
    print("\nDataset Info :")
    df.info()
    print("\nMissing Values :",df.isnull().sum())
    print("\nDuplicate Rows :",df.duplicated().sum())
    print("\nClass Distributions :",df["class"].value_counts())

if __name__ == "__main__":
    data = load_data("data/Suicide_Detection.csv")
    explore_data(data)    