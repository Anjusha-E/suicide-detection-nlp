import pandas as pd
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

if __name__ == "__main__":
    data = load_data("data/Suicide_Detection.csv")
    print(data.head())
    print("\nDataset Shape : ", data.shape)
    