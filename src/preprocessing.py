import re
import nltk
import pandas as pd

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from data_loader import load_data

#nltk downloads
nltk.download("stopwords")

#stemmer and stopwords
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

#preprocessing function
def preprocess_text(text):
    """
    Cleans and preprocesses text 
    """
    if pd.isna(text):
        return ""
    
    #convert to lowercase
    text = text.lower()

    #remove special characters and numbers
    text = re.sub(r"[^a-zA-Z]", " ", text)

    #tokenize
    tokens = text.split()

    #remove stopwords
    tokens = [word for word in tokens if word not in stop_words]
    
    #stemming
    tokens = [ps.stem(word) for word in tokens]
    
    #convert tokenze back to text
    text = " ".join(tokens)

    return text


if __name__ == "__main__":

    #load the cleaned dataset
    df = load_data("artifacts/cleaned_data.csv")

    #apply preprocessing to complete data
    df["clean_text"] = df["text"].apply(preprocess_text)

    #display original and cleaned dataset
    print(df[['text' , 'clean_text']].head())

    #save the preprocessed dataset
    df.to_csv("artifacts/preprocessed_data.csv",index = False)

    print("\nPreprocessed data saved successfully!")
