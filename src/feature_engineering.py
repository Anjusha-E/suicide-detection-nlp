import pickle
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from data_loader import load_data

#load the preprocessed dataset
df = load_data("artifacts/preprocessed_data.csv")



#replace missing values
df["clean_text"] = df["clean_text"].fillna("")

#select features and targets
#Features
X = df["clean_text"]

#taget
y = df["class"]

#create TF-IDF vectorizer
tfidf = TfidfVectorizer(max_features=5000)

#learn vocabulary and transform text into numerical features
X = tfidf.fit_transform(X)

#split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#verify the split
print("Training Data Shape :", X_train.shape)
print("Testing Data Shape  :", X_test.shape)

#save the tf-idf vectorizer
with open("models/tfidf.pkl", "wb") as file :
    pickle.dump(tfidf,file)
print("\nTF-IDF Vectorizer saved successfully!")