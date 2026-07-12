import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score,confusion_matrix,classification_report)

from data_loader import load_data

#load the preprocessed dataset
df = load_data("artifacts/preprocessed_data.csv")

#replace missing values
df["clean_text"] = df["clean_text"].fillna("")

#features
X = df["clean_text"]

#target
y = df["class"]

#load the saved TF-IDF Vectorizer
with open("models/tfidf.pkl", "rb") as file:
    tfidf = pickle.load(file)

#convert text into TF-IDF features
X = tfidf.transform(X)

#split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

#dictionary of models
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC()
}

best_model = None
best_accuracy = 0
best_model_name = ""

for name,model in models.items():
    print("================================")
    print(f"Training: {name}")
    print("================================")


    #train the model 
    model.fit(X_train,y_train)

    #make predictions
    y_pred = model.predict(X_test)

    #model Evaluation
    accuracy = accuracy_score(y_test,y_pred)
    print(f"Accuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    #check if this is the best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

#print the best model
print("\n" + "=" * 50)
print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.4f}")

#save the best model
with open("models/model.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nBest model saved successfully!")