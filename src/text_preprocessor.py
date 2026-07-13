import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

#download NLTK resources
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

#stemmer and stopwords
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    #convert to lowercase
    text = text.lower()

    #remove numbers and special characters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    #tokenize
    tokens = word_tokenize(text)

    #remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    #stemming
    tokens = [ps.stem(word) for word in tokens]

    #convert tokens back to text
    return " ".join(tokens)