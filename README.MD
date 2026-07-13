# Suicidal Tendency Detection using Natural Language Processing (NLP) and Machine Learning

## Overview

This project is an end-to-end Natural Language Processing (NLP) application developed to identify language patterns associated with suicidal tendencies from textual data. The application preprocesses text using NLP techniques, converts the processed text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency), and classifies the input using machine learning models.

Multiple classification algorithms were trained and evaluated to identify the best-performing model. The final model was integrated into a Streamlit web application, allowing users to enter text and receive real-time predictions through an interactive interface.


---

## Features

* Text preprocessing using NLTK
* Feature extraction using TF-IDF
* Comparison of multiple machine learning models
* Automatic selection of the best-performing model
* Real-time text prediction using Streamlit
* Interactive and user-friendly web interface

---

## Technologies Used

* Python
* Streamlit
* Pandas
* NumPy
* Scikit-learn
* NLTK
* Pickle

---

## Machine Learning Models

The following machine learning models were trained and evaluated:

* Multinomial Naive Bayes
* Logistic Regression
* Linear Support Vector Machine (Linear SVM)

### Best Model

| Feature            | Details                                    |
| ------------------ | ------------------------------------------ |
| Algorithm          | Linear Support Vector Machine (Linear SVM) |
| Feature Extraction | TF-IDF                                     |
| Accuracy           | **93.52%**                                 |

---

## Project Structure

```text
NLP_PROJECT/
│── app.py
│── requirements.txt
│── README.md
│── .gitignore
│
├── models/
│   ├── model.pkl
│   └── tfidf.pkl
│
├── src/
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── text_preprocessor.py
│   └── train_model.py
```

---

## Installation

### Clone the repository

```bash
git clone 
```

### Navigate to the project directory

```bash
cd suicide-detection-nlp
```

### Install the required dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit application

```bash
streamlit run app.py
```

---

## Application Workflow

1. Enter text into the application.
2. The text is preprocessed using NLP techniques.
3. TF-IDF converts the processed text into numerical features.
4. The trained Linear SVM model predicts whether the text contains language patterns associated with suicidal tendencies.
5. The prediction is displayed instantly through the Streamlit interface.

---

## Model Performance

| Model                                          |   Accuracy |
| ---------------------------------------------- | ---------: |
| Multinomial Naive Bayes                        |     89.74% |
| Logistic Regression                            |     93.38% |
| **Linear Support Vector Machine (Linear SVM)** | **93.52%** |

---

## Live Demo

https://suicidal-tendency-detection.streamlit.app/

---

## Application Preview

### Home Page

![Home Page](images/home.png)

### Prediction Result

![Prediction Result](images/prediction.png)

---

## Future Enhancements

* Improve text preprocessing techniques.
* Experiment with transformer-based models such as BERT.
* Add confidence scores for predictions.
* Extend support for multilingual text.
* Deploy using cloud platforms such as Streamlit Community Cloud or Docker.

---

## Author

**Anjusha E**

Computer Science Graduate | Data Science & AI Enthusiast


