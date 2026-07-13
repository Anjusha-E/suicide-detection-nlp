import streamlit as st
import pickle

from src.text_preprocessor import preprocess_text

#load tf-idf vectorizer
with open("models/tfidf.pkl","rb") as file:
    tfidf = pickle.load(file)

#load trained model
with open("models/model.pkl","rb") as file:
    model = pickle.load(file) 

st.set_page_config(
    page_title="Suicidal Tendency Detection",
    page_icon="🧠",
    layout="centered"
) 

st.markdown("""
<style>

/* App Background */
.stApp{
    background-color:#EEF5FF;
}

/* Title */
h1{  
           
    color:#0B3D91;
    font-size:48px;
    text-align:center;
}

/* Description */
p{
    color:#2C3E50;
    font-size:23px;
}

/* Label (Enter Text) */
label{
    color:#0B3D91 !important;
    font-size:22px !important;
    font-weight:bold;
}

/* Text inside the text area */
textarea{
    color:#212121 !important;
    font-size:20px !important;
}

/* Button */
.stButton > button{
    background-color:#EC4899;   
    color:#FFFFFF;
    font-size:26px;
    font-weight:bold;
    border-radius:10px;
}

/* Button Hover */
.stButton > button:hover{
    background-color:#145DA0 !important;
    color:yellow !important;
}

</style>
""", unsafe_allow_html=True) 
     

#app title
st.title("🧠Suicidal Tendency Detection using Natural Language Processing and Machine Learning")

#app description
st.write(
    "Enter a piece of text below to analyze whether it contains language patterns "
    "associated with suicidal tendencies using NLP and Machine Learning."
    )
st.divider()

#side bar
st.sidebar.title("📌About")

st.sidebar.write("""
**Project:** Suicidal Tendency Detection

**Technique:** TF-IDF

**Best Model:** Linear SVM

**Accuracy:** 93.52%
                 
### Technologies

- Python
- Streamlit
- Scikit-learn
- NLTK
- Pandas

### Developed By

Anjusha E
""")


#text area
user_input = st.text_area(
    "📝 Enter Text",
    height =150,
    placeholder="Type or paste your text here..."
)

#predict button
if st.button("PREDICT"):
    with st.spinner("Analyzing text..."):

        #check if user entered text
        if user_input.strip() =="":
            st.warning("Please enter your text.")
        else:
            #preprocess the text
            clean_text = preprocess_text(user_input)
            #convert to tf-idf features
            vector = tfidf.transform([clean_text])
            #make prediction
            prediction = model.predict(vector) 
            #display result

            st.divider()
            st.subheader("Prediction")

            if prediction[0] == 1:
                st.error("🔴 Prediction: Suicidal")
                st.info("The model detected language patterns associated with suicidal content.")  
            else:
                st.success("🟢 Prediction: Non-Suicidal")
                st.info("The model did not detect language patterns associated with suicidal content.")

st.divider()

st.caption(
    "⚠️ Disclaimer: This application is intended for educational and research purposes only. "
    "It analyzes text using machine learning and is not intended to diagnose or replace professional mental health assessment."
)


                     
