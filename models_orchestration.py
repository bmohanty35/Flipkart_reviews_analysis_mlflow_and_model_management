# =====================================================
# Sentiment Analysis Orchestration Pipeline
# LinearSVC + TF-IDF
# Prefect Workflow
# =====================================================

import pandas as pd
import re
import nltk
import joblib

from prefect import task, flow

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score


# ================================
# HYPERPARAMETERS (FROM OPTUNA)
# ================================
HYPERPARAMETERS = {
    "C": 0.5361192203228953,
    "max_features": 4000
}


# ================================
# NLP SETUP
# ================================
nltk.download("stopwords")
nltk.download("wordnet")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
LEMMATIZER = WordNetLemmatizer()


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)

    # Negation handling
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)

    text = re.sub(r"[^a-z_\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = [
        LEMMATIZER.lemmatize(w)
        for w in text.split()
        if w not in STOP_WORDS
    ]

    return " ".join(words)


# ================================
# TASKS
# ================================

@task
def load_data(path):
    return pd.read_csv(path)


@task
def prepare_dataset(df):
    df = df[df["Ratings"] != 3]
    df["sentiment"] = df["Ratings"].apply(lambda x: 1 if x >= 4 else 0)
    df["text"] = df["Review Title"].fillna("") + " " + df["Review text"].fillna("")
    df["processed_text"] = df["text"].apply(preprocess)

    X = df["processed_text"]
    y = df["sentiment"]
    return X, y


@task
def split_data(X, y):
    return train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )


@task
def vectorize_text(X_train, X_test, max_features):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 3)
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, vectorizer


@task
def train_model(X_train_vec, y_train, hyperparameters):
    model = LinearSVC(C=hyperparameters["C"])
    model.fit(X_train_vec, y_train)
    return model


@task
def evaluate_model(model, X_train_vec, y_train, X_test_vec, y_test):
    train_pred = model.predict(X_train_vec)
    test_pred = model.predict(X_test_vec)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    train_f1 = f1_score(y_train, train_pred)
    test_f1 = f1_score(y_test, test_pred)

    return train_acc, test_acc, train_f1, test_f1



# ================================
# FLOW
# ================================

@flow(name="Sentiment Training Flow")
def sentiment_workflow():

    DATA_PATH = r"C:\Users\bmoha\OneDrive\Desktop\Innomatics\MLOps Project\reviews_data_dump\reviews_badminton\data.csv"

    df = load_data(DATA_PATH)

    X, y = prepare_dataset(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train_vec, X_test_vec, vectorizer = vectorize_text(
        X_train,
        X_test,
        HYPERPARAMETERS["max_features"]
    )

    model = train_model(
        X_train_vec,
        y_train,
        HYPERPARAMETERS
    )

    train_acc, test_acc, train_f1, test_f1 = evaluate_model(
        model,
        X_train_vec,
        y_train,
        X_test_vec,
        y_test
    )

    print("\nTraining Accuracy:", train_acc)
    print("Testing Accuracy :", test_acc)
    print("Training F1      :", train_f1)
    print("Testing F1       :", test_f1)
    print("\nModel saved as model.pkl")
    print("Vectorizer saved as vectorizer.pkl")


# ================================
# RUN
# ================================
if __name__ == "__main__":
    sentiment_workflow.serve(
        name="sentiment-training-deployment",
        cron="* * * * *"   # every minute
    )