# =====================================================
# Sentiment Analysis | ML + LSTM
# Optuna + MLflow (F1 Optimized + Train/Test F1 Logged)
# =====================================================

import os
import re
import time
import warnings
warnings.filterwarnings("ignore")

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import numpy as np
import pandas as pd
import nltk
import mlflow
import mlflow.sklearn
import mlflow.keras
import optuna
from optuna.integration.mlflow import MLflowCallback
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.optimizers import Adam

# ========================
# NLP SETUP
# ========================
nltk.download("stopwords")
nltk.download("wordnet")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
LEMMATIZER = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\bnot\s+(\w+)", r"not_\1", text)
    text = re.sub(r"[^a-z_\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = " ".join(w for w in text.split() if w not in STOP_WORDS)
    return " ".join(LEMMATIZER.lemmatize(w) for w in text.split())

# ========================
# LOAD DATA
# ========================
DATA_PATH = r"C:\Users\bmoha\OneDrive\Desktop\Innomatics\MLOps Project\reviews_data_dump\reviews_badminton\data.csv"
df = pd.read_csv(DATA_PATH)

df = df[df["Ratings"] != 3]
df["sentiment"] = df["Ratings"].apply(lambda x: 1 if x >= 4 else 0)
df["text"] = df["Review Title"].fillna("") + " " + df["Review text"].fillna("")
df["processed_text"] = df["text"].apply(preprocess)

X = df["processed_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ========================
# BASE PIPELINE
# ========================
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,3))),
    ("model", LogisticRegression())
])

# ========================
# OPTUNA OBJECTIVES (F1)
# ========================
def obj_logreg(trial):
    pipeline.set_params(
        tfidf__max_features=trial.suggest_int("max_features", 3000, 10000, 1000),
        model=LogisticRegression(
            C=trial.suggest_float("C", 0.01, 10, log=True),
            max_iter=1000
        )
    )
    return cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1").mean()

def obj_svm(trial):
    pipeline.set_params(
        tfidf__max_features=trial.suggest_int("max_features", 3000, 10000, 1000),
        model=LinearSVC(C=trial.suggest_float("C", 0.1, 10, log=True))
    )
    return cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1").mean()

def obj_nb(trial):
    pipeline.set_params(
        tfidf__max_features=trial.suggest_int("max_features", 3000, 10000, 1000),
        model=MultinomialNB(alpha=trial.suggest_float("alpha", 0.1, 1.0))
    )
    return cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1").mean()

def obj_rf(trial):
    pipeline.set_params(
        tfidf__max_features=trial.suggest_int("max_features", 3000, 10000, 1000),
        model=RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 300, 50),
            max_depth=trial.suggest_int("max_depth", 5, 30),
            random_state=42,
            n_jobs=-1
        )
    )
    return cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1").mean()

def obj_lstm(trial):
    max_words = trial.suggest_int("max_words", 8000, 12000, 2000)
    max_len = trial.suggest_int("max_len", 100, 150, 25)

    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(X_train)
    X_pad = pad_sequences(tokenizer.texts_to_sequences(X_train), maxlen=max_len)

    model = Sequential([
        Embedding(max_words, 128, input_length=max_len),
        LSTM(128),
        Dropout(0.3),
        Dense(1, activation="sigmoid")
    ])

    model.compile(optimizer=Adam(), loss="binary_crossentropy", metrics=["accuracy"])
    history = model.fit(X_pad, y_train, epochs=2, batch_size=64, verbose=0)

    return max(history.history["accuracy"])

OBJECTIVES = {
    "LogisticRegression": obj_logreg,
    "LinearSVC": obj_svm,
    "NaiveBayes": obj_nb,
    "RandomForest": obj_rf,
    "LSTM": obj_lstm
}


mlflow.set_experiment("Sentiment_Analysis")
results = {}
model_dict = {
    "LogisticRegression": 0,
    "LinearSVC": 1,
    "NaiveBayes": 2,
    "RandomForest": 3,
    "LSTM": 4
}

# ========================
# TRAIN + LOG
# ========================
for model_name, objective in OBJECTIVES.items():

    mlflow_cb = MLflowCallback(metric_name="cv_f1", mlflow_kwargs={"nested": True})

    print(f"\n--- {model_name} ---")

    start_fit = time.time()
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10, callbacks=[mlflow_cb])
    fit_time = time.time() - start_fit

    best_params = study.best_params
    best_cv = study.best_value

    with mlflow.start_run(run_name=model_name):

        mlflow.log_params(best_params)
        mlflow.log_metric("cv_f1", best_cv)

        # ========== LOGISTIC REGRESSION ==========
        if model_name == "LogisticRegression":
            pipeline.set_params(
                tfidf__max_features=best_params["max_features"],
                model=LogisticRegression(C=best_params["C"], max_iter=1000)
            )
            pipeline.fit(X_train, y_train)

            start_test = time.time()
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - start_test

            y_pred_train = pipeline.predict(X_train)

        # ========== LINEAR SVC ==========
        elif model_name == "LinearSVC":
            pipeline.set_params(
                tfidf__max_features=best_params["max_features"],
                model=LinearSVC(C=best_params["C"])
            )
            pipeline.fit(X_train, y_train)

            start_test = time.time()
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - start_test

            y_pred_train = pipeline.predict(X_train)

        # ========== NAIVE BAYES ==========
        elif model_name == "NaiveBayes":
            pipeline.set_params(
                tfidf__max_features=best_params["max_features"],
                model=MultinomialNB(alpha=best_params["alpha"])
            )
            pipeline.fit(X_train, y_train)

            start_test = time.time()
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - start_test

            y_pred_train = pipeline.predict(X_train)

        # ========== RANDOM FOREST ==========
        elif model_name == "RandomForest":
            pipeline.set_params(
                tfidf__max_features=best_params["max_features"],
                model=RandomForestClassifier(
                    n_estimators=best_params["n_estimators"],
                    max_depth=best_params["max_depth"],
                    random_state=42,
                    n_jobs=-1
                )
            )
            pipeline.fit(X_train, y_train)

            start_test = time.time()
            y_pred = pipeline.predict(X_test)
            test_time = time.time() - start_test

            y_pred_train = pipeline.predict(X_train)

        # ========== LSTM ==========
        elif model_name == "LSTM":
            tokenizer = Tokenizer(num_words=best_params["max_words"])
            tokenizer.fit_on_texts(X_train)

            X_train_pad = pad_sequences(tokenizer.texts_to_sequences(X_train),
                                        maxlen=best_params["max_len"])
            X_test_pad = pad_sequences(tokenizer.texts_to_sequences(X_test),
                                       maxlen=best_params["max_len"])

            model = Sequential([
                Embedding(best_params["max_words"], 128,
                          input_length=best_params["max_len"]),
                LSTM(128),
                Dropout(0.3),
                Dense(1, activation="sigmoid")
            ])

            model.compile(optimizer=Adam(), loss="binary_crossentropy", metrics=["accuracy"])
            model.fit(X_train_pad, y_train, epochs=2, batch_size=64, verbose=0)

            start_test = time.time()
            y_pred = (model.predict(X_test_pad) > 0.5).astype(int).ravel()
            test_time = time.time() - start_test

            y_pred_train = (model.predict(X_train_pad) > 0.5).astype(int).ravel()

        # ========== METRICS ==========
        train_acc = accuracy_score(y_train, y_pred_train)
        test_acc = accuracy_score(y_test, y_pred)
        train_f1 = f1_score(y_train, y_pred_train)
        test_f1 = f1_score(y_test, y_pred)

        # ========== SAVE MODEL ==========
        if model_name != "LSTM":
            model_path = f"{model_name}.pkl"
            joblib.dump(pipeline, model_path)
            model_size = os.path.getsize(model_path)
            mlflow.sklearn.log_model(
                pipeline,
                name=f"{model_name}_sentiment_model",
                registered_model_name=f"Sentiment_{model_name}_Best"
            )
        else:
            model_path = "LSTM_model.h5"
            model.save(model_path)
            model_size = os.path.getsize(model_path)
            mlflow.keras.log_model(
                model,
                name="LSTM_sentiment_model",
                registered_model_name="Sentiment_LSTM_Best"
            )

        os.remove(model_path)

        # ========== LOG METRICS ==========
        mlflow.log_metric("train_accuracy", train_acc)
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("train_f1", train_f1)
        mlflow.log_metric("test_f1", test_f1)
        mlflow.log_metric("fit_time", fit_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size_bytes", model_size)
        mlflow.log_metric("model_id", model_dict[model_name])

        results[model_name] = {
            "best_cv_f1": best_cv,
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "train_f1": train_f1,
            "test_f1": test_f1,
            "fit_time": fit_time,
            "test_time": test_time,
            "model_size_bytes": model_size
        }

print("\n--- Training Complete ---")
print("\nSummary:")
for model_name, m in results.items():
    print(
        f"{model_name}: CV_F1={m['best_cv_f1']:.4f}, "
        f"TrainAcc={m['train_accuracy']:.4f}, "
        f"TestAcc={m['test_accuracy']:.4f}, "
        f"TrainF1={m['train_f1']:.4f}, "
        f"TestF1={m['test_f1']:.4f}, "
        f"FitTime={m['fit_time']:.2f}s, "
        f"TestTime={m['test_time']:.2f}s, "
        f"ModelSize={m['model_size_bytes']} bytes"
    )