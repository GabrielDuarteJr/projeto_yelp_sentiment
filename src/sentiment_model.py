import argparse
import math
import re
import string
import warnings
from collections import Counter
from pathlib import Path

import joblib
import kagglehub
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import spacy
from spacy.cli import download as spacy_download
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

SENTIMENT_MAP = {"negative": 0, "regular": 1, "positive": 2}
INV_SENTIMENT_MAP = {v: k for k, v in SENTIMENT_MAP.items()}


# ==============================================================
# 🔧 DOWNLOAD AUTOMÁTICO DAS DEPENDÊNCIAS (NLTK + SPACY)
# ==============================================================

def ensure_nltk():
    """Baixa stopwords, punkt e punkt_tab automaticamente."""

    # stopwords
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")

    # punkt (antigo)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    # punkt_tab (novo — obrigatório desde 2024+)
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")


def ensure_spacy():
    """Baixa o modelo en_core_web_sm automaticamente, se necessário."""
    try:
        spacy.load("en_core_web_sm")
    except:
        print("🔽 Baixando modelo SpaCy 'en_core_web_sm'...")
        spacy_download("en_core_web_sm")


# Executa downloads na primeira vez
ensure_nltk()
ensure_spacy()

# Carrega modelo SpaCy
nlp = spacy.load("en_core_web_sm")


# ==============================================================
# 📥 CARREGAR DATASET
# ==============================================================

def load_dataset(nrows=10000, data_path=None):
    """
    Carrega o dataset Yelp:
    - Se data_path for informado, lê o JSON local
    - Caso contrário, baixa com kagglehub automaticamente
    """
    if data_path:
        file_path = data_path
    else:
        path = kagglehub.dataset_download("yelp-dataset/yelp-dataset")
        file_path = f"{path}/yelp_academic_dataset_review.json"

    df = pd.read_json(file_path, lines=True, nrows=nrows)
    return df


# ==============================================================
# 🎭 CRIAR COLUNA DE SENTIMENTO
# ==============================================================

def add_sentiment_column(df):
    def map_stars(stars):
        if stars <= 2:
            return "negative"
        elif stars == 3:
            return "regular"
        return "positive"

    df["sentiment"] = df["stars"].apply(map_stars)
    return df


# ==============================================================
# 🧼 PRÉ-PROCESSAMENTO
# ==============================================================

def preprocess_texts(df):
    # lowercase
    df["clean_text"] = df["text"].astype(str).apply(lambda x: x.lower())

    # remove dígitos
    df["clean_text"] = df["clean_text"].apply(lambda x: re.sub(r"\d+", "", x))

    # remove stopwords
    stopwords = nltk.corpus.stopwords.words("english")
    df["clean_text"] = df["clean_text"].apply(
        lambda x: " ".join([w for w in x.split() if w not in stopwords])
    )

    # lematização
    df["lemmas"] = df["clean_text"].apply(
        lambda text: " ".join([token.lemma_ for token in nlp(text)])
    )

    # remove pontuação
    punctuation = string.punctuation.strip()
    df["lemmas"] = df["lemmas"].apply(
        lambda x: "".join([ch for ch in x if ch not in punctuation])
    )

    # tokenização
    df["tokens"] = df["lemmas"].apply(word_tokenize)

    # remoção de palavras raras
    all_texts = " ".join(df["lemmas"].tolist())
    words = all_texts.lower().split()
    frequency = Counter(words)

    min_freq = 5
    common_words = {word for word, freq in frequency.items() if freq >= min_freq}

    df["lemmas"] = df["lemmas"].apply(
        lambda x: " ".join([w for w in x.split() if w.lower() in common_words])
    )

    return df


# ==============================================================
# 🧠 TREINO DO MODELO
# ==============================================================

def train_model(df):
    y = df["sentiment"].map(SENTIMENT_MAP).values
    X = df["lemmas"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=5
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
        multi_class="multinomial"
    )

    model.fit(X_train_tfidf, y_train)

    # avaliação
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    f1w = f1_score(y_test, y_pred, average="weighted")

    print("\n===== AVALIAÇÃO =====")
    print(f"Acurácia: {acc:.4f}")
    print(f"F1-score: {f1w:.4f}")
    print("\nRelatório:")
    print(classification_report(y_test, y_pred, target_names=list(SENTIMENT_MAP.keys())))

    return vectorizer, model


# ==============================================================
# 💾 SALVAR / CARREGAR MODELO
# ==============================================================

def save_artifacts(vectorizer, model, out_dir="models"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, out_dir / "model.joblib")
    joblib.dump(vectorizer, out_dir / "vectorizer.joblib")

    print(f"\n📦 Artefatos salvos em: {out_dir.resolve()}")


def load_artifacts(model_dir="models"):
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    return vectorizer, model


# ==============================================================
# 🔮 PREDIÇÃO
# ==============================================================

def predict_text(text, vectorizer, model):
    text = text.lower()
    text = re.sub(r"\d+", "", text)

    stopwords = nltk.corpus.stopwords.words("english")
    text = " ".join([w for w in text.split() if w not in stopwords])

    lemmas = " ".join([token.lemma_ for token in nlp(text)])

    punctuation = string.punctuation.strip()
    lemmas = "".join([ch for ch in lemmas if ch not in punctuation])

    X_tfidf = vectorizer.transform([lemmas])
    pred = model.predict(X_tfidf)[0]
    return INV_SENTIMENT_MAP[pred]


# ==============================================================
# 🚀 MAIN (CLI)
# ==============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--predict", type=str)
    parser.add_argument("--nrows", type=int, default=10000)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--model-dir", type=str, default="models")

    args = parser.parse_args()

    if args.train:
        df = load_dataset(nrows=args.nrows, data_path=args.data_path)
        df = add_sentiment_column(df)
        df = preprocess_texts(df)
        vectorizer, model = train_model(df)
        save_artifacts(vectorizer, model, out_dir=args.model_dir)

    elif args.predict:
        vectorizer, model = load_artifacts(args.model_dir)
        label = predict_text(args.predict, vectorizer, model)
        print(f"\nTexto: {args.predict}")
        print(f"Classe prevista: {label}")

    else:
        print("Use --train para treinar ou --predict \"texto\" para prever.")


if __name__ == "__main__":
    main()