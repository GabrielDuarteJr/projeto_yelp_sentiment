# Análise de Sentimentos - Yelp Reviews

Este projeto treina um modelo de **análise de sentimentos** para reviews do Yelp, classificando cada texto como:

- negative
- regular
- positive

O modelo final utiliza:

- Pré-processamento (lowercase, remoção de dígitos, stopwords, pontuação, lematização com SpaCy e remoção de palavras raras)
- Vetorização TF-IDF
- Regressão Logística Multinomial

---

## Como instalar

### 1. Clone o repositório

git clone <URL_DO_SEU_REPOSITORIO>
cd projeto_yelp_sentiment

### 2. Criar ambiente virtual

python -m venv .venv
source .venv/bin/activate

### 3. Instalar dependências

pip install -r requirements.txt

## Como treinar o modelo

python -m src.sentiment_model --train --nrows 10000

## Com dataset local:

python -m src.sentiment_model –train –data-path "/caminho/yelp.json"

# Gerará:

- models/model.joblib
- models/vectorizer.joblib

---

## Como prever

python -m src.sentiment_model --predict 'The food was great!'

# Retorno esperado:

Classe prevista: positive

---

Projeto criado para a disciplina de Machine Learning.
