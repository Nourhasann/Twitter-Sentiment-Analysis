# Twitter Sentiment Analysis

A machine learning project that classifies the sentiment of tweets using classic NLP preprocessing, Word2Vec embeddings, and comparison of multiple classification models, with an interactive Gradio demo.

## Overview

This project takes raw tweet text and predicts its sentiment class, using a full NLP pipeline: cleaning, tokenization, stopword removal, Word2Vec-based vectorization, and comparison of several classical ML classifiers to find the best-performing model.

## Objectives

- Clean and normalize raw tweet text (lowercasing, emoji removal, non-alphabetic character stripping)
- Tokenize tweets and remove stopwords
- Represent tweets numerically using a custom-trained **Word2Vec** model (with sentence vectors as the mean of word vectors)
- Encode sentiment labels and split data into train/validation/test sets
- Train and compare multiple classifiers: **Logistic Regression, K-Nearest Neighbors, Decision Tree, Random Forest, and Gaussian Naive Bayes**
- Evaluate the best model (K-Nearest Neighbors) with accuracy and a full classification report
- Provide an interactive demo via **Gradio**

## Dataset

Twitter training data (`twitter_training.csv`) with tweet text and an associated sentiment label per tweet.

## Pipeline

1. **Setup** — installs and imports NLP/ML libraries (`nltk`, `emoji`, `gensim`, `scikit-learn`, `transformers`) and downloads required NLTK corpora (tokenizers, stopwords, WordNet, POS tagger)
2. **EDA & cleaning** — inspects missing values, drops irrelevant columns, and renames columns to `sentiment` / `tweet`
3. **Text preprocessing** — lowercases text, strips emojis and non-alphabetic characters, and collapses whitespace
4. **Tokenization & stopword removal** — tokenizes cleaned tweets with `nltk.word_tokenize` and filters out English stopwords (lemmatization and stemming steps are present in the notebook but currently commented out)
5. **Word embedding** — trains a `Word2Vec` model (200-dimensional vectors) on the tokenized corpus, then represents each tweet as the mean of its word vectors
6. **Label encoding & splitting** — encodes sentiment labels numerically, then splits into train/validation/test sets (with an additional train/validation split for model selection)
7. **Model comparison** — trains Logistic Regression, KNN, Decision Tree, Random Forest, and Gaussian Naive Bayes, reporting train/validation/test accuracy for each
8. **Final evaluation** — K-Nearest Neighbors is trained and evaluated in detail with a full classification report per sentiment class
9. **Demo** — a Gradio-based interface re-runs the preprocessing pipeline for live predictions on new tweet text

## Tech Stack

`Python` · `pandas` · `NumPy` · `NLTK` · `emoji` · `gensim (Word2Vec)` · `scikit-learn` · `Gradio`

## How to Run

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install pandas numpy nltk emoji gensim scikit-learn gradio
   ```
3. Place `twitter_training.csv` in the working directory
4. Run the notebook cells in order — the final cells launch the Gradio demo for interactive predictions

## Notes

- Lemmatization and stemming are implemented in the notebook but currently disabled (commented out); re-enabling either could be a straightforward way to experiment with further accuracy improvements.
- The Gradio demo cell re-loads and re-preprocesses the dataset independently rather than reusing objects already in memory — useful if running that cell standalone, but means the vectorizer/model used for the live demo should match the one trained earlier in the notebook.

