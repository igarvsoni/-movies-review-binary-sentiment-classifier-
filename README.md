# Movie Review Sentiment Classification

A Python notebook that compares three TF-IDF classifiers for positive and negative movie-review sentiment.

## Dataset and evaluation

- **Corpus:** 2,000 full reviews from NLTK’s Pang & Lee movie-review corpus, evenly split between positive and negative labels.
- **Split:** A stratified 80/20 split with 1,600 training reviews and 400 test reviews.
- **Features:** TF-IDF with word unigrams and bigrams and up to 10,000 features. The vectorizer is fitted on the training partition for the held-out evaluation.

| Classifier | Held-out accuracy | Mean 5-fold accuracy |
| --- | ---: | ---: |
| Multinomial Naive Bayes | 84.75% | 82.95% |
| Logistic regression | 88.25% | 86.90% |
| Linear SVM | **88.50%** | **87.50%** |

The figures are from the saved evaluation cells in the [notebook](24u021017_3.ipynb). The held-out and cross-validation columns describe separate evaluations. The notebook also includes per-class metrics and a confusion matrix for the strongest model.

## Run the notebook

1. Open [`24u021017_3.ipynb`](24u021017_3.ipynb) in Jupyter or Colab and run the cells in order.
2. The first code cell installs the Python packages and downloads the NLTK data.
3. See **Model Training & Evaluation** and **Cross-Validation** for the recorded outputs.
