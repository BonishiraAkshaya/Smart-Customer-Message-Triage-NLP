# Smart Customer Message Triage Using NLP

## Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify bank customer messages, assign priorities and extract important information.

The system helps identify fraud complaints, card requests, technical issues, customer appreciation and spam messages.

## Objectives

- Clean and preprocess customer messages.
- Apply different text representation techniques.
- Train and compare classification models.
- Understand word embeddings using Word2Vec.
- Extract important entities from customer messages.
- Assign priorities and identify low-confidence predictions.

## Dataset

The dataset contains 30 labelled customer messages across five categories:

- Fraud
- Card Request
- Technical Issue
- Praise
- Spam

The dataset is divided into 80% training data and 20% testing data using stratified splitting.

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- NLTK
- spaCy
- Scikit-learn
- Gensim
- Matplotlib

## Implementation

### Task 1: Text Preprocessing

- Sentence and word tokenization
- Lowercase conversion
- Punctuation removal
- Stopword removal with negation preservation

### Task 2: POS Tagging, Stemming and Lemmatization

- Part-of-Speech tagging
- Porter stemming
- POS-aware lemmatization
- Comparison of stemming and lemmatization

### Task 3: Text Representation

- Bag of Words
- Unigram and Bigram
- TF-IDF

### Task 4: Classification Models

- Multinomial Naive Bayes
- Logistic Regression
- Comparison of six classification experiments

### Task 5: Word Embeddings

- Word2Vec CBOW
- Word2Vec Skip-gram
- Word similarity analysis

### Task 6: Named Entity Recognition

- Person extraction
- Location extraction
- Date extraction
- Amount extraction
- Custom rules for UPI and card types

### Task 7: Customer Message Triage

The triage function returns:

- Predicted category
- Priority
- Confidence score
- Extracted entities
- Human review status

### Task 8: Evaluation and Error Analysis

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Analysis of incorrect predictions

### Task 9: Mathematical Understanding

- Manual TF-IDF calculations
- Cosine similarity
- CBOW and Skip-gram training examples
- Verification using Python

## Model Comparison

| Feature Extraction | Naive Bayes F1 | Logistic Regression F1 |
|--------------------|----------------|------------------------|
| Bag of Words       | 0.2133         | 0.3000                 |
| Unigram + Bigram   | 0.2133         | 0.3000                 |
| TF-IDF             | 0.3667         | 0.4333                 |

Logistic Regression with TF-IDF achieved the highest macro F1-score and was selected for the final triage system.

## Final Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 50% |
| Macro Precision | 0.4667 |
| Macro Recall | 0.5000 |
| Macro F1-score | 0.4333 |

## Priority Assignment

| Category | Priority |
|----------|----------|
| Fraud | High |
| Card Request | Medium |
| Technical Issue | Medium |
| Praise | Low |
| Spam | Low |

Messages with a confidence score below 0.5 are marked for human review.

## Project Pipeline

```mermaid
flowchart TD
    A[Customer Message] --> B[Text Preprocessing]
    A --> C[Entity Extraction]
    B --> D[POS and Lemmatization]
    D --> E[TF-IDF]
    E --> F[Logistic Regression]
    F --> G[Category and Confidence]
    G --> H[Priority Assignment]
    H --> I[Triage Output]
    C --> I
    I --> J[Confidence Check]
    J -->|Below 0.5| K[Human Review]
    J -->|0.5 or Above| L[Accept Prediction]
```

## How to Run

1. Download the Jupyter Notebook from this repository.
2. Open the notebook in Google Colab.
3. Install any missing libraries and language models.
4. Run all cells in sequence.
5. Enter a customer message using the triage function.

## Limitations

- The dataset contains only 30 messages.
- Limited training data affects classification performance.
- Word similarity results may be unstable.
- Some fraud messages may be incorrectly classified.
- The system is intended for classroom experimentation.

## Conclusion

This project demonstrates how NLP and machine learning can be
combined to classify customer messages, assign priorities and
extract important entities. Model performance can be improved
by using a larger and more diverse dataset.
