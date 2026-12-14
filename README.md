# Transformer-Based SMS Spam Detection and Machine Learning Classifier Comparison

An academic NLP & Machine Learning application that classifies SMS messages as **Spam** or **Ham (Not Spam)** using contextual embeddings from pretrained **DistilBERT** (`distilbert-base-uncased`) and compares three classical machine learning classifiers (**Logistic Regression**, **Support Vector Machine**, and **Random Forest**) through an interactive **Streamlit** dashboard.

## Project Objective

- Replace sparse TF-IDF representations with dense, 768-dimensional contextual embeddings extracted via frozen pretrained **DistilBERT** using attention-masked mean pooling.
- Train and evaluate three classifiers on the exact same stratified 80:20 train-test split without data leakage.
- Select the best-performing classifier using **Spam-class F1-score** (accounting for dataset class imbalance).
- Present Exploratory Data Analysis (EDA), model comparisons, confusion matrices, system architecture, and live SMS spam prediction in a modular Streamlit web application.

## Dataset

- **Source:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Raw Loaded Rows:** 5,574 messages (4,827 Ham, 747 Spam)
- **Cleaned Unique Messages:** 5,160 messages after deduplication (4,518 Ham / 87.56%, 642 Spam / 12.44%, Spam-to-Ham ratio = 0.1421)
- **Encoding:** `ham -> 0`, `spam -> 1`

## Observed Model Evaluation Results (80:20 Stratified Split, n_test = 1,032)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-score (Spam) | Train Time (s) | Prediction Time (s) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9884 | 0.9677 | 0.9375 | 0.9524 | 0.2506 | 0.0086 |
| **SVM (Platt-Calibrated RBF)** | **0.9903** | **0.9917** | **0.9297** | **0.9597** | 6.6443 | 0.4276 |
| Random Forest | 0.9816 | 0.9910 | 0.8594 | 0.9205 | 3.5167 | 0.1892 |

- **Best-Performing Model (Spam F1-score):** **SVM** (`F1 = 0.9597`, `Accuracy = 0.9903`)

## Architecture

```text
SMS Input
  ↓
Text Preprocessing (Whitespace Normalization, Context Preserved)
  ↓
DistilBERT Tokenizer (WordPiece, Padding & Truncation)
  ↓
Pretrained DistilBERT (distilbert-base-uncased, Frozen Weights)
  ↓
Contextual Embedding Extraction (Attention-Masked Mean Pooling -> 768-dim)
  ↓
Machine Learning Classifier (Logistic Regression / SVM / Random Forest)
  ↓
Spam / Ham Prediction + Calibrated Confidence Score
```

## Project Structure

```text
spam-detection-transformer/
├── data/
│   ├── SMSSpamCollection
│   └── spam.csv
├── embeddings/
│   ├── distilbert_embeddings.npy
│   └── embeddings_metadata.json
├── models/
│   ├── distilbert_artifacts/
│   ├── logistic_regression.pkl
│   ├── svm.pkl
│   ├── random_forest.pkl
│   ├── best_model.pkl
│   └── best_model_meta.json
├── notebooks/
│   └── exploratory_analysis.ipynb
├── reports/
│   ├── figures/
│   │   ├── class_distribution.png
│   │   ├── message_length_distribution.png
│   │   ├── top_words_comparison.png
│   │   ├── model_comparison.png
│   │   └── confusion_matrices.png
│   ├── eda_summary.json
│   ├── evaluation_report.txt
│   ├── evaluation_results.json
│   └── model_comparison.csv
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── transformer_embeddings.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── app.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup & Usage

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run EDA, DistilBERT Embedding Extraction, Training & Evaluation**
   ```bash
   python main.py
   ```
   Optional flags:
   - `python main.py --eda-only` (run data loading and EDA only)
   - `python main.py --force-recompute` (regenerate cached DistilBERT embeddings)
   - `python main.py --predict "Congratulations! You have won a free prize. Call now to claim."` (CLI prediction)

3. **Launch the Streamlit Dashboard**
   ```bash
   streamlit run app.py
   ```
