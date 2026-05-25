# Mental Health NLP Classifier

A Machine Learning + Natural Language Processing project that detects potential mental health distress from text using TF-IDF vectorization and Logistic Regression.

---

## Overview

The **Mental Health NLP Classifier** is a binary text classification system built using classical NLP and Machine Learning techniques.

The model analyzes free-form text such as:
- Social media posts
- Journal entries
- Forum discussions
- User-written statements

and predicts whether the text indicates:
- **Mental distress / depression-spectrum signals**
or
- **Normal / non-distress content**

This project focuses on:
- Lightweight architecture
- Fast inference
- Explainable ML pipeline
- Real-world NLP preprocessing

---

## Features

- NLP text preprocessing pipeline
- Stopword removal using NLTK
- TF-IDF feature extraction
- Logistic Regression classifier
- Model serialization with Pickle
- Binary classification
- Easy deployment support
- Flask API ready

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| scikit-learn | Machine learning |
| NLTK | NLP preprocessing |
| Pandas | Data handling |
| TF-IDF | Feature engineering |
| Logistic Regression | Classification |
| Pickle | Model persistence |

---

## Project Structure

```bash
mental-health-nlp-classifier/
│
├── train_model.py
├── inference.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── mental_health_combined_test.csv
├── extra_data.csv
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/mental-health-nlp-classifier.git

cd mental-health-nlp-classifier
```

---

### Create Virtual Environment

#### Windows

```bash
python -m venv venv

venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Download NLTK Stopwords

```python
import nltk
nltk.download('stopwords')
```

---

## Dataset Format

The dataset must contain two columns:

| Column | Description |
|---|---|
| text | Input text |
| status | Mental health label |

### Example

| text | status |
|---|---|
| I feel hopeless and tired | depression |
| Today was a beautiful day | normal |

---

## Supported Positive Labels

The following labels are classified as **Class 1 (Distress)**:

```python
[
    'depression',
    'depressed',
    'suicidal',
    'anxiety',
    'stress',
    'bipolar'
]
```

All other labels are classified as **Class 0 (Normal)**.

---

## Training the Model

Run:

```bash
python train_model.py
```

This will:
1. Load datasets
2. Clean and preprocess text
3. Vectorize text using TF-IDF
4. Train Logistic Regression model
5. Evaluate performance
6. Save:
   - `model.pkl`
   - `vectorizer.pkl`

---

## Text Preprocessing Pipeline

The preprocessing steps include:

- Lowercasing
- URL removal
- Removing special characters
- Tokenization
- Stopword removal

Example:

```python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return ' '.join(text)
```

---

## TF-IDF Vectorization

```python
vectorizer = TfidfVectorizer(max_features=10000)
```

---

## Model Training

```python
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)
```

---

## Inference Example

```python
result = predict(
    "I feel completely hopeless and sad."
)

print(result)
```

Output:

```python
{
    'label': 1,
    'probability': 0.9432,
    'condition': 'distress'
}
```

---

## Flask API Example

```python
from flask import Flask, request, jsonify
from inference import predict

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def classify():
    data = request.get_json()
    result = predict(data.get('text', ''))
    return jsonify(result)

app.run()
```

---

## requirements.txt

```txt
pandas>=1.5.0
scikit-learn>=1.2.0
nltk>=3.8.0
```

---

## Future Improvements

- Add stemming / lemmatization
- Use bigrams with TF-IDF
- Hyperparameter tuning
- Multi-class classification
- Transformer models (BERT / RoBERTa)
- Explainable AI with SHAP or LIME
- FastAPI deployment

---

## Ethical Considerations

This project is NOT a medical diagnostic system.

It should only be used for:
- Academic research
- Educational purposes
- NLP experimentation
- Mental health awareness tools

---

## License

This project is intended for educational and research purposes.
