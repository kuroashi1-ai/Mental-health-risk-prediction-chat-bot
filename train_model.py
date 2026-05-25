import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')

# Load dataset
df = pd.read_csv(r"C:\Users\ACER\Desktop\New foldeMentalHealthProjectr\archive (2)\mental_health_combined_test.csv")

extra_df = pd.read_csv("extra_data.csv")

df = pd.concat([df, extra_df], ignore_index=True)


# Keep only needed columns
df = df[['text', 'status']]

# Remove missing values
df.dropna(inplace=True)

# Convert labels into binary classes
# Depression = 1
# Others = 0

depression_labels = [
    'depression',
    'depressed',
    'suicidal',
    'anxiety',
    'stress',
    'bipolar'
]

df['status'] = df['status'].apply(
    lambda x: 1 if str(x).lower() in depression_labels else 0
)

# Stopwords
stop_words = set(stopwords.words('english'))

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

# Clean text
df['clean_text'] = df['text'].apply(clean_text)

# Features and labels
X = df['clean_text']
y = df['status']

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=10000)

X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Save model
pickle.dump(model, open("model.pkl", "wb"))

# Save vectorizer
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel and vectorizer saved successfully.")