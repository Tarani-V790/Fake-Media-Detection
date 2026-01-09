from preprocess import load_data
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load datasets
train_df = load_data("data/train.tsv")
valid_df = load_data("data/valid.tsv")

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.8,
    min_df=5,
    ngram_range=(1, 2)
)

X_train = vectorizer.fit_transform(train_df["statement"])
X_valid = vectorizer.transform(valid_df["statement"])

y_train = train_df["label"]
y_valid = valid_df["label"]

# Logistic Regression Model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_valid)

accuracy = accuracy_score(y_valid, y_pred)
print(f"\nValidation Accuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:\n")
print(classification_report(y_valid, y_pred))

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(vectorizer, "model/tfidf.pkl")
joblib.dump(model, "model/logistic_model.pkl")

print("Model and vectorizer saved successfully!")
