import sys
import joblib

vectorizer = joblib.load("model/tfidf.pkl")
model = joblib.load("model/logistic_model.pkl")

def predict_news(text):
    X = vectorizer.transform([text])
    pred = model.predict(X)[0]
    return "REAL" if pred == 1 else "FAKE"

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("python src/predict.py \"Your news text here\"")
        sys.exit(0)

    news_text = sys.argv[1]
    result = predict_news(news_text)
    print("\nNews:", news_text)
    print("Prediction:", result)
