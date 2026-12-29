"""AI Question-Answer Chatbot (Flask + TF-IDF retrieval)."""
from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from knowledge_base import KB

app = Flask(__name__)

docs = [f"{t} {q} {q} {a}" for t, q, a in KB]
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
matrix = vectorizer.fit_transform(docs)
THRESHOLD = 0.12

def answer(question: str):
    vec = vectorizer.transform([question])
    scores = cosine_similarity(vec, matrix)[0]
    best = int(scores.argmax())
    if scores[best] < THRESHOLD:
        return ("Sorry, I could not find an answer to that. Try asking about AI, "
                "machine learning, Python, NLP or agentic systems.", None, float(scores[best]))
    topic, q, a = KB[best]
    return a, topic, float(scores[best])

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not question:
        return jsonify(answer="Please type a question.", topic=None, score=0)
    a, topic, score = answer(question)
    return jsonify(answer=a, topic=topic, score=round(score, 2))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055)
