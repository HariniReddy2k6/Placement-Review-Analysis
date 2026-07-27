from flask import Flask, render_template, request, jsonify
from nltk.sentiment import SentimentIntensityAnalyzer

app = Flask(__name__)
sia = SentimentIntensityAnalyzer()


@app.route("/")
def home():
    return render_template("dashboard.html")


@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    review = data["review"].lower()
    interview = data["interview"]
    learning = data["learning"]
    culture = data["culture"]

    # -------- TEXT SENTIMENT --------

    scores = sia.polarity_scores(review)
    text_sentiment = scores["compound"]

    # -------- SALARY KEYWORD CHECK --------

    salary_positive = [
        "high salary",
        "good package",
        "great package",
        "excellent salary"
    ]

    salary_negative = [
        "low salary",
        "poor salary",
        "bad package",
        "less salary"
    ]

    salary_score = 0.5

    for w in salary_positive:
        if w in review:
            salary_score = 0.9

    for w in salary_negative:
        if w in review:
            salary_score = 0.2

    # -------- DROPDOWN SCORES --------

    interview_score = {
        "Easy": 0.8,
        "Medium": 0.5,
        "Very Difficult": 0.2
    }[interview]

    learning_score = {
        "Excellent": 0.9,
        "Average": 0.5,
        "Poor": 0.2
    }[learning]

    culture_score = {
        "Excellent": 0.9,
        "Average": 0.5,
        "Toxic": 0.1
    }[culture]

    # -------- FINAL SATISFACTION SCORE --------

    final_score = (
        0.35 * learning_score +
        0.25 * salary_score +
        0.20 * culture_score +
        0.10 * interview_score +
        0.10 * ((text_sentiment + 1) / 2)
    )

    final_score = max(0, min(1, final_score))

    satisfaction = int(final_score * 100)

    if satisfaction >= 60:
        prediction = "positive"
    elif satisfaction <= 40:
        prediction = "negative"
    else:
        prediction = "neutral"

    factors = {
        "Learning": int(learning_score * 100),
        "Salary": int(salary_score * 100),
        "Culture": int(culture_score * 100),
        "Interview": int(interview_score * 100)
    }

    return jsonify({
        "prediction": prediction,
        "score": satisfaction,
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "factors": factors
    })


if __name__ == "__main__":
    app.run(debug=True)