
import joblib
import json
import re
import numpy as np


toxicity_labels = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]


weak_explanation_words = {
    "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those",
    "it", "its", "they", "them", "their", "we", "us", "our",
    "i", "you", "he", "she", "his", "her",
    "a", "an", "the",
    "and", "or", "but", "if", "so", "because",
    "in", "on", "of", "to", "for", "from", "with", "by", "as", "at",
    "out", "up", "down", "into", "over",
    "can", "could", "should", "would", "will", "may", "might",
    "what", "when", "where", "why", "how",
    "not", "no", "yes",
    "there", "here",
    "do", "does", "did",
    "have", "has", "had"
}


def is_meaningful_explanation_word(word):
    word = str(word).lower().strip()

    if len(word) <= 2:
        return False

    if word in weak_explanation_words:
        return False

    parts = word.split()
    if len(parts) > 1 and all(part in weak_explanation_words for part in parts):
        return False

    return True


def clean_fake_news_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"\breuters\b", " ", text)
    text = re.sub(r"\bassociated press\b", " ", text)
    text = re.sub(r"\bap\b", " ", text)
    text = re.sub(r"\bwashington\b", " ", text)
    text = re.sub(r"\bnew york\b", " ", text)
    text = re.sub(r"\blondon\b", " ", text)

    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_toxicity_text(text):
    text = str(text).lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()

    return text


def detect_content_type(text):
    text_lower = str(text).lower()

    academic_keywords = [
        "derive", "calculate", "obtain", "sketch", "velocity", "pressure",
        "gradient", "equation", "problem", "solution", "find", "maximum",
        "minimum", "coordinate", "fluid", "plate", "case", "given"
    ]

    news_keywords = [
        "said", "reported", "according to", "minister", "government",
        "president", "officials", "breaking", "news", "election",
        "war", "policy", "court", "police"
    ]

    social_claim_keywords = [
        "share", "viral", "forward", "secret", "cure", "before they delete",
        "doctors hate", "government hides", "must watch"
    ]

    academic_score = sum(1 for word in academic_keywords if word in text_lower)
    news_score = sum(1 for word in news_keywords if word in text_lower)
    social_claim_score = sum(1 for word in social_claim_keywords if word in text_lower)

    scores = {
        "academic_or_technical": academic_score,
        "news_or_article": news_score,
        "social_or_viral_claim": social_claim_score
    }

    content_type = max(scores, key=scores.get)

    if scores[content_type] == 0:
        content_type = "general_text"

    return {
        "content_type": content_type,
        "scores": scores
    }


def get_content_type_note(content_type):
    if content_type == "academic_or_technical":
        return "This input looks like educational or technical content. The misinformation score should be interpreted carefully because the fake-news model was trained mainly on news-style text."

    elif content_type == "news_or_article":
        return "This input looks like news/article-style content, so the misinformation model is more suitable for this text."

    elif content_type == "social_or_viral_claim":
        return "This input looks like a viral/social claim. The model output can be useful as an early risk signal, but it is not a final fact-check."

    else:
        return "This input is general text. Interpret the model output as a risk signal, not as a final truth."


def load_models(models_dir="models"):
    fake_news_model = joblib.load(f"{models_dir}/fake_news_lr.pkl")
    fake_news_tfidf = joblib.load(f"{models_dir}/fake_news_tfidf.pkl")

    toxicity_model = joblib.load(f"{models_dir}/toxicity_ovr.pkl")
    toxicity_tfidf = joblib.load(f"{models_dir}/toxicity_tfidf.pkl")

    with open(f"{models_dir}/toxicity_thresholds.json", "r") as f:
        toxicity_thresholds = json.load(f)

    return fake_news_model, fake_news_tfidf, toxicity_model, toxicity_tfidf, toxicity_thresholds


def predict_fake_news(text, fake_news_model, fake_news_tfidf):
    clean_text = clean_fake_news_text(text)
    text_vec = fake_news_tfidf.transform([clean_text])

    probs = fake_news_model.predict_proba(text_vec)[0]

    prob_real = probs[0]
    prob_fake = probs[1]

    prediction = "Fake / Misleading" if prob_fake >= 0.5 else "Likely Real"

    if prob_fake >= 0.75:
        risk_level = "High"
    elif prob_fake >= 0.45:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "prediction": prediction,
        "fake_probability": round(float(prob_fake), 4),
        "real_probability": round(float(prob_real), 4),
        "misinformation_risk": risk_level
    }


def predict_toxicity(text, toxicity_model, toxicity_tfidf, toxicity_thresholds):
    clean_text = clean_toxicity_text(text)

    text_vec = toxicity_tfidf.transform([clean_text])
    probs = toxicity_model.predict_proba(text_vec)[0]

    label_scores = {}
    predicted_labels = []

    for i, label in enumerate(toxicity_labels):
        score = float(probs[i])
        threshold = toxicity_thresholds[label]

        label_scores[label] = round(score, 4)

        if score >= threshold:
            predicted_labels.append(label)

    max_toxicity_score = max(label_scores.values())

    if max_toxicity_score >= 0.75:
        toxicity_risk = "High"
    elif max_toxicity_score >= 0.40:
        toxicity_risk = "Medium"
    else:
        toxicity_risk = "Low"

    return {
        "predicted_toxicity_labels": predicted_labels,
        "toxicity_scores": label_scores,
        "toxicity_risk": toxicity_risk
    }


def explain_fake_news(text, fake_news_model, fake_news_tfidf, top_n=10):
    clean_text = clean_fake_news_text(text)
    text_vec = fake_news_tfidf.transform([clean_text])

    feature_names = np.array(fake_news_tfidf.get_feature_names_out())
    coefficients = fake_news_model.coef_[0]

    contributions = text_vec.toarray()[0] * coefficients

    fake_sorted_indices = contributions.argsort()[::-1]
    real_sorted_indices = contributions.argsort()

    top_fake_words = []
    top_real_words = []

    for idx in fake_sorted_indices:
        word = feature_names[idx]
        contribution = contributions[idx]

        if contribution > 0 and is_meaningful_explanation_word(word):
            top_fake_words.append({
                "word": word,
                "contribution": round(float(contribution), 4)
            })

        if len(top_fake_words) == top_n:
            break

    for idx in real_sorted_indices:
        word = feature_names[idx]
        contribution = contributions[idx]

        if contribution < 0 and is_meaningful_explanation_word(word):
            top_real_words.append({
                "word": word,
                "contribution": round(float(contribution), 4)
            })

        if len(top_real_words) == top_n:
            break

    return {
        "top_fake_indicators": top_fake_words,
        "top_real_indicators": top_real_words
    }


def explain_toxicity(text, toxicity_model, toxicity_tfidf, top_n=8):
    clean_text = clean_toxicity_text(text)
    text_vec = toxicity_tfidf.transform([clean_text])

    feature_names = np.array(toxicity_tfidf.get_feature_names_out())

    explanations = {}

    for label_index, label in enumerate(toxicity_labels):
        classifier = toxicity_model.estimators_[label_index]
        coefficients = classifier.coef_[0]

        contributions = text_vec.toarray()[0] * coefficients
        top_indices = contributions.argsort()[-top_n:][::-1]

        top_words = []

        for idx in top_indices:
            word = feature_names[idx]

            if contributions[idx] > 0 and is_meaningful_explanation_word(word):
                top_words.append({
                    "word": word,
                    "contribution": round(float(contributions[idx]), 4)
                })

        explanations[label] = top_words

    return explanations


def get_relevant_toxicity_explanations(text, toxicity_result, toxicity_model, toxicity_tfidf, top_n_labels=2):
    if toxicity_result["toxicity_risk"] == "Low":
        return {
            "message": "No strong toxicity indicators found."
        }

    all_explanations = explain_toxicity(text, toxicity_model, toxicity_tfidf)

    predicted_labels = toxicity_result["predicted_toxicity_labels"]
    scores = toxicity_result["toxicity_scores"]

    if len(predicted_labels) > 0:
        selected_labels = predicted_labels
    else:
        selected_labels = sorted(scores, key=scores.get, reverse=True)[:top_n_labels]

    relevant_explanations = {}

    for label in selected_labels:
        relevant_explanations[label] = {
            "score": scores[label],
            "top_words": all_explanations[label]
        }

    return relevant_explanations


def get_recommendation(fake_risk, toxicity_risk):
    if fake_risk == "High" and toxicity_risk == "High":
        return "High risk content. The text looks both misleading and toxic. Verify from reliable sources and avoid sharing directly."

    elif fake_risk == "High":
        return "High misinformation risk. Please verify this content from trusted sources before sharing."

    elif toxicity_risk == "High":
        return "High toxicity risk. The text may contain harmful or abusive language."

    elif fake_risk == "Medium" or toxicity_risk == "Medium":
        return "Moderate risk content. Review carefully before trusting or sharing."

    else:
        return "Low risk content based on the current model prediction."


def final_analysis_pipeline(text, models_dir="models"):
    if text is None or len(str(text).strip()) == 0:
        return {
            "error": "Please enter some text."
        }

    fake_news_model, fake_news_tfidf, toxicity_model, toxicity_tfidf, toxicity_thresholds = load_models(models_dir)

    content_type_result = detect_content_type(text)

    fake_news_result = predict_fake_news(text, fake_news_model, fake_news_tfidf)
    toxicity_result = predict_toxicity(text, toxicity_model, toxicity_tfidf, toxicity_thresholds)

    fake_news_explanation = explain_fake_news(text, fake_news_model, fake_news_tfidf)
    toxicity_explanation = get_relevant_toxicity_explanations(
        text,
        toxicity_result,
        toxicity_model,
        toxicity_tfidf
    )

    recommendation = get_recommendation(
        fake_news_result["misinformation_risk"],
        toxicity_result["toxicity_risk"]
    )

    return {
        "input_preview": text[:500],
        "content_type": content_type_result["content_type"],
        "content_type_scores": content_type_result["scores"],
        "content_type_note": get_content_type_note(content_type_result["content_type"]),
        "misinformation_prediction": fake_news_result["prediction"],
        "fake_probability": fake_news_result["fake_probability"],
        "misinformation_risk": fake_news_result["misinformation_risk"],
        "toxicity_risk": toxicity_result["toxicity_risk"],
        "predicted_toxicity_labels": toxicity_result["predicted_toxicity_labels"],
        "toxicity_scores": toxicity_result["toxicity_scores"],
        "fake_news_explanation": fake_news_explanation,
        "toxicity_explanation": toxicity_explanation,
        "recommendation": recommendation
    }
