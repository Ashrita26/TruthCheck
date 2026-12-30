"""
TruthCheck - Zero-Dependency Offline Python Engine (Standard Library Only)

Runs completely offline with Python 3.11+ without installing any external packages.
- For the full Streamlit dashboard with NLTK VADER, Scikit-learn, Pandas, and Plotly,
  run: streamlit run app.py
- To run this standalone script interactively in your terminal:
  python offline_engine.py
- To use JSON mode (stdin -> stdout):
  python offline_engine.py --json
"""

from collections import Counter
import json
import math
import re
import sys


EMOTIONAL_WORDS = {
    "shocking",
    "amazing",
    "terrifying",
    "horrible",
    "wonderful",
    "disaster",
    "outrageous",
    "incredible",
    "unbelievable",
    "devastating",
    "miracle",
    "fear",
    "dangerous",
    "scandal",
    "brilliant",
    "evil",
    "stunning",
    "catastrophic",
    "revolutionary",
}

ABSOLUTE_WORDS = {
    "always",
    "never",
    "everyone",
    "nobody",
    "impossible",
    "guaranteed",
    "undoubtedly",
    "certainly",
    "all",
    "none",
    "completely",
}

STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
}

# Lightweight offline sentiment lexicon (subset aligned with common VADER polarities).
POSITIVE_LEXICON = {
    "amazing": 2.8,
    "awesome": 2.9,
    "best": 3.0,
    "better": 1.8,
    "brilliant": 2.8,
    "clear": 1.1,
    "confident": 1.7,
    "effective": 1.6,
    "excellent": 3.0,
    "fair": 1.3,
    "fantastic": 2.9,
    "good": 1.9,
    "great": 2.5,
    "growth": 1.3,
    "happy": 2.5,
    "helpful": 1.8,
    "helps": 1.6,
    "help": 1.6,
    "hope": 1.8,
    "improve": 1.9,
    "improved": 1.9,
    "impressive": 2.2,
    "incredible": 2.4,
    "innovative": 1.9,
    "love": 3.0,
    "miracle": 2.3,
    "opportunities": 1.8,
    "opportunity": 1.8,
    "positive": 2.2,
    "progress": 1.6,
    "provides": 0.9,
    "reliable": 1.8,
    "revolutionary": 1.8,
    "safe": 1.9,
    "strong": 1.8,
    "stunning": 2.2,
    "success": 2.6,
    "successful": 2.6,
    "support": 1.5,
    "trust": 2.0,
    "wonderful": 2.9,
}

NEGATIVE_LEXICON = {
    "angry": -2.3,
    "awful": -2.8,
    "bad": -2.1,
    "broken": -1.8,
    "catastrophic": -3.1,
    "chaos": -2.4,
    "collapse": -2.3,
    "collapsed": -2.3,
    "complaint": -1.5,
    "complaints": -1.5,
    "corrupt": -2.8,
    "corruption": -2.8,
    "crisis": -2.4,
    "damage": -1.9,
    "damaged": -1.9,
    "danger": -2.4,
    "dangerous": -2.6,
    "delay": -1.4,
    "delayed": -1.4,
    "denied": -1.7,
    "destroy": -2.6,
    "destroyed": -2.6,
    "devastating": -3.0,
    "dirty": -1.8,
    "disappointed": -2.1,
    "disappointing": -2.1,
    "disappointment": -2.2,
    "disaster": -3.1,
    "error": -1.6,
    "evil": -3.0,
    "fail": -2.4,
    "failed": -2.4,
    "failure": -2.4,
    "fake": -2.2,
    "false": -1.8,
    "fear": -2.2,
    "frustrated": -2.0,
    "frustrating": -2.0,
    "harm": -2.2,
    "harmful": -2.2,
    "hate": -3.2,
    "hopeless": -2.6,
    "horrible": -3.0,
    "hurt": -2.0,
    "ignored": -1.8,
    "inadequate": -1.9,
    "incompetent": -2.4,
    "lies": -2.4,
    "loss": -1.7,
    "misleading": -2.0,
    "negative": -2.0,
    "neglected": -2.0,
    "outrageous": -2.6,
    "pain": -2.1,
    "panic": -2.3,
    "poor": -2.1,
    "poorly": -2.1,
    "problem": -1.4,
    "problems": -1.4,
    "risk": -1.2,
    "ruined": -2.5,
    "sad": -2.1,
    "scam": -2.9,
    "scandal": -2.4,
    "shocking": -2.1,
    "shortage": -1.5,
    "suffering": -2.5,
    "terrible": -3.0,
    "terrifying": -2.9,
    "threat": -2.2,
    "tragic": -2.7,
    "unbelievable": -0.8,
    "unfair": -2.1,
    "unhappy": -2.0,
    "unsafe": -2.2,
    "upset": -1.9,
    "urgent": -0.8,
    "useless": -2.3,
    "warning": -1.4,
    "weak": -1.7,
    "worried": -1.9,
    "worry": -1.9,
    "worse": -2.2,
    "worst": -3.1,
    "wrong": -1.8,
}

NEGATIONS = {"not", "never", "no", "none", "nobody", "nothing", "neither", "hardly", "barely"}
INTENSIFIERS = {
    "extremely": 1.35,
    "very": 1.25,
    "really": 1.2,
    "completely": 1.3,
    "totally": 1.3,
    "absolutely": 1.35,
    "highly": 1.2,
    "deeply": 1.2,
}


def preprocess_text(text):
    """Clean text by lowering case and removing URLs, symbols, and extra spaces."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def analyze_sentiment(text):
    """
    Lightweight offline lexicon-based sentiment analyzer.
    Returns (label, scores) with pos, neu, neg, and compound keys.
    """
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    pos_sum = 0.0
    neg_sum = 0.0
    neu_count = 0.0

    for index, word in enumerate(tokens):
        valence = POSITIVE_LEXICON.get(word, NEGATIVE_LEXICON.get(word, 0.0))

        if valence == 0.0:
            neu_count += 1.0
            continue

        # Check up to 2 tokens before for intensifiers or negations.
        prev_words = tokens[max(0, index - 2) : index]
        for prev in prev_words:
            if prev in INTENSIFIERS:
                valence *= INTENSIFIERS[prev]
        if any(prev in NEGATIONS for prev in prev_words):
            valence *= -0.75

        if valence > 0:
            pos_sum += valence + 1.0
        elif valence < 0:
            neg_sum += abs(valence) + 1.0
        else:
            neu_count += 1.0

    signed_sum = pos_sum - neg_sum
    exclamation_boost = min(text.count("!"), 4) * 0.292
    if signed_sum > 0:
        signed_sum += exclamation_boost
    elif signed_sum < 0:
        signed_sum -= exclamation_boost

    # VADER-style compound normalization formula: x / sqrt(x^2 + alpha)
    alpha = 15.0
    compound = signed_sum / math.sqrt((signed_sum * signed_sum) + alpha) if signed_sum else 0.0
    compound = max(-1.0, min(1.0, compound))

    total = pos_sum + neg_sum + neu_count
    if total == 0:
        pos_ratio, neu_ratio, neg_ratio = 0.0, 1.0, 0.0
    else:
        pos_ratio = pos_sum / total
        neg_ratio = neg_sum / total
        neu_ratio = neu_count / total

    if compound >= 0.05:
        sentiment = "Positive"
    elif compound <= -0.05:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    scores = {
        "pos": round(pos_ratio, 3),
        "neu": round(neu_ratio, 3),
        "neg": round(neg_ratio, 3),
        "compound": round(compound, 3),
    }
    return sentiment, scores


def extract_keywords(text):
    """
    Extract important unigram and bigram terms using L2-normalized term frequency
    (equivalent to single-document TF-IDF with smooth IDF and stop-word removal).
    """
    cleaned = preprocess_text(text)
    raw_tokens = cleaned.split()
    if len(raw_tokens) < 2:
        return []

    filtered = [token for token in raw_tokens if len(token) > 1 and token not in STOP_WORDS]
    if not filtered:
        return []

    terms = list(filtered)
    for i in range(len(filtered) - 1):
        terms.append(f"{filtered[i]} {filtered[i + 1]}")

    counts = Counter(terms)
    top_terms = counts.most_common(15)
    norm = math.sqrt(sum(freq * freq for _, freq in top_terms)) or 1.0

    ranked = sorted(
        ((term, freq / norm) for term, freq in top_terms),
        key=lambda item: (-item[1], item[0]),
    )
    return [
        {"keyword": word, "score": round(score, 3), "count": counts[word]}
        for word, score in ranked[:10]
    ]


def find_language_signals(text):
    """Detect emotional words, absolute expressions, capitalization, and punctuation."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    word_counts = Counter(words)

    emotional = sorted(set(words) & EMOTIONAL_WORDS)
    absolute = sorted(set(words) & ABSOLUTE_WORDS)

    letters = [char for char in text if char.isalpha()]
    uppercase_count = sum(1 for char in letters if char.isupper())
    uppercase_ratio = uppercase_count / len(letters) if letters else 0.0

    return {
        "emotional": emotional,
        "absolute": absolute,
        "emotional_occurrences": sum(word_counts[w] for w in emotional),
        "absolute_occurrences": sum(word_counts[w] for w in absolute),
        "uppercase_ratio": round(uppercase_ratio, 4),
        "exclamations": text.count("!"),
        "questions": text.count("?"),
    }


def calculate_caution_score(signals):
    """
    Calculate a heuristic Language Caution Score (0 to 100).
    Higher score = more selected language-caution signals detected.
    Does NOT verify factual accuracy.
    """
    emotional_points = min(len(signals["emotional"]) * 5, 30)
    absolute_points = min(len(signals["absolute"]) * 4, 20)
    uppercase_points = 15 if signals["uppercase_ratio"] > 0.25 else 0
    punctuation_points = 10 if signals["exclamations"] >= 3 else 0

    total = min(
        100,
        emotional_points + absolute_points + uppercase_points + punctuation_points,
    )

    if total >= 35:
        level = "Elevated"
    elif total >= 15:
        level = "Moderate"
    else:
        level = "Low"

    breakdown = [
        {"label": "Emotional words", "points": emotional_points, "max": 30, "rule": "5 pts per unique word (cap 30)"},
        {"label": "Absolute expressions", "points": absolute_points, "max": 20, "rule": "4 pts per unique word (cap 20)"},
        {"label": "Heavy uppercase", "points": uppercase_points, "max": 15, "rule": "15 pts if ratio > 25%"},
        {"label": "Repeated exclamations", "points": punctuation_points, "max": 10, "rule": "10 pts if 3 or more '!'"},
    ]
    return total, level, breakdown


def analyze_text(text):
    """Run the full TruthCheck analysis pipeline on user text."""
    stripped = text.strip()
    if not stripped:
        return {"error": "Please enter some text before analyzing."}

    word_count = len(stripped.split())
    if word_count < 5:
        return {"error": "Please enter at least five words for meaningful analysis."}

    sentiment, sentiment_scores = analyze_sentiment(stripped)
    keywords = extract_keywords(stripped)
    signals = find_language_signals(stripped)
    caution_score, caution_level, breakdown = calculate_caution_score(signals)

    return {
        "wordCount": word_count,
        "charCount": len(stripped),
        "sentiment": sentiment,
        "sentimentScores": sentiment_scores,
        "keywords": keywords,
        "signals": signals,
        "cautionScore": caution_score,
        "cautionLevel": caution_level,
        "scoreBreakdown": breakdown,
        "cleanedPreview": preprocess_text(stripped)[:240],
        "engine": "Python 3 standard-library offline analyzer",
    }


def format_report(text, result):
    """Create a plain-text downloadable report."""
    signals = result["signals"]
    scores = result["sentimentScores"]
    keywords = result["keywords"]

    keyword_lines = (
        "\n".join(f"  - {k['keyword']} ({k['score']:.3f})" for k in keywords)
        if keywords
        else "  - Not enough meaningful words for keyword extraction."
    )

    emotional_text = ", ".join(signals["emotional"]) if signals["emotional"] else "None detected"
    absolute_text = ", ".join(signals["absolute"]) if signals["absolute"] else "None detected"

    return (
        "TRUTHCHECK - TEXT ANALYSIS REPORT\n"
        "=================================\n\n"
        f"Word Count: {result['wordCount']}\n"
        f"Sentiment: {result['sentiment']}\n"
        f"Language Caution Score: {result['cautionScore']}/100 ({result['cautionLevel']})\n\n"
        "Sentiment Breakdown\n"
        "-------------------\n"
        f"Positive: {scores['pos']:.3f}\n"
        f"Neutral:  {scores['neu']:.3f}\n"
        f"Negative: {scores['neg']:.3f}\n"
        f"Compound: {scores['compound']:.3f}\n\n"
        "Language Patterns\n"
        "-----------------\n"
        f"Emotional Words: {emotional_text}\n"
        f"Absolute Expressions: {absolute_text}\n"
        f"Uppercase Character Ratio: {signals['uppercase_ratio'] * 100:.1f}%\n"
        f"Exclamation Marks: {signals['exclamations']}\n"
        f"Question Marks: {signals['questions']}\n\n"
        "Important Keywords\n"
        "------------------\n"
        f"{keyword_lines}\n\n"
        "Original Text\n"
        "-------------\n"
        f"{text.strip()}\n\n"
        "NOTE:\n"
        "This report identifies language patterns and sentiment only.\n"
        "It does NOT verify whether the statement is factually true or false.\n"
    )


def main():
    if "--json" in sys.argv:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        text = str(payload.get("text", ""))
        result = analyze_text(text)
        if "error" not in result:
            result["report"] = format_report(text, result)
        print(json.dumps(result))
        return

    print("TruthCheck - Offline Python Text Analyzer")
    print("Paste a paragraph (at least 5 words) and press Enter:")
    user_text = input("> ")
    result = analyze_text(user_text)

    if "error" in result:
        print("\nWarning:", result["error"])
        return

    print("\n" + format_report(user_text, result))


if __name__ == "__main__":
    main()
